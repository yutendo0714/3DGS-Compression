"""Exploratory (no pre-registered criterion): bits that context modelling would save on COSA's
anchor-coordinate octree.

COSA codes each level's 8-bit occupancy symbols with one shared, transmitted histogram and no
context. This rebuilds the levels from the decoded anchor coordinates and estimates adaptive
(Krichevsky–Trofimov) code lengths: per-level 256-ary symbols without context, and G-PCC-like
binary coding of the 8 child bits with context (child index, the 3 parent-level neighbours on
the child's side, occupied siblings so far). Every context is known to a top-down decoder.
Results are compared with the actual geometry bytes of the run's scene.bin
(docs/literature/2026-11-03_survey.md §5).

    python -m gsclab.probes.octree_context --run outputs/E001/mipnerf360/bicycle/int_lmb0.002
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..bitstream import ledger
from ..paths import ROOT
from . import pilot0

FACES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def keys(c: np.ndarray) -> np.ndarray:
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def octree_levels(coords: np.ndarray, threshold: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(nodes, occupancy symbols) per level, finest first, as COSA's encoder builds them."""
    levels = []
    while coords.shape[0] >= threshold:
        nodes, inverse = np.unique(coords >> 1, axis=0, return_inverse=True)
        child = ((coords[:, 0] & 1) << 2) | ((coords[:, 1] & 1) << 1) | (coords[:, 2] & 1)
        occupancy = np.zeros(len(nodes), dtype=np.int64)
        np.bitwise_or.at(occupancy, inverse.reshape(-1), 1 << child)
        levels.append((nodes, occupancy))
        coords = nodes
    return levels


def adaptive_bits(symbols: np.ndarray, contexts: np.ndarray, alphabet: int, alpha: float = 0.5) -> float:
    """Sequential code length with per-context KT counts (symbols coded in the given order)."""
    total = 0.0
    order = np.argsort(contexts, kind="stable")
    c, s = contexts[order], symbols[order]
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    for start, end in zip(starts, np.r_[starts[1:], len(c)]):
        block = s[start:end]
        seen = np.zeros((len(block), alphabet), dtype=np.float32)
        seen[np.arange(1, len(block)), block[:-1]] = 1
        counts = np.cumsum(seen, 0)[np.arange(len(block)), block]
        total -= np.log2((counts + alpha) / (np.arange(len(block)) + alpha * alphabet)).sum()
    return float(total)


def neighbours(nodes: np.ndarray) -> dict[tuple, np.ndarray]:
    sorted_keys = np.sort(keys(nodes))
    out = {}
    for d in FACES:
        k = keys(nodes + np.array(d))
        idx = np.searchsorted(sorted_keys, k).clip(0, len(sorted_keys) - 1)
        out[d] = (sorted_keys[idx] == k).astype(np.int64)
    return out


def report_for(coords: np.ndarray, threshold: int) -> dict:
    no_context = binary = 0.0
    for nodes, occupancy in octree_levels(coords, threshold):
        no_context += adaptive_bits(occupancy, np.zeros(len(occupancy), dtype=np.int64), 256)
        exists, siblings = neighbours(nodes), np.zeros(len(nodes), dtype=np.int64)
        for child in range(8):
            side = [(child >> 2) & 1, (child >> 1) & 1, child & 1]
            context = sum(exists[tuple((1 if s else -1) * (i == axis) for i in range(3))] << (2 - axis)
                          for axis, s in enumerate(side))
            bit = (occupancy >> child) & 1
            forced = (child == 7) & (siblings == 0)   # a node's occupancy is never 0
            binary += adaptive_bits(bit[~forced], (child * 64 + context * 8 + np.minimum(siblings, 7))[~forced], 2)
            siblings += bit
    return {"no_context_bytes": no_context / 8, "binary_context_bytes": binary / 8}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    args = parser.parse_args(argv)
    run_dir = Path(args.run)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    cfg, bitstream, encoder, decoded, result, streams = pilot0.load_run(run_dir)
    parts = ledger(bitstream, decoded)
    estimate = report_for(decoded.anchor_coords.cpu().numpy().astype(np.int64), cfg.model.octree_base_node_threshold)
    total = parts["total"]
    print(json.dumps({"run": str(run_dir.relative_to(ROOT)), "anchors": int(decoded.anchor.shape[0]),
                      "geom_bytes": parts["geom"], "geom_share_pct": 100 * parts["geom"] / total, **estimate,
                      "binary_saving_pct_of_geom": 100 * (parts["geom"] - estimate["binary_context_bytes"]) / parts["geom"],
                      "binary_saving_pct_of_total": 100 * (parts["geom"] - estimate["binary_context_bytes"]) / total}, indent=1))


if __name__ == "__main__":
    main()
