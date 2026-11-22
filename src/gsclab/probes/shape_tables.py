"""Probe (E036): would a dictionary of distribution shapes, learnt on other scenes and kept by the codec, code
COSA's symbols in fewer bits than its Gaussian tables?

COSA codes every symbol r = round((x - mu) * s) with the 16-bit table of the discretised Gaussian of its scale
level l (128 levels, sigma 0.1-256): the shape is fixed, only sigma is predicted. In the standardised space
(r given l) symbols of every scene and stream are comparable, the one space COSA already shares across scenes
(route (d) of the dictionary theme, docs/RESEARCH_PLAN.md section 7). On finished runs (E023's O3, folded, as
compress() codes; nothing retrained), per stream group (features, offsets, Gaussian scaling, position scaling,
anchor latent):

    B0      the coder's real cost of COSA's symbols (gsclab.probes.coder_rate; reproduces the ledger)
    G_ideal COSA's Gaussian priced as the tables are (the reference for the savings)
    T_in    one table per scale level estimated on the run itself (in-sample: the most a table per level can do)
    T_loso  the same tables estimated on the runs of the other development scenes (all three rates), applied to
            this one: a fixed table the decoder keeps, not sent
    G_loso  only the level's Gaussian sigma refitted on the other scenes (a per-level scale correction, the shape
            kept): separates "wrong sigma" from "wrong shape"

A table is the pmf of r over -R..R (R = 64) with add-0.5 smoothing per level (counts pooled over the runs used);
levels with fewer than MIN_COUNT symbols in the estimate keep the Gaussian. Only levels with sigma <= 8 get a
table (no mass beyond R there); higher levels, and any symbol beyond R, keep the coder's cost. Savings are
against G_ideal, COSA's Gaussian priced the same way (ideal -log2 p on the tabled levels): the tables' and the
Gaussian's 16-bit quantisation then cancel (both below 0.1 %).

    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.shape_tables [--runs ...]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..paths import OUTPUTS, ROOT
from .coder_rate import symbol_bits
from .context_headroom import COLLAPSED, LAMBDAS, SCENES, default_runs, extract

EXP = "E036"
R = 64
SIGMA_MAX = 8.0
LEVELS = 128
MIN_COUNT = 2000
GROUPS = ("feat", "offset", "gaussian_scaling", "position_scaling", "latent")
CACHE = OUTPUTS / EXP / "symbols"


def group_of(stream: str) -> str:
    return "latent" if stream.startswith("latent") else stream


@torch.no_grad()
def symbols(run: Path) -> dict:
    """{group: (symbols int64, levels int64, B0 bits float64)} of the run's coded elements (numpy, cached)."""
    rel = run.resolve().relative_to(OUTPUTS / "E023")
    cache = CACHE / rel / "symbols.npz"
    if cache.exists():
        z = np.load(cache)
        return {g: (z[f"{g}_r"], z[f"{g}_l"], z[f"{g}_b"]) for g in GROUPS if f"{g}_r" in z}
    data = extract(run)
    out = {}
    for name, s in data["streams"].items():
        r = (s["target"] - s["mean0"]).round()
        level = s["index0"].round().clamp(0, LEVELS - 1)
        bits = symbol_bits(r, level)[s["coded"]].double()
        if bits.sum() < COLLAPSED:
            continue
        g = group_of(name)
        parts = (r[s["coded"]].long().cpu().numpy(), level[s["coded"]].long().cpu().numpy(), bits.cpu().numpy())
        out[g] = parts if g not in out else tuple(np.concatenate([a, b]) for a, b in zip(out[g], parts))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"{g}_{k}": v for g, t in out.items() for k, v in zip("rlb", t)})
    return out


def gaussian_pmf(sigma: float) -> np.ndarray:
    """Discretised Gaussian over -R..R (mass beyond R left to the escape)."""
    edges = (np.arange(-R, R + 2) - 0.5) / sigma
    cdf = 0.5 * np.vectorize(math.erfc)(-edges / math.sqrt(2))
    return np.diff(cdf)


def sigma_of(level: int) -> float:
    return 0.1 * math.exp(level * math.log(2560.0) / (LEVELS - 1))


def counts(parts: list[tuple]) -> np.ndarray:
    """(levels, 2R + 1) symbol counts pooled over runs."""
    c = np.zeros((LEVELS, 2 * R + 1))
    for r, level, _ in parts:
        inside = np.abs(r) <= R
        np.add.at(c, (level[inside], r[inside] + R), 1)
    return c


def table_levels() -> int:
    """Levels whose sigma is at most SIGMA_MAX get a table (beyond R = 64 there is then no mass to speak of)."""
    return max(lv for lv in range(LEVELS) if sigma_of(lv) <= SIGMA_MAX) + 1


def priced(r: np.ndarray, level: np.ndarray, b0: np.ndarray, pmf_of) -> float:
    """Bits of the symbols: levels below table_levels() under pmf_of(level) (symbols beyond R, and every symbol
    of a higher level, keep the coder's cost b0)."""
    total = 0.0
    tabled = (level < table_levels()) & (np.abs(r) <= R)
    total += b0[~tabled].sum()
    for lv in np.unique(level[tabled]):
        sel = tabled & (level == lv)
        total += -np.log2(pmf_of(lv)[r[sel] + R]).sum()
    return float(total)


def table_bits(r, level, b0, c) -> float:
    """Per-level tables from the counts c (add-0.5 smoothing; the Gaussian where a level has fewer than MIN_COUNT
    symbols)."""
    def pmf_of(lv):
        n = c[lv].sum()
        if n >= MIN_COUNT:
            return (c[lv] + 0.5) / (n + 0.5 * (2 * R + 1))
        return np.maximum(gaussian_pmf(sigma_of(lv)), 1e-12)
    return priced(r, level, b0, pmf_of)


def refit_sigma_bits(r, level, b0, c) -> float:
    """Each level's Gaussian with sigma refitted by maximum likelihood on the counts c (the shape kept)."""
    grid = np.exp(np.linspace(-1.0, 1.0, 81))

    def pmf_of(lv):
        sigma = sigma_of(lv)
        if c[lv].sum() >= MIN_COUNT:
            scores = [float((c[lv] * np.log(np.maximum(gaussian_pmf(sigma * f), 1e-12))).sum()) for f in grid]
            sigma *= grid[int(np.argmax(scores))]
        return np.maximum(gaussian_pmf(sigma), 1e-12)
    return priced(r, level, b0, pmf_of)


def gaussian_bits(r, level, b0) -> float:
    """The same pricing with COSA's own Gaussian (ideal -log2 p): the reference for the tables' bits."""
    return priced(r, level, b0, lambda lv: np.maximum(gaussian_pmf(sigma_of(lv)), 1e-12))


def scene_of(run: Path) -> str:
    return run.parent.name


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="*", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=OUTPUTS / EXP / "shape_tables.json")
    args = parser.parse_args(argv)
    runs = [Path(r).resolve() for r in args.runs] if args.runs else default_runs()
    start = time.time()
    data = {run: symbols(run) for run in runs}
    print(f"symbols of {len(runs)} runs in {time.time() - start:.0f} s", flush=True)
    report = {"exp": EXP, "R": R, "min_count": MIN_COUNT, "runs": []}
    for run in runs:
        file_bits = 8 * len((run / "scene.bin").read_bytes())
        row = {"run": str(run.relative_to(ROOT)), "file_bits": file_bits, "groups": {}}
        for g, (r, level, b0) in data[run].items():
            own = counts([data[run][g]])
            others = counts([data[o][g] for o in runs if scene_of(o) != scene_of(run) and g in data[o]])
            row["groups"][g] = {"B0": float(b0.sum()), "G_ideal": gaussian_bits(r, level, b0),
                                "T_in": table_bits(r, level, b0, own), "T_loso": table_bits(r, level, b0, others),
                                "G_loso": refit_sigma_bits(r, level, b0, others),
                                "symbols": int(len(r)), "zero_share": float((r == 0).mean())}
        report["runs"].append(row)
        saved = {k: 100 * sum(v["G_ideal"] - v[k] for v in row["groups"].values()) / file_bits
                 for k in ("T_in", "T_loso", "G_loso")}
        print(f"{row['run']}: saving vs the Gaussian (% of the file) " + "  ".join(f"{k} {v:+.2f}" for k, v in saved.items()),
              flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
