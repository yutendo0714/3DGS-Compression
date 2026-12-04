"""Snapped anchor coordinates (E059, docs/experiments/E059_snapped_anchors.md): the finest L octree levels dropped for
anchors alone in their cell of 2^L x 2^L x 2^L fine voxels.

Such an anchor moves to its cell's centre (cell * 2^L + (2^L - 1) / 2 per axis, in fine-voxel units: a half-integer
for L = 1) and the encoder compensates its offsets (offset' = offset - delta / position scaling), so its neural
Gaussians keep their positions before quantisation. A cell with two or more anchors keeps them exactly.

Stream: L (1 byte); the cells' coordinates (gsclab.geomcoder's context-coded octree, with its own length); per cell
in the cells' order a flag (alone or not), with one probability per number of occupied face-neighbour cells (7, sent
as fp16 logits); for the cells that are not alone, their L levels of occupancy bytes, bit by bit with one probability
per (level below the cell, bit) (8 L, fp16 logits). COSA's rANS coder throughout.

The decoded coordinates (float, fine-voxel units) come in COSA's order (cells in Morton order, a cell's anchors in
Morton order), which is the encoder's anchor order, so the attribute streams need no reordering.
"""
import io
import math

import numpy as np
import torch

from . import geomcoder as gc
from .paths import ensure_cosa_importable

FACES = gc.FACES


def cells_of(coords: np.ndarray, levels: int):
    """(cells in Morton order, each anchor's cell index, anchors per cell)."""
    t = torch.from_numpy(coords.astype(np.int64))
    cells, inverse, counts = torch.unique_consecutive(t >> levels, dim=0, return_inverse=True, return_counts=True)
    return cells.numpy(), inverse.numpy(), counts.numpy()


def snapped(coords: np.ndarray, levels: int) -> np.ndarray:
    """The decoded coordinates (float64, fine-voxel units): alone anchors at their cell's centre."""
    cells, inverse, counts = cells_of(coords, levels)
    out = coords.astype(np.float64).copy()
    alone = counts[inverse] == 1
    out[alone] = cells[inverse[alone]] * (2 ** levels) + (2 ** levels - 1) / 2.0
    return out


def neighbour_counts(cells: np.ndarray) -> np.ndarray:
    keys = gc.key(cells)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    total = np.zeros(len(cells), dtype=np.int64)
    for o in FACES:
        k = gc.key(cells + o)
        pos = np.clip(np.searchsorted(sorted_keys, k), 0, len(cells) - 1)
        total += sorted_keys[pos] == k
    return total


def subtree_bytes(coords: np.ndarray, levels: int) -> list[np.ndarray]:
    """For the anchors of the cells that are not alone (in the cells' order): the occupancy bytes of each level below
    the cell, coarsest first, in COSA's order (nodes in Morton order)."""
    out = []
    t = torch.from_numpy(coords.astype(np.int64))
    for depth in range(levels - 1, -1, -1):            # nodes of the level (depth + 1) above the anchors
        nodes, inverse = torch.unique_consecutive(t >> (depth + 1), dim=0, return_inverse=True)
        level = t >> depth
        child = ((level[:, 0] & 1) << 2) | ((level[:, 1] & 1) << 1) | (level[:, 2] & 1)
        bits = torch.zeros(nodes.shape[0], 8, dtype=torch.bool)   # several anchors may share a child: each once
        bits[inverse, child] = True
        occ = (bits.to(torch.int64) << torch.arange(8)).sum(1)
        out.append(occ.numpy())
    return out


def fit_probabilities(ones: np.ndarray, total: np.ndarray) -> np.ndarray:
    """fp16 logits of (ones + 1/2) / (total + 1) per context."""
    p = (ones + 0.5) / (total + 1.0)
    return np.log(p / (1 - p)).astype(np.float16).astype(np.float32)


def binary_intervals(logit: np.ndarray, bits: np.ndarray) -> np.ndarray:
    freq = gc.frequencies(logit.astype(np.float32))
    s = torch.from_numpy(bits.astype(np.int64))[:, None]
    selected = freq.gather(1, s)
    ends = freq.cumsum(1, dtype=torch.int32).gather(1, s)
    return torch.cat((ends - selected, selected), 1).to(dtype=torch.uint16).contiguous().numpy()


def binary_cdfs(logit: np.ndarray) -> np.ndarray:
    freq = gc.frequencies(logit.astype(np.float32))
    return freq.cumsum(1, dtype=torch.int32)[:, :-1].to(dtype=torch.uint16).contiguous().numpy()


def encode(coords: torch.Tensor, levels: int, threshold: int, device="cpu") -> tuple[bytes, dict]:
    ensure_cosa_importable()
    from scaffold_codec.rans_coder import RansEncoder
    c = coords.cpu().numpy().astype(np.int64)
    cells, inverse, counts = cells_of(c, levels)
    alone = (counts == 1).astype(np.int64)
    cell_stream, report = gc.encode(torch.from_numpy(cells.astype(np.int32)), threshold, device)
    nb = neighbour_counts(cells)
    flag_logits = fit_probabilities(np.bincount(nb, weights=alone, minlength=7), np.bincount(nb, minlength=7) * 1.0)
    kept = c[(counts[inverse] > 1)]
    sub = subtree_bytes(kept, levels) if len(kept) else [np.zeros(0, dtype=np.int64)] * levels
    sub_bits = [((s[:, None] >> np.arange(8)) & 1) for s in sub]
    sub_logits = np.concatenate([fit_probabilities(b.sum(0), np.full(8, len(b), dtype=np.float64)) for b in sub_bits])
    encoder = RansEncoder()
    for depth in reversed(range(levels)):                            # last in, first out
        b = sub_bits[depth]
        for bit in reversed(range(8)):
            if len(b):
                encoder.encode_categorical(binary_intervals(np.full(len(b), sub_logits[8 * depth + bit]), b[:, bit]))
    encoder.encode_categorical(binary_intervals(flag_logits[nb], alone))
    with io.BytesIO() as out:
        out.write(levels.to_bytes(1, "little"))
        out.write(len(cell_stream).to_bytes(4, "little"))
        out.write(cell_stream)
        out.write(flag_logits.astype(np.float16).tobytes())
        out.write(sub_logits.astype(np.float16).tobytes())
        out.write(encoder.flush())
        data = out.getvalue()
    report.update(levels=levels, cells=int(len(cells)), alone_fraction=float(alone.mean()), cell_stream_bytes=len(cell_stream))
    return data, report


def decode(stream: bytes, device="cpu") -> torch.Tensor:
    """Float coordinates (fine-voxel units) in COSA's order."""
    ensure_cosa_importable()
    from scaffold_codec.rans_coder import RansDecoder
    with io.BytesIO(stream) as reader:
        levels = int.from_bytes(reader.read(1), "little")
        n = int.from_bytes(reader.read(4), "little")
        cells = gc.decode(reader.read(n)).numpy().astype(np.int64)
        flag_logits = np.frombuffer(reader.read(2 * 7), dtype=np.float16).astype(np.float32)
        sub_logits = np.frombuffer(reader.read(2 * 8 * levels), dtype=np.float16).astype(np.float32)
        decoder = RansDecoder()
        decoder.set_stream(reader.read())
    nb = neighbour_counts(cells)
    alone = decoder.decode_categorical(binary_cdfs(flag_logits[nb]), len(cells)).astype(bool)
    nodes = cells[~alone]                                            # the kept cells' subtrees, coarsest level first
    for depth in range(levels):
        occ = np.zeros(len(nodes), dtype=np.int64)
        for bit in range(8):
            if len(nodes):
                occ |= decoder.decode_categorical(binary_cdfs(np.full(len(nodes), sub_logits[8 * depth + bit])),
                                                  len(nodes)).astype(np.int64) << bit
        parent, child = np.nonzero((occ[:, None] >> np.arange(8)) & 1)
        nodes = nodes[parent] * 2 + gc.CHILD[child]
    # merge: cells in order; an alone cell gives its centre, a kept cell its anchors (consecutive in `nodes`, in the
    # kept cells' order)
    size = 2 ** levels
    per_cell = np.ones(len(cells), dtype=np.int64)
    if len(nodes):
        _, kept_counts = torch.unique_consecutive(torch.from_numpy(nodes >> levels), dim=0, return_counts=True)
        kept_counts = kept_counts.numpy()
        assert len(kept_counts) == int((~alone).sum())
        per_cell[~alone] = kept_counts
    first = np.concatenate([[0], np.cumsum(per_cell)[:-1]])
    out = np.empty((int(per_cell.sum()), 3), dtype=np.float64)
    out[first[alone]] = cells[alone] * size + (size - 1) / 2.0
    if len(nodes):
        within = np.arange(len(nodes)) - np.repeat(np.cumsum(kept_counts) - kept_counts, kept_counts)
        out[np.repeat(first[~alone], kept_counts) + within] = nodes
    return torch.from_numpy(out).to(device)
