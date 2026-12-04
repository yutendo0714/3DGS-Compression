"""Context-coded anchor octree (E057, docs/experiments/E057_geom_context.md): COSA's anchor coordinates coded with
a per-scene context model instead of one 256-symbol table per level.

COSA's octree (scaffold_codec/octree.py): the Morton-sorted integer coordinates are halved level by level until
fewer than `threshold` nodes remain (the coarse level, coded as raw values with one table); each level's nodes send
one occupancy byte (bit k = child k, k = 4x + 2y + z of the child's low bits) with that level's table (CDF sent).

Here each occupancy byte is coded bit by bit with a logistic model of decodable context:
  - the level's nodes are split into 8 parity classes (x & 1, y & 1, z & 1 of the node); classes are decoded in order
    and, within a class, child bit 0 to 7 for every node of the class at once (a batch);
  - for the child being coded, over its 6 face and 12 edge neighbours at the finer level: how many are known occupied
    and (faces) known empty. Known: the neighbour's parent node is absent (empty), belongs to an earlier class, or is
    the same node with a smaller bit index (nodes of one class are never parents of each other's neighbours);
  - also the bit index, the bits already set in the node, the node's occupied face neighbours at its own level, and
    the level's distance from the finest (0, 1, 2, 3+);
  - one weight per value of each of these and of some pairs and triples with the regime (one-hot features, the logit
    their sum; 601 weights), fitted by the encoder on the whole scene and sent at fp16.
Bits: COSA's rANS coder, one call per batch (last in, first out: the encoder codes the batches in reverse).
The coarse level is coded as COSA codes it. The output order of the coordinates is COSA's decoder's.
"""
import io
import math

import numpy as np
import torch

from .paths import ensure_cosa_importable

FACES = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])
EDGES = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if abs(a) + abs(b) + abs(c) == 2])
CHILD = np.array([[(k >> 2) & 1, (k >> 1) & 1, k & 1] for k in range(8)])
REGIMES = 4
# feature groups: (name, size); the value of each is computed in `features`
GROUPS = (("bit", 8), ("so_far", 9), ("face_occupied", 7), ("face_empty", 7), ("edge_occupied", 13),
          ("node_faces", 7), ("regime", REGIMES), ("bit_so_far", 72), ("face_pair", 49), ("so_far_regime", 9 * REGIMES),
          ("face_empty_regime", 7 * REGIMES), ("face_occupied_regime", 7 * REGIMES), ("bit_face_occupied", 56),
          ("edge_occupied_regime", 13 * REGIMES), ("node_faces_regime", 7 * REGIMES), ("face_pair_regime", 49 * REGIMES))
SIZES = np.array([s for _, s in GROUPS])
OFFSETS = np.concatenate([[0], np.cumsum(SIZES)[:-1]])
PARAMETERS = int(SIZES.sum()) + 1                                   # + the bias


def key(c: np.ndarray) -> np.ndarray:
    c = c.astype(np.int64)
    return (c[:, 0] << 42) | (c[:, 1] << 21) | c[:, 2]


def levels(coords: np.ndarray, threshold: int):
    """COSA's levels: [(nodes, occupancy)] from the coarse level down to the finest, and the coarse coordinates."""
    out = []
    c = torch.from_numpy(coords.astype(np.int64))
    while c.shape[0] >= threshold:
        parents, inv = torch.unique_consecutive(c >> 1, dim=0, return_inverse=True)
        child = ((c[:, 0] & 1) << 2) | ((c[:, 1] & 1) << 1) | (c[:, 2] & 1)
        occ = torch.zeros(parents.shape[0], dtype=torch.int64).scatter_add_(0, inv, 1 << child)
        out.append((parents.numpy(), occ.numpy()))
        c = parents
    return out[::-1], c.numpy()


class Level:
    """One level's nodes (in COSA's order) and what the decoder knows of them."""

    def __init__(self, nodes: np.ndarray, depth_from_finest: int):
        self.nodes = nodes
        self.n = nodes.shape[0]
        keys = key(nodes)
        self.order = np.argsort(keys, kind="stable")
        self.sorted = keys[self.order]
        self.cls = ((nodes[:, 0] & 1) << 2) | ((nodes[:, 1] & 1) << 1) | (nodes[:, 2] & 1)
        self.regime = min(depth_from_finest, REGIMES - 1)
        self.node_faces = sum(self.lookup(nodes + o)[0].astype(np.int64) for o in FACES)

    def lookup(self, q: np.ndarray):
        """(found, index) of the nodes at coordinates q."""
        k = key(q)
        pos = np.clip(np.searchsorted(self.sorted, k), 0, self.n - 1)
        found = self.sorted[pos] == k
        return found, np.where(found, self.order[pos], 0)

    def features(self, rows: np.ndarray, bit: int, occ: np.ndarray) -> np.ndarray:
        """One-hot feature indices (len(rows), groups) of child `bit` of the nodes `rows` (all of one class); `occ`
        holds every bit the decoder knows (others are never read)."""
        cls = self.cls[rows]
        child = self.nodes[rows] * 2 + CHILD[bit]
        counts = {}
        for name, offsets in (("face", FACES), ("edge", EDGES)):
            occupied = np.zeros(len(rows), dtype=np.int64)
            empty = np.zeros(len(rows), dtype=np.int64)
            for o in offsets:
                q = child + o
                found, parent = self.lookup(q >> 1)
                qbit = ((q[:, 0] & 1) << 2) | ((q[:, 1] & 1) << 1) | (q[:, 2] & 1)
                value = (occ[parent] >> qbit) & 1
                known = ~found | (found & (self.cls[parent] < cls)) | (found & (parent == rows) & (qbit < bit))
                occupied += known & found & (value == 1)
                empty += known & ~(found & (value == 1))
            counts[name] = (occupied, empty)
        so_far = np.zeros(len(rows), dtype=np.int64)
        for j in range(bit):
            so_far += (occ[rows] >> j) & 1
        fo, fe = counts["face"]
        eo = np.minimum(counts["edge"][0], 12)
        b = np.full(len(rows), bit, dtype=np.int64)
        r = np.full(len(rows), self.regime, dtype=np.int64)
        nf = self.node_faces[rows]
        values = [b, so_far, fo, fe, eo, nf, r, b * 9 + so_far, fo * 7 + fe, so_far * REGIMES + r, fe * REGIMES + r,
                  fo * REGIMES + r, b * 7 + fo, eo * REGIMES + r, nf * REGIMES + r, (fo * 7 + fe) * REGIMES + r]
        return np.stack(values, 1) + OFFSETS[None]


def batches(level: Level):
    """(class, bit, rows) in decoding order."""
    for c in range(8):
        rows = np.flatnonzero(level.cls == c)
        if len(rows):
            for bit in range(8):
                yield c, bit, rows


def logits(weights: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Sum of the features' fp16 weights (float32, a fixed order) plus the bias."""
    out = np.full(idx.shape[0], weights[-1], dtype=np.float32)
    for g in range(idx.shape[1]):
        out += weights[idx[:, g]]
    return out


def frequencies(logit: np.ndarray) -> torch.Tensor:
    ensure_cosa_importable()
    from scaffold_codec.entropy import quantize_categorical
    t = torch.from_numpy(logit)
    return quantize_categorical(torch.stack([torch.zeros_like(t), t], 1))


def fit(idx: np.ndarray, y: np.ndarray, device="cpu") -> np.ndarray:
    """The weights (fp16 values as float32) minimising the bits of y given the one-hot features (L-BFGS from 0).
    Identical feature rows are merged first (the objective is the same, summed with their counts of 0s and 1s)."""
    rows, inverse = np.unique(idx, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    ones = np.bincount(inverse, weights=y, minlength=len(rows))
    total = np.bincount(inverse, minlength=len(rows)).astype(np.float64)
    i = torch.from_numpy(rows).to(device)
    n1 = torch.from_numpy(ones.astype(np.float32)).to(device)
    n0 = torch.from_numpy((total - ones).astype(np.float32)).to(device)
    count = float(total.sum())
    w = torch.zeros(PARAMETERS, device=device, requires_grad=True)
    optimiser = torch.optim.LBFGS([w], max_iter=300, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        optimiser.zero_grad()
        logit = w[i].sum(1) + w[-1]
        loss = (n1 * torch.nn.functional.softplus(-logit) + n0 * torch.nn.functional.softplus(logit)).sum() / count
        loss.backward()
        return loss

    for _ in range(3):
        optimiser.step(closure)
    return w.detach().cpu().numpy().astype(np.float16).astype(np.float32)


def encode(coords: torch.Tensor, threshold: int, device="cpu") -> tuple[bytes, dict]:
    """Coordinates (Morton-sorted, as COSA keeps them) -> stream, and a report (bits by level, weight bytes)."""
    ensure_cosa_importable()
    from scaffold_codec.entropy import quantize_categorical
    from scaffold_codec.rans_coder import RansEncoder
    lv, coarse = levels(coords.cpu().numpy(), threshold)
    L = len(lv)
    plan, all_idx, all_y = [], [], []
    for depth, (nodes, occ) in enumerate(lv):
        level = Level(nodes, L - 1 - depth)
        for c, bit, rows in batches(level):
            idx = level.features(rows, bit, occ)
            y = (occ[rows] >> bit) & 1
            plan.append((idx, y))
            all_idx.append(idx)
            all_y.append(y)
    weights = fit(np.concatenate(all_idx), np.concatenate(all_y), device)
    encoder = RansEncoder()
    for idx, y in reversed(plan):                                    # last in, first out
        freq = frequencies(logits(weights, idx))
        s = torch.from_numpy(y.astype(np.int64))[:, None]
        selected = freq.gather(1, s)
        ends = freq.cumsum(1, dtype=torch.int32).gather(1, s)
        intervals = torch.cat((ends - selected, selected), 1).to(dtype=torch.uint16).contiguous()
        encoder.encode_categorical(intervals.numpy())
    symbols = torch.from_numpy(coarse.reshape(-1).astype(np.int64))
    assert int(symbols.min()) >= 0 and int(symbols.max()) <= 32767
    counts = torch.bincount(symbols, minlength=1)
    cdf = quantize_categorical(counts.float().log()[None]).cumsum(1, dtype=torch.int32)[0, :-1].to(
        dtype=torch.uint16).numpy()
    encoder.encode_categorical_shared(symbols.to(torch.int16).numpy(), cdf)
    with io.BytesIO() as out:
        out.write(L.to_bytes(1, "little"))
        out.write(coarse.shape[0].to_bytes(4, "little"))
        out.write(cdf.size.to_bytes(2, "little"))
        out.write(cdf.astype("<u2", copy=False).tobytes())
        out.write(weights.astype(np.float16).tobytes())
        out.write(encoder.flush())
        data = out.getvalue()
    return data, {"levels": L, "weight_bytes": 2 * PARAMETERS, "coarse_nodes": int(coarse.shape[0])}


def decode(stream: bytes, device="cpu") -> torch.Tensor:
    ensure_cosa_importable()
    from scaffold_codec.rans_coder import RansDecoder
    with io.BytesIO(stream) as reader:
        L = int.from_bytes(reader.read(1), "little")
        coarse_count = int.from_bytes(reader.read(4), "little")
        cdf_size = int.from_bytes(reader.read(2), "little")
        cdf = np.frombuffer(reader.read(2 * cdf_size), dtype="<u2")
        weights = np.frombuffer(reader.read(2 * PARAMETERS), dtype=np.float16).astype(np.float32)
        decoder = RansDecoder()
        decoder.set_stream(reader.read())
    nodes = decoder.decode_categorical_shared(cdf, coarse_count * 3).astype(np.int64).reshape(-1, 3)
    for depth in range(L):
        level = Level(nodes, L - 1 - depth)
        occ = np.zeros(level.n, dtype=np.int64)
        for c, bit, rows in batches(level):
            freq = frequencies(logits(weights, level.features(rows, bit, occ)))
            cdfs = freq.cumsum(1, dtype=torch.int32)[:, :-1].to(dtype=torch.uint16).contiguous().numpy()
            occ[rows] |= decoder.decode_categorical(cdfs, len(rows)).astype(np.int64) << bit
        parent, child = np.nonzero((occ[:, None] >> np.arange(8)) & 1)         # COSA's order: parents, then children
        nodes = nodes[parent] * 2 + CHILD[child]
    return torch.from_numpy(nodes.astype(np.int32)).to(device).contiguous()
