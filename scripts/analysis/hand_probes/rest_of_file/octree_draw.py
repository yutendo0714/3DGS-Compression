"""How many bits the positions need when a small network reads the octree around each node, beside G-PCC's bytes: the nodes of every level (a draw), their 8 child bits one after another.
octree.py <out.pt> <scenes>: writes the drawn nodes with their contexts and G-PCC's bits."""
import math, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[4] / "src"))
from gsclab import fcgs_bridge as F
from gsclab.fcgs_train import splits, scene_id

DRAW = 40_000
def spread(v):                                          # 16 bits -> every third bit
    v = v.astype(np.uint64)
    for s, m in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        v = (v | (v << np.uint64(s))) & np.uint64(m)
    return v
def morton(c): return (spread(c[:, 0]) << np.uint64(2)) | (spread(c[:, 1]) << np.uint64(1)) | spread(c[:, 2])
OFF = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
CAUSAL = np.array([(a, b, c) for a in (-1, 0) for b in (-1, 0) for c in (-1, 0) if (a, b, c) != (0, 0, 0)])

def look(keys, bytes_, c, off, side):
    """The child byte of the neighbour at `off` (0: empty)."""
    q = c + off
    ok = ((q >= 0) & (q < side)).all(1)
    k = morton(np.where(ok[:, None], q, 0))
    i = np.searchsorted(keys, k).clip(max=len(keys) - 1)
    return np.where(ok & (keys[i] == k), bytes_[i], 0).astype(np.uint8)

got = {}
sys.path.insert(0, str(F.FCGS_ROOT))
plys = sorted(splits()["dev"], key=lambda p: p.stat().st_size)[: int(sys.argv[2])]
rng = np.random.default_rng(0)
for ply in plys:
    t0 = time.time()
    xyz, _ = F.read_gaussians_cpu(ply)
    xyz = xyz.numpy()[: F.STEP]                         # the first part, as FCGS codes it
    lo, hi = xyz.min(0), xyz.max(0)
    vox = np.round((xyz - lo) / (hi - lo) * 65535).astype(np.int64)
    with tempfile.TemporaryDirectory() as tmp:          # G-PCC as FCGS calls it
        from model import gpcc_utils as G
        G.write_ply_geo_ascii(geo_data=vox.astype(np.float32), ply_path=f"{tmp}/a.ply")
        G.gpcc_encode(encoder_path=str(F.TMC3), ply_path=f"{tmp}/a.ply", bin_path=f"{tmp}/a.bin")
        gpcc = Path(f"{tmp}/a.bin").stat().st_size * 8
    leaf, copies = np.unique(morton(vox), return_counts=True)
    rec = {"n": len(vox), "leaves": len(leaf), "gpcc": gpcc, "levels": {}}
    parent = None
    for L in range(16):                                 # nodes of level L (side 2^L), their children at L + 1
        child = np.unique(leaf >> np.uint64(3 * (15 - L)))
        node, start = np.unique(child >> np.uint64(3), return_index=True)
        occ = np.bitwise_or.reduceat(np.left_shift(1, (child & np.uint64(7)).astype(np.int64)), start).astype(np.uint8)
        pick = np.sort(rng.choice(len(node), min(DRAW, len(node)), replace=False))
        x = np.zeros((len(pick), 3), np.int64)
        for a in range(3):
            for b in range(L):
                x[:, a] |= ((node[pick] >> np.uint64(3 * b + 2 - a)).astype(np.int64) & 1) << b
        ns = np.stack([look(node, np.full(len(node), 1, np.uint8), x, o, 1 << L) for o in OFF], 1)
        cs = np.stack([look(node, occ, x, o, 1 << L) for o in CAUSAL], 1)
        up = np.zeros(len(pick), np.uint8)
        if parent is not None:
            up = parent[1][np.searchsorted(parent[0], node[pick] >> np.uint64(3))]
        rec["levels"][L] = {"nodes": len(node), "occ": occ[pick], "near": ns, "causal": cs, "up": up, "which": (node[pick] & np.uint64(7)).astype(np.uint8)}
        parent = (node, occ)
    got[scene_id(ply)] = rec
    single = [int((np.bitwise_count(r["occ"]) == 1).mean() * 100) if hasattr(np, "bitwise_count") else -1 for r in rec["levels"].values()]
    print(scene_id(ply)[:12], len(vox), "leaves", len(leaf), f"G-PCC {gpcc / len(vox):.3f} bits a point; nodes a point by level:", " ".join(f"{r['nodes'] / len(vox):.2f}" for r in rec["levels"].values()), f"{time.time() - t0:.0f} s", flush=True)
torch.save(got, sys.argv[1])
