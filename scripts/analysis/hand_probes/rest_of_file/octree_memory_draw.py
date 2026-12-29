"""What a scene's earlier parts know of a later part's positions. The nodes of the second part's octree (as octree_draw.py draws them, G-PCC's bytes beside), with what the first part's rows say about each node's
eight children: how many of them stand in the 4 x 4 x 4 cells around (the children and one cell more on every side), and how dense the first part's Gaussians themselves are at the children (the 16 nearest, each spread
as its own shape times 0.5, 1 and 2).
octree_memory_draw.py <out.pt> <the first and the last of dev's scenes, by size> [draw]"""
import subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parent))
from gsclab import fcgs_bridge as F
from gsclab.fcgs_train import splits, scene_id
torch.set_num_threads(4)
sys.path.insert(0, str(F.FCGS_ROOT))

DRAW = int(sys.argv[3]) if len(sys.argv) > 3 else 20_000
NEAR, WIDTHS = 16, (0.5, 1.0, 2.0)


def spread(v):                                          # 16 bits -> every third bit
    v = v.astype(np.uint64)
    for s, m in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        v = (v | (v << np.uint64(s))) & np.uint64(m)
    return v


def morton(c): return (spread(c[..., 0]) << np.uint64(2)) | (spread(c[..., 1]) << np.uint64(1)) | spread(c[..., 2])


OFF = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
CAUSAL = np.array([(a, b, c) for a in (-1, 0) for b in (-1, 0) for c in (-1, 0) if (a, b, c) != (0, 0, 0)])
CELLS = np.array([(a, b, c) for a in range(-1, 3) for b in range(-1, 3) for c in range(-1, 3)])                       # (in children's cells, from the node's own corner)
CHILD = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])                                       # (child j has the bits a b c of j: as the Morton code has them)


def look(keys, bytes_, c, off, side):
    """The child byte of the neighbour at `off` (0: empty)."""
    q = c + off
    ok = ((q >= 0) & (q < side)).all(1)
    k = morton(np.where(ok[:, None], q, 0))
    i = np.searchsorted(keys, k).clip(max=len(keys) - 1)
    return np.where(ok & (keys[i] == k), bytes_[i], 0).astype(np.uint8)


def columns(ply, rows):
    """x y z, log scales, rotation of the first `rows` rows, straight from the file."""
    with open(ply, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
    names = [l.split()[2] for l in head.decode().splitlines() if l.startswith("property")]
    n = int([l for l in head.decode().splitlines() if l.startswith("element vertex")][0].split()[2])
    data = np.memmap(ply, np.float32, "r", len(head), (n, len(names)))
    want = [names.index(k) for k in ("x", "y", "z", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")]
    out = np.concatenate([np.array(data[a: a + 200_000])[:, want] for a in range(0, min(rows, n), 200_000)])[: rows]
    return out, n


def shapes(log_scales, q, unit):
    """[n, 3, 3]: the Gaussians' covariances in the part's voxels (unit: voxels a length, by axis)."""
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    R = np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    M = (unit[None, :, None] * R * np.exp(log_scales)[:, None, :]).astype(np.float64)
    return torch.from_numpy(M @ M.transpose(0, 2, 1))                                   # (double: the thinnest are thousands of times thinner than they are long)


def dense(at, h, who, place, cov):
    """[nodes, widths, 8] and [nodes, widths]: how the density of the named Gaussians is shared among a node's children, and the log of how many points they put there. at: the nodes' corners; h: their side."""
    out, whole = [], []
    child = torch.from_numpy(CHILD.astype(np.float32)) * (h / 2) + h / 4
    for a in range(0, len(at), 5000):
        i = who[a: a + 5000]
        d = at[a: a + 5000, None, None] + child[None, None] - place[i][:, :, None]                                  # [m, NEAR, 8, 3]
        one, all_ = [], []
        for w in WIDTHS:
            c = cov[i] * w * w + torch.eye(3, dtype=torch.double) * (h * h / 48 + 1 / 12)
            c = c + torch.eye(3, dtype=torch.double) * 1e-10 * torch.diagonal(c, dim1=2, dim2=3).sum(2)[..., None, None]
            low = torch.linalg.cholesky(c)
            z = torch.linalg.solve_triangular(low, d.double().transpose(2, 3), upper=False)
            log = -0.5 * z.pow(2).sum(2) - torch.diagonal(low, dim1=2, dim2=3).log().sum(2, keepdim=True) - 1.5 * np.log(2 * np.pi)      # [m, NEAR, 8]
            log = log.logsumexp(1)
            t = log.logsumexp(1)
            one.append((log - t[:, None]).clamp(min=-12))
            all_.append((t + 3 * np.log(h / 2)).clamp(-20, 12))
        out.append(torch.stack(one, 1).float()), whole.append(torch.stack(all_, 1).float())
    return torch.cat(out).numpy().astype(np.float16), torch.cat(whole).numpy().astype(np.float16)


first, last = (int(v) for v in sys.argv[2].split(","))
got, rng = {}, np.random.default_rng(0)
for ply in sorted(splits()["dev"], key=lambda p: p.stat().st_size)[first: last + 1]:
    t0 = time.time()
    rows, n = columns(ply, 2 * F.STEP)
    before, xyz = rows[: F.STEP], rows[F.STEP:, :3]
    lo, hi = xyz.min(0), xyz.max(0)
    unit = 65535 / (hi - lo)
    vox = np.round((xyz - lo) * unit).astype(np.int64)
    place = (before[:, :3] - lo) * unit
    inside = ((place > -65536) & (place < 2 * 65536)).all(1)                                                         # (what lies a whole box away says nothing)
    place, cov = place[inside], shapes(before[inside, 3:6], before[inside, 6:], unit)
    tree = cKDTree(place)
    held = np.round(place).astype(np.int64)
    held = held[((held >= 0) & (held < 65536)).all(1)]
    old = np.sort(morton(held))
    with tempfile.TemporaryDirectory() as tmp:          # G-PCC as FCGS calls it
        from model import gpcc_utils as G
        G.write_ply_geo_ascii(geo_data=vox.astype(np.float32), ply_path=f"{tmp}/a.ply")
        G.gpcc_encode(encoder_path=str(F.TMC3), ply_path=f"{tmp}/a.ply", bin_path=f"{tmp}/a.bin")
        gpcc = Path(f"{tmp}/a.bin").stat().st_size * 8
    leaf = np.unique(morton(vox))
    rec = {"n": len(vox), "whole": n, "leaves": len(leaf), "gpcc": gpcc, "levels": {}}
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
        # the earlier part's rows: how many in each of the 64 cells of the children's size, and how dense at the children
        cell = 2 * x[:, None] + CELLS[None]
        ok = ((cell >= 0) & (cell < 2 << L)).all(2)
        key = morton(np.where(ok[..., None], cell, 0))
        shift = np.uint64(3 * (15 - L))
        many = np.searchsorted(old, (key + np.uint64(1)) << shift) - np.searchsorted(old, key << shift)
        h = float(1 << (16 - L))
        at = x * h - 0.5
        far, who = tree.query(at + h / 2, NEAR, workers=4)
        share, total = dense(torch.from_numpy(at.astype(np.float32)), h, torch.from_numpy(who), torch.from_numpy(place), cov)
        rec["levels"][L] = {"nodes": len(node), "occ": occ[pick], "near": ns, "causal": cs, "up": up, "which": (node[pick] & np.uint64(7)).astype(np.uint8),
                            "many": np.log1p(np.where(ok, many, 0)).astype(np.float16), "share": share, "total": total, "far": np.log((far[:, [0, 3, 15]] + 0.5) / h).astype(np.float16)}
        parent = (node, occ)
    got[scene_id(ply)] = rec
    print(scene_id(ply)[:12], len(vox), "of", n, f"G-PCC {gpcc / len(vox):.3f} bits a point; nodes a point by level:", " ".join(f"{r['nodes'] / len(vox):.2f}" for r in rec["levels"].values()), f"{time.time() - t0:.0f} s", flush=True)
    torch.save(got, sys.argv[1])
