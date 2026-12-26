"""How anisotropic is the space in which the memory looks for the nearest rows (FCGS divides each axis by its own standard deviation)?
Per dev scene's first part: the axes' standard deviations over their geometric mean, and for drawn rows of stages 1-3 how many of the
64 (16, 1) nearest are the same in the real space, and how much nearer the real space's are (real distance)."""
import sys, time
import numpy as np, torch
from scipy.spatial import cKDTree
from gsclab import fcgs_bridge as fb
from gsclab.fcgs_train import parts_of, scene_id, splits
from gsclab.fcgs_entropy import _groups
from gsclab.fcgs_geo import voxels
torch.set_num_threads(3)
for ply in splits()["dev"][int(sys.argv[1]): int(sys.argv[2])]:
    t0 = time.time()
    xyz, _, count = parts_of(ply, device="cpu")
    grid, pos, lo, hi = voxels(xyz[: fb.STEP])
    pts, n = pos.astype(np.float64), len(pos)
    std = pts.std(0)
    cum = _groups(n)
    rng = np.random.default_rng(0)
    rows = np.sort(rng.choice(np.arange(cum[1], n), 6000, replace=False))
    st = np.searchsorted(np.asarray(cum[1:4]), rows, side="right")
    norm = np.clip((pts - pts.mean(0)) / (6 * std) + 0.5, 0, 1)                # FCGS's norm_xyz: 3 standard deviations to each side, cut
    out = ((pts - pts.mean(0)) / (6 * std) + 0.5 != norm).any(1)
    same, ratio = {1: [], 16: [], 64: []}, {1: [], 16: [], 64: []}
    for g in (1, 2, 3):
        r = rows[st == g]
        _, a = cKDTree(norm[: cum[g]]).query(norm[r], k=64, workers=3)
        d, b = cKDTree(pts[: cum[g]]).query(pts[r], k=64, workers=3)
        da = np.sort(np.linalg.norm(pts[a] - pts[r][:, None], axis=-1), 1)
        for k in same:
            same[k] += [len(np.intersect1d(u, v)) / k for u, v in zip(a[:, :k], b[:, :k])]
            ratio[k] += list(np.log((np.linalg.norm(pts[a[:, :k]] - pts[r][:, None], axis=-1).mean(1) + 1e-12) / (d[:, :k].mean(1) + 1e-12)))
    e = std / np.exp(np.log(std).mean())
    print(scene_id(ply)[:8], count, "std over their geometric mean", np.round(e, 2), f"largest/smallest {std.max() / std.min():.2f};",
          f"rows cut at the box {100 * out.mean():.1f} %;", "; ".join(f"{k} nearest: {np.mean(same[k]):.2f} the same, mean distance x{np.exp(np.mean(ratio[k])):.3f}" for k in same), f"{time.time() - t0:.0f} s", flush=True)
