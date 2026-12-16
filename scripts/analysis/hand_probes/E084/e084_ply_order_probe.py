"""CPU-only look at the PLY order of dev scenes (descriptive): for each Gaussian, its nearest neighbour in 3D
(world positions) over the whole scene, and whether that neighbour lies in an earlier part, the same part or a
later part (parts = 1M-row chunks of the PLY order, as FCGS codes them); and how alike the raw attributes of
nearest pairs are (log-scale, opacity logit, normalised rotation, DC colour), by part."""
import sys
import numpy as np
sys.path.insert(0, "/workspace/3DGS-Compression/src")
from scipy.spatial import cKDTree
from gsclab import fcgs_bridge as fb
from gsclab.fcgs_train import scene_id, splits

STEP = fb.STEP
dev = splits()["dev"]
for ply in [dev[i] for i in map(int, sys.argv[1:])]:
    xyz, fea = fb.read_gaussians_cpu(ply)
    xyz, fea = xyz.numpy().astype(np.float64), fea.numpy()
    n = len(xyz)
    part = np.arange(n) // STEP
    d, j = cKDTree(xyz).query(xyz, k=2, workers=2)
    j, d = j[:, 1], d[:, 1]
    dc, op, sc, ro = fea[:, 0:3], fea[:, 48], fea[:, 49:52], fea[:, 52:56]
    ron = ro / np.linalg.norm(ro, axis=1, keepdims=True)
    dot = np.abs((ron * ron[j]).sum(1))
    print(f"{scene_id(ply)[:8]} n={n} parts={part.max() + 1}")
    for k in range(part.max() + 1):
        m = part == k
        pj = part[j[m]]
        print(f"  part {k}: nn in earlier part {100 * np.mean(pj < k):5.1f}%  same {100 * np.mean(pj == k):5.1f}%  "
              f"later {100 * np.mean(pj > k):5.1f}% | median |i-j| {int(np.median(np.abs(np.arange(n)[m] - j[m])))} | "
              f"median nn dist {np.median(d[m]):.2e} | identical-ish: scale {100 * np.mean(np.abs(sc[m] - sc[j[m]]).max(1) < 0.05):5.1f}% "
              f"rot {100 * np.mean(dot[m] > 0.999):5.1f}% opacity {100 * np.mean(np.abs(op[m] - op[j[m]]) < 0.1):5.1f}% "
              f"dc {100 * np.mean(np.abs(dc[m] - dc[j[m]]).max(1) < 0.05):5.1f}%", flush=True)
