"""E084 bottom-up (descriptive, CPU only): in the raw 3DGS of dev scenes, Gaussians whose 48 colour values (DC 3 +
rest 45, float32 bit patterns) equal another Gaussian's. For each such Gaussian and the first other member of its
colour group: the differences of opacity (logit), the 3 log-scales and the 4 quaternion values. 3DGS's densification
clones (everything copied, position stepped) and splits (scale / 1.6, i.e. log-scale - 0.470; rotation, opacity and
colour copied; positions sampled), so clones show zero differences and splits -0.470 or +0.470 on every scale axis.

    python e084_colour_copy_pairs.py <n dev scenes>
"""
import math
import sys

import numpy as np
import torch

torch.set_num_threads(2)
sys.path.insert(0, "/workspace/3DGS-Compression/src")
from gsclab import fcgs_bridge as fb          # noqa: E402
from gsclab.fcgs_train import scene_id, splits  # noqa: E402

LOG16 = math.log(1.6)
tot = {}
for ply in splits()["dev"][: int(sys.argv[1])]:
    xyz, fea = fb.read_gaussians_cpu(ply)
    a = fea.numpy().astype(np.float32)
    n = a.shape[0]
    col = np.ascontiguousarray(a[:, :48]).view(np.dtype((np.void, 48 * 4))).ravel()
    _, inv, counts = np.unique(col, return_inverse=True, return_counts=True)
    dup = counts[inv] > 1
    first = np.full(counts.shape[0], -1, dtype=np.int64)
    order = np.argsort(inv, kind="stable")
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    first = order[starts]                          # each group's first member (lowest index)
    i = np.nonzero(dup)[0]
    j = first[inv[i]]
    other = np.where(j == i, order[starts[inv[i]] + 1], j)      # the first member, or the second for the first
    d = a[i, 48:] - a[other, 48:]                  # opacity 1, log-scale 3, rotation 4
    op, sc, ro = d[:, 0], d[:, 1:4], d[:, 4:8]
    same_op = np.abs(op) == 0
    same_ro = np.all(ro == 0, 1)
    same_sc = np.all(sc == 0, 1)
    split_sc = np.all(np.abs(np.abs(sc) - LOG16) < 1e-3, 1)
    dist = np.linalg.norm(xyz.numpy()[i] - xyz.numpy()[other], axis=1)
    size = np.exp(a[i, 49:52]).max(1)
    stats = {"gaussians": n, "colour_dup": int(dup.sum()), "groups>1": int((counts > 1).sum()),
             "max_group": int(counts.max()), "same_op": int(same_op.sum()), "same_rot": int(same_ro.sum()),
             "same_scale": int(same_sc.sum()), "split_scale": int(split_sc.sum()),
             "clone(all same)": int((same_op & same_ro & same_sc).sum()),
             "split(sc +-log1.6, rot & op same)": int((split_sc & same_ro & same_op).sum()),
             "rot same, op diff": int((same_ro & ~same_op).sum())}
    print(scene_id(ply)[:12], {k: (v if k in ("gaussians", "groups>1", "max_group") else
                                   f"{v} ({100 * v / max(int(dup.sum()), 1):.1f}%)" if k != "colour_dup" else
                                   f"{v} ({100 * v / n:.2f}% of all)") for k, v in stats.items()}, flush=True)
    q = np.quantile(np.abs(sc[~same_sc & ~split_sc]).ravel(), [0.1, 0.5, 0.9]) if (~same_sc & ~split_sc).any() else []
    print("   |d log-scale| quantiles (pairs neither same nor split):", np.round(q, 4),
          " distance / size median:", np.round(np.median(dist / np.maximum(size, 1e-9)), 3), flush=True)
    for k, v in stats.items():
        tot[k] = tot.get(k, 0) + v
print("all", tot)
