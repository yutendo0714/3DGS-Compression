"""Rows for a look at how much of a decoded colour's error the decoder can take back (E103, before its note): of each scene some rows of the whole decoded scene, at three rates, with what the decoder
holds of their nearest Gaussians, on every side and of either path, and the colours that they had before the coding.

    e103_rows.py <out folder> <train|dev> <scenes at most> <rows a scene> [<most million Gaussians a scene>]        needs 4 GB of the card; finished scenes are kept

A file: "at" [n] the rows' places, "near" [n, K] the places of their neighbours among "who" (every row that is named), "far" [n, K] the distances, "off" [n, K, 3] the offsets; per rate "dec" [who, 56],
"fea" [who] (the row's path) and "own" [n, 56] in the rows' order. The order of a scene's rows is the decoder's (part after part), at any rate the same: it comes from the positions and a fixed seed.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
out, split, most, n = Path(sys.argv[1]) / sys.argv[2], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
limit = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
K, RATES, D = 32, (0.0004, 0.0016, 0.0001), "cuda"
out.mkdir(parents=True, exist_ok=True)
models = {lam: fb.codec(lam) for lam in RATES}


@torch.no_grad()
def decoded(model, xyz, fea):
    from model.gpcc_utils import sorted_orig_voxels

    parts = []
    for a in range(0, len(xyz), fb.STEP):
        x, f = xyz[a: a + fb.STEP].to(D), fea[a: a + fb.STEP].to(D)
        pos, dec, mask = fr.reconstruct(model, x, f)
        x, f = sorted_orig_voxels(x, f)
        torch.manual_seed(1)
        order = torch.randperm(len(x))
        assert torch.equal(x[order], pos)
        parts.append((pos.cpu(), dec.cpu(), f[order].cpu(), mask.cpu()))
        del x, f, pos, dec, mask, order
    return tuple(torch.cat(v) for v in zip(*parts))


plys = [p for p in sorted(splits()[split], key=scene_id) if p.stat().st_size < limit * 248e6][: most]
print(f"{len(plys)} scenes", flush=True)
for k, ply in enumerate(plys):
    file = out / f"{scene_id(ply)[:12]}.pt"
    if file.exists():
        continue
    t0 = time.time()
    xyz, fea = fb.read_gaussians_cpu(ply)
    t1 = time.time()
    rec, pick = {}, None
    for lam in RATES:
        pos, dec, own, mask = decoded(models[lam], xyz, fea)
        if pick is None:
            pick = torch.from_numpy(np.sort(np.random.default_rng([103, k]).choice(len(pos), min(n, len(pos)), replace=False)))
            far, near = cKDTree(pos.numpy()).query(pos[pick].numpy(), k=K + 1, workers=3)
            self_ = near == pick.numpy()[:, None]
            self_[~self_.any(1), -1] = True                             # (twins at one place: the farthest goes)
            self_ &= np.cumsum(self_, 1) == 1
            near, far = (torch.from_numpy(v[~self_].reshape(len(pick), K)) for v in (near, far))
            who, places = torch.unique(torch.cat([pick, near.flatten()]), return_inverse=True)
            rec |= {"gaussians": len(pos), "at": places[: len(pick)].int(), "near": places[len(pick):].view(-1, K).int(), "far": far.float(), "off": (pos[near] - pos[pick][:, None]).float(), "K": K}
        rec[lam] = {"dec": dec[who].half(), "fea": mask[who], "own": own[pick].half()}
        del pos, dec, own, mask
    torch.save(rec, file.with_suffix(".tmp"))
    file.with_suffix(".tmp").replace(file)
    print(f"{file.name} {len(xyz)}: read {t1 - t0:.1f} s, in all {time.time() - t0:.1f} s, {len(who)} rows, {file.stat().st_size / 1e6:.0f} MB, fea share {[round(rec[lam]['fea'].float().mean().item(), 3) for lam in RATES]}",
          flush=True)
print("done", flush=True)
