"""Rows as e103_rows.py makes them, drawn by what their colours count in the pictures (E103, a look before its note).

What an error of a row's colour counts is the mean over training views of the sum over pixels of w^2 (w: the share that the Gaussian has in the pixel), from a backward pass a view: the slope of a
picture whose pixels have random signs, squared, has this mean. One Gaussian in a hundred holds two thirds of the sum, so rows drawn evenly say little about the pictures. Here half of the draws go by
what a row counts, four tenths by its root, one tenth evenly; "seen" is what the row counts over its chance (the sum of "seen" times a squared error is the scene's, up to a factor).

    e103_rows_seen.py <out folder> <train|dev> <scenes at most> <draws a scene> [<most million Gaussians a scene> [<views a scene> [<first scene>]]]        needs 4 GB of the card
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from gsclab import dl3dv_imgs as di
from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
out, split, most, n = Path(sys.argv[1]) / sys.argv[2], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
limit, many = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0, int(sys.argv[6]) if len(sys.argv) > 6 else 48
first = int(sys.argv[7]) if len(sys.argv) > 7 else 0
K, RATES, D = 32, (0.0004, 0.0016, 0.0001), "cuda"
out.mkdir(parents=True, exist_ok=True)
models = {lam: fb.codec(lam) for lam in RATES}


@torch.no_grad()
def decoded(model, xyz, fea):
    """(positions, decoded, own numbers, the rows of the fea path, the latents of these rows' live channels), in the decoder's order, on the CPU."""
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


def counted(pos, geo, ply, k: int) -> torch.Tensor:
    """[N]: what an error of a row's colour counts, 1 on average."""
    views = fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), "train")
    views = views[:: max(1, len(views) // many)][: many]
    pos, geo = pos.to(D), geo.to(D)
    seen, gen = torch.zeros(len(pos), device=D), torch.Generator(D).manual_seed(k)
    for v in views:
        dc = torch.zeros(len(pos), 48, device=D, requires_grad=True)
        picture = fr.render(pos, geo, v, dc)
        sign = torch.randint(0, 2, picture.shape, generator=gen, device=D).float() * 2 - 1
        seen += torch.autograd.grad((picture * sign).sum(), dc)[0][:, :3].pow(2).mean(1)
    return (seen / seen.mean()).cpu()


plys = [p for p in sorted(splits()[split], key=scene_id) if p.stat().st_size < limit * 248e6][first: first + most]
print(f"{len(plys)} scenes", flush=True)
for k, ply in enumerate(plys, first):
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
            w = counted(pos, own[:, 48:], ply, k).double().numpy()
            t2 = time.time()
            p = 0.5 * w / w.sum() + 0.4 * np.sqrt(w) / np.sqrt(w).sum() + 0.1 / len(w)
            pick, times = np.unique(np.random.default_rng([103, k]).choice(len(w), n, p=p / p.sum()), return_counts=True)
            seen = torch.from_numpy(times * w[pick] / p[pick] / n / len(w)).float()                        # (their sum: the scene's mean of what its rows count, 1)
            pick = torch.from_numpy(pick)
            far, near = cKDTree(pos.numpy()).query(pos[pick].numpy(), k=K + 1, workers=3)
            self_ = near == pick.numpy()[:, None]
            self_[~self_.any(1), -1] = True                             # (twins at one place: the farthest goes)
            self_ &= np.cumsum(self_, 1) == 1
            near, far = (torch.from_numpy(v[~self_].reshape(len(pick), K)) for v in (near, far))
            who, places = torch.unique(torch.cat([pick, near.flatten()]), return_inverse=True)
            rec |= {"gaussians": len(pos), "at": places[: len(pick)].int(), "near": places[len(pick):].view(-1, K).int(), "far": far.float(), "off": (pos[near] - pos[pick][:, None]).float(), "K": K, "seen": seen}
        rec[lam] = {"dec": dec[who].half(), "fea": mask[who], "own": own[pick].half()}
        del pos, dec, own, mask
    torch.save(rec, file.with_suffix(".tmp"))
    file.with_suffix(".tmp").replace(file)
    print(f"{file.name} {len(xyz)}: read {t1 - t0:.1f} s, counted {t2 - t1:.1f} s, in all {time.time() - t0:.1f} s; {len(pick)} rows of {n} draws, {len(who)} with their neighbours, {file.stat().st_size / 1e6:.0f} MB; "
          f"on the fea path, counted: {[round((rec[lam]['fea'][rec['at'].long()].float() * seen).sum().item() / seen.sum().item(), 3) for lam in RATES]}", flush=True)
print("done", flush=True)
