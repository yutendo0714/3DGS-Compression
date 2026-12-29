"""How much a Gaussian's colour counts in the pictures (E103, a look before its note): for the rows of e103_rows.py the mean over training views of sum over pixels of w^2, w being the share that the
Gaussian has in the pixel. A picture's squared error from errors of the colours that have nothing to do with one another is their sum with these weights. From a backward pass a view: the slope of a
picture whose pixels have random signs, squared, has this mean.

    e103_weights.py <rows folder> <out folder> <train|dev> <scenes at most> <rows a scene> [<views a scene>]        needs 3 GB of the card
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from gsclab import dl3dv_imgs as di
from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
rows, out, split, most, n = Path(sys.argv[1]) / sys.argv[3], Path(sys.argv[2]) / sys.argv[3], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
many, D = int(sys.argv[6]) if len(sys.argv) > 6 else 48, "cuda"
out.mkdir(parents=True, exist_ok=True)
fb.fcgs()
from model.gpcc_utils import sorted_orig_voxels  # noqa: E402

plys = [p for p in sorted(splits()[split], key=scene_id) if p.stat().st_size < 248e6][: most]


def ordered(xyz, fea):
    """The scene in the decoder's order, its own numbers."""
    parts = []
    for a in range(0, len(xyz), fb.STEP):
        x, f = sorted_orig_voxels(xyz[a: a + fb.STEP].to(D), fea[a: a + fb.STEP].to(D))
        torch.manual_seed(1)
        order = torch.randperm(len(x))
        parts.append((x[order], f[order]))
    return tuple(torch.cat(v) for v in zip(*parts))


for k, ply in enumerate(plys):
    sid = scene_id(ply)
    file = out / f"{sid[:12]}.pt"
    if file.exists():
        continue
    t0 = time.time()
    pos, fea = ordered(*fb.read_gaussians_cpu(ply))
    views = fr.views(di.scene_dir(ply.parents[3].name, sid), "train")
    views = views[:: max(1, len(views) // many)][: many]
    seen, gen = torch.zeros(len(pos), device=D), torch.Generator(D).manual_seed(k)
    for v in views:
        dc = torch.zeros(len(pos), 48, device=D, requires_grad=True)
        picture = fr.render(pos, fea[:, 48:], v, dc)
        sign = torch.randint(0, 2, picture.shape, generator=gen, device=D).float() * 2 - 1
        seen += torch.autograd.grad((picture * sign).sum(), dc)[0][:, :3].div(0.28209479177387814).pow(2).mean(1) / len(views)
    pick = torch.from_numpy(np.sort(np.random.default_rng([103, k]).choice(len(pos), min(n, len(pos)), replace=False)))
    assert len(torch.load(rows / file.name, map_location="cpu", weights_only=True, mmap=True)["at"]) == len(pick)
    sort = seen.sort(descending=True).values
    share = [round((sort[: int(len(sort) * q)].sum() / sort.sum()).item(), 3) for q in (0.01, 0.1, 0.5)]
    torch.save({"seen": (seen[pick.to(D)] / seen.mean()).cpu(), "views": len(views), "never": (seen == 0).float().mean().item()}, file)
    print(f"{file.name} {len(pos)}: {len(views)} views, {time.time() - t0:.1f} s; the first 1, 10, 50 % of the Gaussians hold {share} of the weight, {100 * (seen == 0).float().mean().item():.1f} % none", flush=True)
print("done", flush=True)
