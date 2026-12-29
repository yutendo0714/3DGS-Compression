"""Whole scenes as the decoder has them, for a network that is taught by pictures (e103_fit_pictures.py; E103, a look before its note): positions, decoded and own numbers, the fea path's rows, and
every row's nearest rows (e103_rows_sets.py's sets).

    e103_scenes.py <out folder> <train|dev> <scenes at most> <lambda> <sets: 0 or 012> [<most million Gaussians a scene> [<first scene> [<of every>]]]        needs 3 GB of the card
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from e103_rows_sets import decoded, nearest, sets  # noqa: E402

from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab.fcgs_train import scene_id, splits  # noqa: E402

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
out, split, most, lam, kinds = Path(sys.argv[1]) / sys.argv[2], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
limit, first, every = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0, *(int(sys.argv[i]) if len(sys.argv) > i else v for i, v in ((7, 0), (8, 1)))
out.mkdir(parents=True, exist_ok=True)
model = fb.codec(lam)
plys = [p for p in sorted(splits()[split], key=scene_id) if p.stat().st_size < limit * 248e6][: most]
print(f"{len(plys)} scenes", flush=True)
for k, ply in list(enumerate(plys))[first:: every]:
    file = out / f"{scene_id(ply)[:12]}.pt"
    if file.exists():
        continue
    t0 = time.time()
    xyz, fea = fb.read_gaussians_cpu(ply)
    pos, dec, own, mask = decoded(model, xyz, fea)
    del xyz, fea
    torch.cuda.empty_cache()                                            # (the rest is the processor's: others can use the card)
    t1 = time.time()
    points, rows = pos.numpy(), np.arange(len(pos))
    near = nearest(points, rows, rows)
    if kinds == "012":
        near = sets(points, dec[:, 49:52].max(1).values.numpy() / np.log(2), ~mask.numpy(), rows, near)
    rec = {"ply": str(ply), "lambda": lam, "sets": kinds, "pos": pos, "dec": dec[:, :48].half(), "geo": dec[:, 48:].contiguous().clone(), "fea": mask, "own": own[:, :48].half(),
           "own_geo": own[:, 48:].contiguous().clone(), "near": torch.from_numpy(near[0]).int()}
    torch.save(rec, file.with_suffix(".tmp"))
    file.with_suffix(".tmp").replace(file)
    print(f"{file.name} {len(pos)}: read and decoded {t1 - t0:.1f} s, in all {time.time() - t0:.1f} s, {file.stat().st_size / 1e6:.0f} MB", flush=True)
print("done", flush=True)
