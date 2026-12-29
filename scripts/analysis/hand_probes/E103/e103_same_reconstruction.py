"""gsclab.fcgs_render.reconstruct decodes FCGS's colour path chunk by chunk since 2026-12-29 (the latent of a whole part took 1 GB): the same numbers to the bit as before, on dev's scenes?

    e103_same_reconstruction.py <the module before> <rates> <dev's scenes, by size>
"""
import importlib.util
import os
import sys

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as new
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
fb.fcgs()
spec = importlib.util.spec_from_file_location("gsclab.fcgs_render_before", sys.argv[1])
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)
for lam in (float(v) for v in sys.argv[2].split(",")):
    model = fb.codec(lam)
    for ply in (sorted(splits()["dev"], key=lambda p: p.stat().st_size)[int(k)] for k in sys.argv[3].split(",")):
        xyz, fea = (v[: fb.STEP].cuda() for v in fb.read_gaussians_cpu(ply))
        rec = {}
        for name, module in (("before", old), ("now", new)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            rec[name] = [v.cpu() for v in module.reconstruct(model, xyz, fea)], torch.cuda.max_memory_allocated() / 2 ** 30
        same = [torch.equal(a, b) for a, b in zip(rec["before"][0], rec["now"][0])]
        print(f"lambda {lam}, {scene_id(ply)[:12]}, {len(xyz)} rows, {int(rec['now'][0][2].sum())} of the fea path: the same {same}, peak {rec['before'][1]:.2f} -> {rec['now'][1]:.2f} GiB", flush=True)
        assert all(same)
print("done", flush=True)
