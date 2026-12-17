"""E086 hand timing (descriptive): where an evaluation's time goes, on the first ROWS rows of dev's first scene
(part_bits with fcgs_bridge.STEP set to ROWS for this process only): E084's mixture only (no posterior), the posterior
without the coder, and with the coder; then a torch.profiler table of the coded run (CPU-GPU syncs and copies).
    python e086_time_probe.py <gpu GB> <rows>"""
import sys
import time

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_memory_train as T
from gsclab import fcgs_posterior as P
from gsclab.fcgs_memory_train import load_config
from gsclab.fcgs_train import parts_of, splits

gb, rows = float(sys.argv[1]), int(sys.argv[2])
torch.cuda.set_per_process_memory_fraction(gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
ROOT = "/workspace/3DGS-Compression"
cfg = load_config(f"{ROOT}/configs/fcgs/e086.yaml",
                  [f"checkpoint={ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0/checkpoint.pt", "seed=0"])
plan = P.plan_of(cfg)
none = {s: None for s in plan}
model, extras, heads = T.trained_heads(cfg)
xyz, fea, _ = parts_of(splits()["dev"][0], device="cpu")
fb.STEP = rows


def run(pl, coded):
    torch.cuda.synchronize()
    t = time.time()
    out = P.part_bits(T, model, extras, heads, xyz, fea, 0, cfg, "timing/0", pl, coded)
    torch.cuda.synchronize()
    return time.time() - t, out


run(none, False)                                   # warm-up
for name, pl, coded in (("M only, ideal", none, False), ("P, ideal", plan, False), ("M only, coded", none, True),
                        ("P, coded", plan, True)):
    dt, out = run(pl, coded)
    print(f"{name}: {dt:.1f} s; peak {out['peak_gib']} GiB", flush=True)
from torch.profiler import ProfilerActivity, profile
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    run(plan, True)
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=25))
