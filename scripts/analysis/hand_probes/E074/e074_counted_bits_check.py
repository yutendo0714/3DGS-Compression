"""gsclab.fcgs_counted_bits against the counting it replaces in E074's held-out evaluations (modes heldout and heldout_fm), on whole
parts of dev scenes (configs/fcgs/heldout100.json's scenes are not read): the ideal and the coded bits must be equal to the last
bit. Prints both ways' seconds (on the shared card) and peaks.

    <run> e074_counted_bits_check.py <cap GB> <out.json> <arm:lambda:seed[:streams]> [...] [-- <dev scene index> <parts>]

(FM: every stream, or the ones named, as fea+feq. The grids of fea and feq take 2 GB, geo's a sixth of that.)
"""
import json
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_counted_bits as C
from gsclab import fcgs_geo_heldout as H
from gsclab import fcgs_geo_train as G
from gsclab import fcgs_train as T
from gsclab.fcgs_dict import STREAMS, stream_bits
from gsclab.fcgs_entropy import prepare
from gsclab.fcgs_geo import geo_bits
from gsclab.paths import ROOT

args = sys.argv[1:]
where = [int(v) for v in args[args.index("--") + 1:]] if "--" in args else [8, 1]
args = args[: args.index("--")] if "--" in args else args
cap, out, runs = float(args[0]), Path(args[1]), args[2:]
torch.cuda.set_per_process_memory_fraction(cap / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))


def timed(fn, *a):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t = time.time()
    value = fn(*a)
    torch.cuda.synchronize()
    return value, round(time.time() - t, 2), round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)


def folder(arm, lam, seed):
    if arm == "FM":
        return ROOT / f"outputs/E069/lmb{lam}/FM_seed{seed}_80k"
    if lam == "0.0004" and seed == "0" and arm in ("G0", "VM"):                 # phase 1 trained these two
        return ROOT / f"outputs/E074/explore/lmb0.0004/{'G0' if arm == 'G0' else 'G3e'}_seed0"
    return ROOT / f"outputs/E074/phase2/lmb{lam}/{arm}_seed{seed}"


cfg0 = G.load_config(str(ROOT / "configs/fcgs/e074.yaml"), ["v_star=G3e"])
H.register(cfg0)
ply = T.splits()["dev"][where[0]]
t = time.time()
xyz, fea, count = T.parts_of(ply, device="cpu")
print(f"dev scene {T.scene_id(ply)[:10]}: {xyz.shape[0]} Gaussians read in {time.time() - t:.1f} s", flush=True)
result, all_equal = {}, True
for run in runs:
    arm, lam, seed, *only = run.split(":")
    cfg = dict(cfg0, arm=arm, lam=float(lam), seed=int(seed), checkpoint=str(folder(arm, lam, seed) / "checkpoint.pt"))
    if arm == "FM":
        model, extras = T.trained(cfg)
        streams, geometry = tuple(only[0].split("+")) if only else STREAMS, False
    else:
        model, extra = G.trained(cfg)
        streams, extras, geometry = ("geo",), {"geo": extra}, G.arm_spec(cfg)[2]
    for k in range(min(where[1], count)):
        rows = G.part_rows(xyz, k)
        t = time.time()
        g = G.part_geometry(xyz[rows], cfg["threads"]) if geometry else None
        t_g = time.time() - t
        with torch.no_grad():
            p, t_p, m_p = timed(prepare, model, xyz[rows].cuda(), fea[rows].cuda())
            for s in streams:
                new, t_new, m_new = timed(C.stream_bits, model, p, s, extras.get(s), g if s == "geo" else None)
                old, t_old, m_old = (timed(geo_bits, model, p, extras["geo"], g, True) if arm != "FM"
                                     else timed(stream_bits, model, p, s, extras.get(s), True))
                again, t_again, _ = timed(C.stream_bits, model, p, s, extras.get(s), g if s == "geo" else None)
                equal = new == old == again
                all_equal &= equal
                result[f"{run} part {k} {s}"] = {"old": old, "new": new, "equal": equal, "seconds_old": t_old, "seconds_new": [t_new, t_again],
                                                 "peak_gib_old": m_old, "peak_gib_new": m_new}
                print(f"{run} part {k} {s}: equal {equal} (ideal {old['ideal']!r} / {new['ideal']!r}, coded {old['coded']} / {new['coded']}); "
                      f"{t_old} s -> {t_new}, {t_again} s; peak {m_old} -> {m_new} GiB", flush=True)
            print(f"{run} part {k}: prepare {t_p} s, peak {m_p} GiB; geometry {t_g:.1f} s", flush=True)
            del p
            torch.cuda.empty_cache()
    out.write_text(json.dumps(result, indent=1))
print("all equal:", all_equal)
sys.exit(0 if all_equal else 1)
