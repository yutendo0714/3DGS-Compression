"""Seconds a step and the peak of memory of E092's training passes (gsclab.fcgs_passes, as captured graphs) by the rows of a batch and of a
pass. One batch of real rows, over and over; the cues of the positions are made up where the files have none (the time does not depend on them).
The files' reading, the optimiser and the training's log are not in it.
    e092_pass_speed.py <cap GB> <folder of training row files> <out.json> <arms, comma separated> <batch:pass,...> [timed steps]"""
import gc
import json
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_memory_train as T
from gsclab.fcgs_error_memory import STREAMS
from gsclab.fcgs_passes import Passes

cap, folder, out, arms, ways = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4].split(","), sys.argv[5].split(",")
timed = int(sys.argv[6]) if len(sys.argv) > 6 else 10
torch.cuda.set_per_process_memory_fraction(cap / 24)
cfg = T.load_config("configs/fcgs/e092.yaml", [])
files = sorted(folder.glob("*.pt"))[:4]
parts = [torch.load(f, weights_only=True, map_location="cpu", mmap=True) for f in files]
found = []


def batch(rows: int) -> dict:
    g, of = torch.Generator().manual_seed(0), {}
    for s in STREAMS:
        picks = [torch.randint(p[s]["x"].shape[0], (rows // len(parts),), generator=g).sort().values for p in parts]
        of[s] = {k: torch.cat([p[s]["f"][k][i] for p, i in zip(parts, picks)]) for k in parts[0][s]["f"]}
        of[s]["x"] = torch.cat([p[s]["x"][i] for p, i in zip(parts, picks)])
        if "lay" not in of[s]:
            of[s]["lay"], of[s]["apart"] = torch.randn(rows, 24, generator=g).half(), torch.rand(rows, 64, 10, generator=g).half()
    return T.pinned(of)


for way in ways:
    rows, part = (int(v) for v in way.split(":"))
    torch.manual_seed(0)
    readers = CT.readers_of(arms, cfg["memory"], 0, cfg)
    for per in readers.values():
        for r in per.values():
            r.to("cuda")
    given = batch(rows)
    torch.cuda.reset_peak_memory_stats()
    try:
        t0 = time.time()
        passes = Passes(readers, rows, part, float(cfg["clip"]), "cuda", True)
        passes(given)
        torch.cuda.synchronize()
        t1 = time.time()
        for _ in range(timed):
            passes(given)
        torch.cuda.synchronize()
        rec = {"batch": rows, "pass": part, "arms": arms, "s_per_step": round((time.time() - t1) / timed, 4), "capture_s": round(t1 - t0, 1),
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), "held_gib": round(torch.cuda.memory_reserved() / 2 ** 30, 3)}
    except torch.OutOfMemoryError as e:
        rec = {"batch": rows, "pass": part, "arms": arms, "out_of_memory": str(e)[:80]}
    found.append(rec)
    print(json.dumps(rec), flush=True)
    passes = readers = None
    gc.collect()
    torch.cuda.empty_cache()
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(found, indent=1))
