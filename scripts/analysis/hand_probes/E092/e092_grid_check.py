"""The grids of gsclab.fcgs_lean.LeanGrids against those of fcgs_entropy.Grids, which FCGS's own code makes: the same to the bit, and what each
needs of the card on the way. The first part of a dev scene, every stream, every stage that reads grids.

Usage (PYTHONPATH src): python e092_grid_check.py cap_gb [scene]"""
import sys
import time

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_lean as lean
from gsclab.fcgs_entropy import Grids
from gsclab.fcgs_error_memory import STREAMS
from gsclab.fcgs_train import parts_of, scene_id, splits

torch.cuda.set_per_process_memory_fraction(float(sys.argv[1]) / 23.99)
want = sys.argv[2] if len(sys.argv) > 2 else "23a1c810"
ply = next(p for p in splits()["dev"] if scene_id(p).startswith(want))
model = CT.frozen("R", 0, {"reach": {"bank": True, "grow": 0.125, "real": True}})[0]
xyz, fea, _ = parts_of(ply, device="cpu")
with torch.no_grad():
    whole = lean.parked(lean.prepared(model, xyz[: fb.STEP], fea[: fb.STEP]))
    unequal = 0
    for s in STREAMS:
        p = lean.stream_view(whole, s)
        for g in (1, 2, 3):
            got = []
            for kind in (Grids, lean.LeanGrids):
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                grids, t0 = kind(model, p, s), time.time()
                made = grids.build(g)
                torch.cuda.synchronize()
                got.append(([t.cpu() for t in made], (torch.cuda.max_memory_allocated() - before) / 2 ** 20, time.time() - t0))
                del grids, made
            (a, high, slow), (b, low, quick) = got
            same = [torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(a, b)]
            unequal += 4 - sum(same)
            print(f"{s} stage {g}: grids {[tuple(t.shape) for t in a]} equal {same}; most of the card {high:.0f} -> {low:.0f} MiB, {slow:.2f} -> {quick:.2f} s", flush=True)
print("unequal grids:", unequal, "peak", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GiB")
raise SystemExit(bool(unequal))
