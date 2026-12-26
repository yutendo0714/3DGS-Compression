"""E092's whole-scene measurement (gsclab.fcgs_combined_train, mode=scenes) twice in one process: as it is, then with a synchronised
clock around its pieces. 2026-12-26, dev's one-part scene 23a1c810 (309,030 Gaussians), nine untrained arms of width 256, eight of them on one
file in four, beside the other jobs: 237 s before the readers were asked by captured graphs (gsclab.fcgs_passes.Answers), 89 s after, the coder's bits
the same to the bit and the ideal ones to 2e-12 (e092_scenes_profile.txt).
Usage: e092_scenes_profile.py <config> <overrides ...> (data.model_path: the folder of the first run; the second's gets _timed)"""
import collections
import sys
import time

import torch

from gsclab import fcgs_coded_sizes as CS
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_lean as lean
from gsclab import fcgs_passes as P
from gsclab import fcgs_scene_errors as SE

argv = sys.argv[1:]
t0 = time.time()
CT.main(argv)
print(f"as it is: {time.time() - t0:.1f} s", flush=True)

spent, calls, stack = collections.Counter(), collections.Counter(), []


def timed(name, fn):
    def call(*a, **k):
        torch.cuda.synchronize()
        start, inner = time.time(), 0.0
        stack.append(0.0)
        try:
            return fn(*a, **k)
        finally:
            torch.cuda.synchronize()
            whole, inside = time.time() - start, stack.pop()
            spent[name] += whole - inside
            calls[name] += 1
            if stack:
                stack[-1] += whole
    return call


for owner, name in ((SE.Stream, "rows"), (SE.Stream, "__init__"), (SE.T, "base_components"), (SE, "features"), (SE, "told"), (SE, "bare_features"), (ET, "rounded"),
                    (P.Answers, "__call__"), (P.Answers, "_show"), (SE, "group_bits"), (SE.BlockFiles, "add"), (SE.BlockFiles, "write"), (CS.Sizes, "flush"), (CS.Sizes, "add"),
                    (SE, "group_intervals"), (lean, "prepared"), (lean, "parked"), (lean, "stream_view"), (SE, "positions"), (SE, "moments"), (SE, "part_sites"), (SE, "cue_makers")):
    label = f"{owner.__name__.split('.')[-1]}.{name}"
    setattr(owner, name, timed(label, getattr(owner, name)))
searched = ET.searched


def waits(*a, **k):
    it = searched(*a, **k)
    while True:
        got = timed("searched (waiting)", lambda: next(it, None))()
        if got is None:
            return
        yield got


ET.searched = waits
argv = [a + "_timed" if a.startswith("data.model_path=") else a for a in argv]
t0 = time.time()
CT.main(argv)
total = time.time() - t0
print(f"with the clock: {total:.1f} s")
for k, v in spent.most_common():
    print(f"{v:8.1f} s {calls[k]:6d} calls  {k}")
print(f"{total - sum(spent.values()):8.1f} s outside")
