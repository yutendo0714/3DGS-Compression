"""A checkpoint of the restorer from before it corrected the geometry (its form until 2026-12-29 07:30), brought into the form after it: the size of what the rounding takes of the geometry's numbers is measured on
the training scenes that the units were measured on, and the geometry's own layer begins at 0 (so the network corrects the colours as before and the geometry not at all). The axes for the sent layer are
measured on the same scenes (gsclab.fcgs_restorer.measured_axes), also for what reads the decoded numbers alone (`none`, `means`).

    e103_shape_units.py <units file to write> <old units file> <old checkpoint> <new checkpoint> [<old> <new> ...]
"""
import os
import sys
import time
from pathlib import Path

import torch

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_train import splits

if __name__ == "__main__":
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    new, old, pairs = Path(sys.argv[1]), torch.load(sys.argv[2], map_location="cpu", weights_only=True), list(zip(sys.argv[3::2], sys.argv[4::2]))
    models, run, plys = [fb.codec(lam) for lam in old["rates"]], program("cuda"), RS.smaller(splits()["train"], 0.75)[:32]
    if not new.exists():
        got = RS.measured_units(models, run, plys)
        print("the colours' units again, against the old ones (largest relative difference):", {k: round(float(((got[k] - old[k]).abs() / old[k].abs().clamp_min(1e-6)).max()), 5) for k in ("mean", "std", "error", "step")})
        torch.save({**old, "shape": got["shape"]}, new)
    units = torch.load(new, map_location="cpu", weights_only=True)
    for r, lam in enumerate(units["rates"]):
        for p, path in enumerate(("fea", "feq")):
            print(lam, path, "opacity, log scales, rotation:", [round(float(v), 4) for v in units["shape"][r, p]], flush=True)
    for a, b in pairs:
        state = torch.load(a, map_location="cpu", weights_only=False)
        for kind, net in state["nets"].items():
            w = net["last.4.weight"].shape[1]
            state["nets"][kind] = {**net, "shape": units["shape"].clone(), "form.weight": torch.zeros(16, w), "form.bias": torch.zeros(16), "axes": torch.zeros(len(units["rates"]), 2, w + 1, w + 1)}
        nets, t0 = {k: RS.made(state, k) for k in (*state["nets"], *RS.UNTAUGHT)}, time.time()
        assert not any(net.form.weight.any() for net in nets.values())
        RS.measured_axes(nets, models, run, plys)
        for kind in state["nets"]:
            state["nets"][kind]["axes"] = nets[kind].axes.cpu()
        torch.save({**state, "axes": {k: nets[k].axes.cpu() for k in RS.UNTAUGHT}}, b)
        print(a, "->", b, list(state["nets"]), f"axes measured on {len(plys)} scenes in {time.time() - t0:.0f} s", flush=True)
