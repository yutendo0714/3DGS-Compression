"""Where a step of the sent layer's solution spends the card's time (Layer.solve as the encoder runs it, targets kept): torch.profiler's kernels over some steps of one scene, summed by name. The card may be
shared: other programs' kernels stretch all of them, so read the shares, not the milliseconds. Exploratory, dev only.

    e103_step_profile.py <checkpoint> <kind> <scene, by size> <rate> <rows a box> [steps profiled, default 60]"""
import json, os, sys, time
from collections import defaultdict
from pathlib import Path
import torch
from torch.profiler import ProfilerActivity, profile
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_train import scene_id, splits


def main():
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fcgs_layer_step.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", fcgs_layer_step.AT_ONCE))
    SL.KEPT = int(float(os.environ.get("KEPT_GIB", SL.KEPT / 2 ** 30)) * 2 ** 30)
    fb.fcgs()
    checkpoint, kind, n, lam, a_box = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    many_steps = int(sys.argv[6]) if len(sys.argv) > 6 else 60
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    ply, rate = sorted(splits()["dev"], key=lambda p: p.stat().st_size)[n], state["rates"].index(lam)
    net, views = of_kind(state, kind), RS.training_views(ply)
    s = RS.Decoded(fb.codec(lam), program("cuda"), rate, *fb.read_gaussians_cpu(ply), net.sets)
    base = RS.decoder_error(s, RS.spread(views, 8)) + RS.FLOOR
    _, (end, _), x, _ = SL.features(s, net, most=30000)
    net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
    del x
    layer, s.near = SL.Layer(s, net, SL.many_for(len(s.pos), 1, a_box, 256)), None
    few = RS.spread(views, 12)                                          # (few enough for all their targets to be kept: `steps` below is many rounds of them, as at the end of a solution)
    layer.solve(few, 48, 0.001, base)                                   # (kernels compiled, targets seen)
    torch.cuda.synchronize()
    t = time.time()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        layer.solve(few, many_steps, 0.001, base)
        torch.cuda.synchronize()
    wall, took, calls = time.time() - t, defaultdict(float), defaultdict(int)
    for e in p.events():
        took[e.name[:60]] += (e.device_time if hasattr(e, "device_time") else e.cuda_time) / 1000
        calls[e.name[:60]] += 1
    whole = sum(took.values())
    print(json.dumps({"scene": scene_id(ply)[:12], "gaussians": len(s.pos), "boxes": layer.many, "F": layer.none().shape[2], "steps": many_steps, "wall ms a step": round(1000 * wall / many_steps, 1), "kernels' ms a step": round(whole / many_steps, 1)}))
    for name in sorted(took, key=took.get, reverse=True)[:22]:
        print(f"{100 * took[name] / whole:5.1f} %  {took[name] / many_steps:7.2f} ms a step  {calls[name] / many_steps:6.1f} calls a step  {name}")


if __name__ == "__main__":
    main()
