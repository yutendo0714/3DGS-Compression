"""What a step of the sent layer's solution costs on the card, part by part, in four forms that take turns: with every row that stands in the view's picture or only those that hold any of its light, and with the
products box by box or many blocks at a time (Layer.corrections and Layer.slope of another copy of the module). Exploratory, dev only.
e103_step_parts.py <the other fcgs_sent_layer.py> <checkpoint> <rate> <dev's scenes, by size> <kind> [views] [rounds] [boxes: 0 = by the rule]"""
import importlib.util, json, os, statistics, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_train import scene_id, splits

spec = importlib.util.spec_from_file_location("gsclab.fcgs_sent_layer_other", sys.argv[1])
other = importlib.util.module_from_spec(spec)
spec.loader.exec_module(other)
if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
fb.fcgs()
lam, kind = float(sys.argv[3]), sys.argv[5]
many_views, rounds, many = (int(v) for v in (sys.argv[6:] + [8, 6, 0][len(sys.argv[6:]):]))
state, run, model = torch.load(sys.argv[2], map_location="cpu", weights_only=False), program("cuda"), fb.codec(lam)
rate, dev = state["rates"].index(lam), sorted(splits()["dev"], key=lambda p: p.stat().st_size)


def step(form, layer, z, s, view, want, seen, base, parts=None):
    """As in Layer.solve, without Adam. parts: the seconds of the products, the drawing, its way back and the slopes (each waited for)."""
    def lap(name):
        if parts is not None:
            torch.cuda.synchronize()
            now = time.time()
            parts.setdefault(name, []).append(now - lap.t)
            lap.t = now
    if parts is not None:
        torch.cuda.synchronize()
    lap.t = time.time()
    rows, now = layer.numbers(seen), form.corrections(layer, z, seen)
    lap("corrections")
    shown = s.dec[rows].float().add_(now[:, :48]).requires_grad_(True), s.geo[rows].add_(now[:, 48:]).requires_grad_(True)
    error = (RS.draw(s.pos[rows], shown[1], view, shown[0]).clamp(0, 1) - want).pow(2).mean() / base
    lap("drawing")
    by = torch.cat(torch.autograd.grad(error, shown), 1)
    lap("its way back")
    g = form.slope(layer, by, now, seen)
    lap("slopes")
    return by, g


for k in sys.argv[4].split(","):
    ply = dev[int(k)]
    net, views = of_kind(state, kind), RS.spread(RS.training_views(ply), many_views)
    s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
    base = RS.decoder_error(s, views) + RS.FLOOR
    _, (end, _), x, _ = SL.features(s, net, most=30000)                 # (a network without axes: from some rows of the scene, so that the features need only 8 bits from the start)
    net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
    del x
    torch.cuda.empty_cache()
    layer = other.Layer(s, net, many or SL.many_for(len(s.pos), 1e5))
    s.near = None
    torch.cuda.empty_cache()
    z = torch.randn(layer.none().shape, generator=torch.Generator("cuda").manual_seed(0), device="cuda") * 0.01
    cases, lists = [], []
    for v in views:
        want, seen = layer._shown(v)
        by, g = step(SL.Layer, layer, z, s, v, want, seen, base)
        lit = layer._named(seen[0][by.any(1)])
        by_, g_ = step(other.Layer, layer, z, s, v, want, lit, base)
        lists.append((len(seen[0]), len(lit[0]), float((g_ - g).norm() / g.norm())))
        cases.append((v, want, seen, lit))
    forms = {"as it stands": (SL.Layer, 2), "lit rows": (SL.Layer, 3), "blocks": (other.Layer, 2), "blocks, lit rows": (other.Layer, 3)}
    took, parts = {n: [] for n in forms}, {n: {} for n in forms}
    for r in range(rounds + 1):
        for n, (form, which) in forms.items():
            torch.cuda.synchronize()
            t = time.time()
            for c in cases:
                step(form.Layer if hasattr(form, "Layer") else form, layer, z, s, c[0], c[1], c[which], base)
            torch.cuda.synchronize()
            if r:                                                       # (the first round warms up)
                took[n].append(1e3 * (time.time() - t) / len(cases))
        for n, (form, which) in forms.items():
            for c in cases[: 4 if r else 0]:
                step(form, layer, z, s, c[0], c[1], c[which], base, parts[n])
    print(json.dumps({"scene": scene_id(ply)[:12], "gaussians": len(s.pos), "rate": lam, "boxes": layer.many, "kind": kind, "seen": round(statistics.mean(v[0] for v in lists)), "lit": round(statistics.mean(v[1] for v in lists)),
                      "slopes apart": [round(v[2], 5) for v in lists]}), flush=True)
    for n in forms:
        print(f"  {n:18s} ms a step: median {statistics.median(took[n]):7.1f}, least {min(took[n]):7.1f} | parts (median): " + ", ".join(f"{p} {1e3 * statistics.median(v):.1f}" for p, v in parts[n].items()), flush=True)
    print(json.dumps({"peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
    del s, layer, z, cases, by, by_, g, g_, want, seen, lit
    torch.cuda.empty_cache()
