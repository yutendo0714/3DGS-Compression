"""A step of the sent layer's solution in few kernels (gsclab.fcgs_layer_step) beside the step as it was (corrections, the installed rasteriser there and back, slopes): do the slopes by Z agree, what does each cost,
the two taking turns, and where does the new one's time go (every part waited for). Exploratory, dev only.
e103_fused_step.py <checkpoint> <rate> <dev's scenes, by size> <kind> [views] [rounds]"""
import json, os, statistics, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step as ST, fcgs_restorer as RS, fcgs_sent_layer as SL, fcgs_way_back as WB
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
fb.fcgs()
lam, kind = float(sys.argv[2]), sys.argv[4]
many_views, rounds = (int(v) for v in (sys.argv[5:] + [6, 5][len(sys.argv[5:]):]))
state, run, model = torch.load(sys.argv[1], map_location="cpu", weights_only=False), program("cuda"), fb.codec(lam)
rate, dev = state["rates"].index(lam), sorted(splits()["dev"], key=lambda p: p.stat().st_size)
parts = {}


def timed(name, work):
    def call(*a, **k):
        torch.cuda.synchronize()
        t = time.time()
        out = work(*a, **k)
        torch.cuda.synchronize()
        parts.setdefault(name, []).append(time.time() - t)
        return out
    return call


def old(layer, s, z, view, want, seen, base):
    rows, now = layer.numbers(seen), layer.corrections(z, seen)
    shown = s.dec[rows].float().add_(now[:, :48]).requires_grad_(True), s.geo[rows].add_(now[:, 48:]).requires_grad_(True)
    error = (RS.draw(s.pos[rows], shown[1], view, shown[0]).clamp(0, 1) - want).pow(2).mean() / base
    by = torch.cat(torch.autograd.grad(error, shown), 1)
    return layer.slope(by, now, seen)


for k in sys.argv[3].split(","):
    ply = dev[int(k)]
    net, views = of_kind(state, kind), RS.spread(RS.training_views(ply), many_views)
    s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
    base = RS.decoder_error(s, views) + RS.FLOOR
    _, (end, _), x, _ = SL.features(s, net, most=30000)                 # (a network without axes: from some rows of the scene, so that the features need only 8 bits from the start)
    net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
    del x
    torch.cuda.empty_cache()
    layer = SL.Layer(s, net, SL.many_for(len(s.pos), 1e5))
    s.near = None
    z = torch.randn(layer.none().shape, generator=torch.Generator("cuda").manual_seed(0), device="cuda") * 0.01
    cases, told = [], []
    for v in views:
        eye, (want, seen) = WB.Eye(v), layer._shown(v)
        a = old(layer, s, z, v, want, seen, base)
        b, lit, crowded = ST.slope(layer, z, eye, want, seen, 2 / (want.numel() * base))
        fewer = layer._named(seen[0][lit])
        c = ST.slope(layer, z, eye, want, fewer, 2 / (want.numel() * base))[0]
        told.append((len(seen[0]), len(fewer[0]), eye.room, float((b - a).norm() / a.norm()), float((c - a).norm() / a.norm()), bool(crowded)))
        cases.append((v, eye, want, seen, fewer))
    print(json.dumps({"scene": scene_id(ply)[:12], "gaussians": len(s.pos), "rate": lam, "boxes": layer.many, "kind": kind, "seen": round(statistics.mean(t[0] for t in told)),
                      "lit": round(statistics.mean(t[1] for t in told)), "lists": round(statistics.mean((t[2] - 4096) / 1.5 for t in told)), "slopes apart": [round(t[3], 5) for t in told],
                      "with the lit rows alone": [round(t[4], 5) for t in told], "crowded": any(t[5] for t in told)}), flush=True)
    forms = {"as it was": lambda c: old(layer, s, z, c[0], c[2], c[3], base), "few kernels": lambda c: ST.slope(layer, z, c[1], c[2], c[3], 2 / (c[2].numel() * base)),
             "few kernels, lit rows": lambda c: ST.slope(layer, z, c[1], c[2], c[4], 2 / (c[2].numel() * base))}
    took = {n: [] for n in forms}
    for r in range(rounds + 1):
        for n, step in forms.items():
            torch.cuda.synchronize()
            t = time.time()
            for c in cases:
                step(c)
            torch.cuda.synchronize()
            if r:                                                       # (the first round warms up)
                took[n].append(1e3 * (time.time() - t) / len(cases))
    print("  ms a step, median (least): " + ", ".join(f"{n} {statistics.median(v):.1f} ({min(v):.1f})" for n, v in took.items()), flush=True)
    kept = ST.kernel, WB.kernel, torch.bmm, ST.by_tiles
    parts.clear()
    ST.kernel, WB.kernel = (lambda name, *a, f=f, **k: timed(name, f(name, *a, **k)) for f in kept[:2])
    torch.bmm, ST.by_tiles = timed("products", kept[2]), timed("lists and tiles_of", kept[3])
    whole = timed("whole", forms["few kernels, lit rows"])
    for r in range(3):
        for c in cases:
            whole(c)
    ST.kernel, WB.kernel, torch.bmm, ST.by_tiles = kept
    steps = 3 * len(cases)
    print("  its parts, ms a step (each waited for): " + ", ".join(f"{n} {1e3 * sum(v) / steps:.1f}" for n, v in parts.items()) + f"; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    del s, layer, z, cases, a, b, c, want, seen, fewer, lit, forms, whole
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
