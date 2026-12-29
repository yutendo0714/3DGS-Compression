"""How many of the rows that stand in a training view's picture (radii > 0: what a step of the sent layer's solution corrects and draws) hold any of its light, and what a step's drawing costs with the one and with
the other. Exploratory, dev only. e103_lit_rows.py <rate> <dev's scenes, by size> [views]"""
import json, os, sys, time
import torch
from gsclab import fcgs_bridge as fb, fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
fb.fcgs()
lam, model, run = float(sys.argv[1]), None, program("cuda")
model = fb.codec(lam)
dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)


def step(s, rows, view, want):
    shown = s.dec[rows].float().requires_grad_(True), s.geo[rows].clone().requires_grad_(True)
    picture = RS.draw(s.pos[rows], shown[1], view, shown[0]).clamp(0, 1)
    torch.autograd.grad((picture - want).pow(2).mean(), shown)
    return picture.detach()


for k in sys.argv[2].split(","):
    ply = dev[int(k)]
    s, views = RS.Decoded(model, run, 0, *fb.read_gaussians_cpu(ply), 0), RS.spread(RS.training_views(ply), int((sys.argv[3:] or [8])[0]))
    out = []
    for v in views:
        with torch.no_grad():
            want, radii = RS.draw(s.pos, s.own_geo, v, s.own.float(), radii=True)
            want = want.clamp(0, 1)
        seen = (radii > 0).nonzero()[:, 0]
        flat = torch.full((len(seen), 3), 0.5, device="cuda", requires_grad=True)
        light = torch.autograd.grad(RS.draw(s.pos[seen], s.own_geo[seen], v, flat=flat).sum(), flat)[0][:, 0]
        first = torch.full((len(seen), 3), 0.5, device="cuda", requires_grad=True)
        again = torch.autograd.grad(RS.draw(s.pos[seen], s.geo[seen], v, flat=first).sum(), first)[0][:, 0]
        some = {n: seen[(light > at) | (again > at)] for n, at in (("any", 0.0), ("0.01 pixel", 0.01), ("0.1 pixel", 0.1))}
        rec = {"seen": len(seen), **{n: len(r) for n, r in some.items()}}
        base = step(s, seen, v, want)
        rec["picture's change x 1e-9"] = {n: round(1e9 * (step(s, r, v, want) - base).pow(2).mean().item(), 3) for n, r in some.items()}
        rec["decoder's error x 1e-9"] = round(1e9 * (base - want).pow(2).mean().item(), 1)
        took = {n: [] for n in ("seen", "any")}
        for _ in range(4):
            for n, r in (("seen", seen), ("any", some["any"])):
                torch.cuda.synchronize()
                t = time.time()
                step(s, r, v, want)
                torch.cuda.synchronize()
                took[n].append(1e3 * (time.time() - t))
        rec["ms"] = {n: round(sorted(t)[1], 1) for n, t in took.items()}
        out.append(rec)
    mean = lambda f: sum(f(r) for r in out) / len(out)
    print(json.dumps({"scene": scene_id(ply)[:12], "gaussians": len(s.pos), **{n: round(mean(lambda r: r[n])) for n in ("seen", "any", "0.01 pixel", "0.1 pixel")},
                      "picture's change x 1e-9": {n: round(mean(lambda r: r["picture's change x 1e-9"][n]), 3) for n in ("any", "0.01 pixel", "0.1 pixel")}, "decoder's error x 1e-9": round(mean(lambda r: r["decoder's error x 1e-9"]), 1),
                      "ms": {n: round(mean(lambda r: r["ms"][n]), 1) for n in ("seen", "any")}, "peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
    del s
    torch.cuda.empty_cache()
