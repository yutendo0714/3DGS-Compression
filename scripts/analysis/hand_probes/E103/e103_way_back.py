"""A picture's slopes by the own kernels (gsclab.fcgs_way_back) beside the installed rasteriser and autograd: do they agree, and what does each cost, the two taking turns. Exploratory, dev only.
e103_way_back.py <rate> <dev's scenes, by size> [views] [rounds] [made-up scene's rows: then no scene is read]"""
import json, math, os, statistics, sys, time
from pathlib import Path
import torch
from gsclab import fcgs_bridge as fb, fcgs_render as fr, fcgs_restorer as RS, fcgs_way_back as WB
from gsclab.fcgs_train import scene_id, splits

if os.environ.get("GSCLAB_GPU_FRACTION"):
    torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
lam = float(sys.argv[1])
many_views, rounds, made_up = (int(v) for v in (sys.argv[3:] + [6, 6, 0][len(sys.argv[3:]):]))
PARTS = {"colours": slice(0, 48), "opacity": slice(48, 49), "sizes": slice(49, 52), "orientation": slice(52, 56)}


def scenes():
    if made_up:
        gen = torch.Generator("cuda").manual_seed(0)
        n = made_up
        pos = torch.rand(n, 3, generator=gen, device="cuda") * 2 - 1
        geo = torch.cat([torch.randn(n, 1, generator=gen, device="cuda") * 2, torch.randn(n, 3, generator=gen, device="cuda") * 1.2 - 4.5, torch.randn(n, 4, generator=gen, device="cuda")], 1)
        colours = torch.randn(n, 48, generator=gen, device="cuda") * 0.3
        import numpy as np
        views = [fr.View(f"v{k}", None, np.eye(3), np.array([0.1 * k, 0.05 * k, 2.0 + 0.5 * k]), 1.0, 0.62, 955, 540) for k in range(many_views)]
        yield "made up", pos, geo, colours, pos, geo + torch.randn(n, 8, generator=gen, device="cuda") * 0.05, colours + torch.randn(n, 48, generator=gen, device="cuda") * 0.02, views
        return
    fb.fcgs()
    model, dev = fb.codec(lam), sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    for k in sys.argv[2].split(","):
        xyz, fea = fb.read_gaussians_cpu(dev[int(k)])
        pos, dec = [], []
        for a in range(0, len(xyz), fb.STEP):
            p, d, _ = fr.reconstruct(model, xyz[a: a + fb.STEP].cuda(), fea[a: a + fb.STEP].cuda())
            pos.append(p), dec.append(d)
        pos, dec, own = torch.cat(pos), torch.cat(dec), fea.cuda()      # (the decoded rows stand in another order)
        yield scene_id(dev[int(k)])[:12], pos, dec[:, 48:].float(), dec[:, :48].float(), xyz.cuda().float(), own[:, 48:].float(), own[:, :48].float(), RS.spread(RS.training_views(dev[int(k)]), many_views)


def installed(pos, geo, colours, view, want):
    g, c = geo.clone().requires_grad_(True), colours.clone().requires_grad_(True)
    picture = RS.draw(pos, g, view, c)
    error = (picture.clamp(0, 1) - want).pow(2).mean()
    return picture.detach(), error, (c, g)


for name, pos, geo, colours, true_pos, true_geo, true_colours, views in scenes():
    cases, took = [], {"installed, there": [], "installed, back": [], "own, both": []}
    for v in views:
        want, rows = RS.draw(true_pos, true_geo, v, true_colours), (RS.draw(pos, geo, v, colours, radii=True)[1] > 0).nonzero()[:, 0]
        cases.append((v, WB.Eye(v), want.clamp(0, 1), pos[rows], geo[rows], colours[rows]))
    for v, eye, want, p, g, c in cases:
        a, error, shown = installed(p, g, c, v, want)
        by = torch.cat(torch.autograd.grad(error, shown), 1)
        mine, light, b, crowded = WB.way(eye, p, g, c, want, 2 / want.numel(), shown=True)
        size = [round(float((mine[:, s] - by[:, s]).norm() / by[:, s].norm()), 7) for s in PARTS.values()]
        far = (mine - by).norm(dim=1) / (by.norm(dim=1) + 1e-6 * by.norm(dim=1).max())
        print(json.dumps({"scene": name, "view": v.name[:12], "rows": len(p), "list": round((eye.room - 4096) / 1.5), "crowded": bool(crowded), "picture off by": float((a - b).abs().max()),
                          "pixels off by more than 1e-4": int(((a - b).abs() > 1e-4).any(0).sum()), **dict(zip((f"{k} apart" for k in PARTS), size)), "rows apart by more than 1 %": int((far > 0.01).sum()),
                          "lit": int((light > 0).sum()), "with a slope": int(by.any(1).sum()), "light a pixel": round(float(light.sum()) / (v.width * v.height), 4)}), flush=True)
    for r in range(rounds + 1):
        for v, eye, want, p, g, c in cases:
            torch.cuda.synchronize()
            t = time.time()
            _, error, shown = installed(p, g, c, v, want)
            torch.cuda.synchronize()
            u = time.time()
            by = torch.cat(torch.autograd.grad(error, shown), 1)
            torch.cuda.synchronize()
            w = time.time()
            out = WB.way(eye, p, g, c, want, 2 / want.numel())
            torch.cuda.synchronize()
            if r:                                                       # (the first round warms up)
                for k, ms in zip(took, (u - t, w - u, time.time() - w)):
                    took[k].append(1e3 * ms)
    print(f"  {name}: ms a picture, median (least): " + ", ".join(f"{k} {statistics.median(v):.1f} ({min(v):.1f})" for k, v in took.items()) + f"; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    del cases, pos, geo, colours, true_pos, true_geo, true_colours, want, p, g, c, a, b, error, shown, by, mine, light, out
    torch.cuda.empty_cache()
