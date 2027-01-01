"""Whose ties the rounding of the sent table should go by (gsclab.fcgs_sent_layer.rounded): one matrix [F, F] a box and path stands for all 56 columns, and a few of these (the fea path's DC colours, the opacity)
are asked for far more than the others. As they come, those few decide; evened, each column's slopes are first divided by (their mean square)^(3/8), which is what its step will do to its rounding error; by kind,
the DC colours, the other colours and the geometry have a matrix each. Exploratory, dev only.

    e103_shaped_columns.py <checkpoint> <out.json> <a solution's file (e103_paces.py)> ...        AT: the boxes' mean steps; DAMP: shares of the mean diagonal added to it"""
import json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_layer_step import slope
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits
from gsclab.fcgs_way_back import Eye

KINDS = {"DC": slice(0, 3), "other colours": slice(3, 48), "geometry": slice(48, 56)}


def ties(layer, z, views, first, seed=0):
    """{name: [boxes, 2, F, F]} and the slopes' mean squares [cells, 2, 56], for noise of +-1/2; first [boxes, 2, 56]: a guess of these squares, for the evened ones."""
    s, d = layer.s, z.device
    gen, F = torch.Generator(d).manual_seed(seed), z.shape[2]
    out = {k: torch.zeros(2 * layer.many, F, F, device=d) for k in ("as they come", "evened", *KINDS)}
    squares, even = torch.zeros(len(z), 2, 56, device=d), first.clamp_min(first.amax() * 1e-12).pow(-0.375).view(-1, 1, 56)
    for v in views:
        want, seen = layer._shown(v)
        noise = torch.randint(0, 2, want.shape, generator=gen, device=d).float() - 0.5
        eye = Eye(v, d)
        g = slope(layer, z, eye, want + noise, seen, 1.0)[0] - slope(layer, z, eye, want, seen, 1.0)[0]
        squares += g.pow(2).sum(2)
        g = g[layer.many > 1:].flatten(0, 1)
        for k, m in out.items():
            x = g if k == "as they come" else g * even if k == "evened" else g[:, :, KINDS[k]] * even[:, :, KINDS[k]]
            m.baddbmm_(x, x.transpose(1, 2))
    return {k: m.view(layer.many, 2, F, F) for k, m in out.items()}, squares


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fcgs_layer_step.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", fcgs_layer_step.AT_ONCE))
    fb.fcgs()
    state, run, dev = torch.load(sys.argv[1], map_location="cpu", weights_only=False), program("cuda"), {scene_id(p)[:12]: p for p in splits()["dev"]}
    out = Path(sys.argv[2])
    found = json.loads(out.read_text()) if out.exists() else {}
    at, damps = ([float(v) for v in os.environ.get(k, d).split(",")] for k, d in (("AT", "0.028,0.04"), ("DAMP", "0.03,0.1")))
    for name in sys.argv[3:]:
        saved = torch.load(name, map_location="cpu", weights_only=True)
        lam, ply = saved["rate"], dev[saved["scene"]]
        model, rate, net = fb.codec(lam), state["rates"].index(lam), of_kind(state, saved["kind"])
        s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
        _, (end, _), x, _ = SL.features(s, net, most=30000)
        net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
        del x
        torch.cuda.empty_cache()
        layer, z = SL.Layer(s, net, saved["many"]), saved["z"].cuda()
        s.near = None
        training, vs = RS.training_views(ply), views_of(ply)
        near, vs = RS.spread(training, 24), vs[:: max(1, -(-len(vs) // 12))]
        wants = [RS.fine_pictures(s.pos, s.own_geo, some, s.own.float()) for some in (vs, near)]
        plain = [RS.judged(s, {"": lambda: s.dec.float()}, some, want=w)[""] for some, w in zip((vs, near), wants)]

        def of(table):
            def made():
                d = layer.corrections(table)
                return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
            got = [RS.judged(s, {"x": made}, some, want=w)["x"] for some, w in zip((vs, near), wants)]
            return [round(100 * (RS.left(g["errors"], b["errors"]) - 1), 2) for g, b in zip(got, plain)] + [round(got[0]["psnr"] - plain[0]["psnr"], 4)]

        torch.cuda.synchronize()
        t, first = time.time(), saved["seen"]["by number"].cuda().diagonal(dim1=2, dim2=3)[layer.many > 1:]
        by, asked = ties(layer, z, training, first)
        torch.cuda.synchronize()
        shape = {k: m / m.diagonal(dim1=2, dim2=3).sum(-1)[..., None, None] for k, m in by.items()}
        like = {f"{a} ~ {b}": round(float(((shape[a] * shape[b]).sum((2, 3)) / (shape[a].pow(2).sum((2, 3)) * shape[b].pow(2).sum((2, 3))).sqrt()).mean()), 3) for a, b in (("DC", "other colours"), ("DC", "geometry"), ("other colours", "geometry"), ("as they come", "evened"))}
        print(json.dumps({"solution": Path(name).name, "not rounded": of(z), "seconds for the ties": round(time.time() - t, 1), "likeness of the ties' matrices (cosine)": like}), flush=True)
        for step in at:
            levels = SL.levels_of(asked, step)
            for damp in damps:
                for form in ("as they come", "evened", "by kind"):
                    key = f"{Path(name).name} {form} {damp} {step}"
                    if key in found:
                        continue
                    if form == "by kind":
                        q = torch.zeros_like(z)
                        for k, cols in KINDS.items():
                            q[..., cols] = SL.rounded(z, levels, SL.followers(by[k], damp))[..., cols]
                    else:
                        q = SL.rounded(z, levels, SL.followers(by[form], damp))
                    codes = SL.written(q, levels)
                    left, there, psnr = of(SL.read(codes, z.shape[2]))
                    found[key] = {"left": left, "left in training views": there, "psnr": psnr, "kB": round(len(codes) / 1000, 1)}
                    out.write_text(json.dumps(found, indent=1))
                    print(json.dumps({"form": form, "damp": damp, "step": step} | found[key]), flush=True)
        del s, layer, z, by
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
