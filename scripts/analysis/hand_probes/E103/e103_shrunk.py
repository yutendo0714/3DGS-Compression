"""The sent table without what no picture asks for: a box's numbers wander as far along the directions that the pictures do not see as along the others, and every one of them is paid for. Before the rounding
(gsclab.fcgs_sent_layer.rounded) the box's matrix x, in steps, is taken to the x' that makes (x' - x)' H (x' - x) + r h |x'|^2 least: H the pictures' ties between its features, h their mean size. Exploratory, dev only.

    e103_shrunk.py <checkpoint> <out.json> <a solution's file (e103_paces.py)>        AT: the boxes' mean steps; R: the shares r"""
import json, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from e103_shaped import ties
from gsclab import fcgs_bridge as fb, fcgs_layer_step, fcgs_restorer as RS, fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

A_GAUSSIAN = {0.0001: 13.5, 0.0004: 10.8, 0.0016: 8.5}


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fcgs_layer_step.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", fcgs_layer_step.AT_ONCE))
    fb.fcgs()
    state, run, dev = torch.load(sys.argv[1], map_location="cpu", weights_only=False), program("cuda"), {scene_id(p)[:12]: p for p in splits()["dev"]}
    out, name = Path(sys.argv[2]), sys.argv[3]
    found = json.loads(out.read_text()) if out.exists() else {}
    at, shares = ([float(v) for v in os.environ.get(k, d).split(",")] for k, d in (("AT", "0.028,0.04,0.056"), ("R", "0,0.003,0.01,0.03,0.1,0.3")))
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
    size = len(s.pos) * A_GAUSSIAN[lam]

    def of(table):
        def made():
            d = layer.corrections(table)
            return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
        got = [RS.judged(s, {"x": made}, some, want=w)["x"] for some, w in zip((vs, near), wants)]
        return [RS.left(g["errors"], b["errors"]) for g, b in zip(got, plain)] + [round(got[0]["psnr"] - plain[0]["psnr"], 4)]

    tie, asked = ties(layer, z, training)
    led = SL.followers(tie)
    h = (tie / tie.diagonal(dim1=2, dim2=3).mean(-1)[..., None, None]).double()
    eye = torch.eye(z.shape[2], device=z.device, dtype=torch.double)
    print(json.dumps({"solution": Path(name).name, "not rounded": [round(100 * (v - 1), 2) for v in of(z)[:2]]}), flush=True)
    for step in at:
        levels = SL.levels_of(asked, step)
        steps = SL.steps_at(levels)
        for r in shares:
            key = f"{Path(name).name} {step} {r}"
            if key in found:
                continue
            first = (z[:1] / steps[:1]).round() * steps[:1]
            own = z[1:] + z[:1] - first                                                                      # (what a box adds to the scene's own matrix as this comes back)
            if r:
                keep = torch.stack([torch.stack([torch.linalg.solve(m + r * eye, m).float() for m in b]) for b in h])
                own = keep @ own
            torch.cuda.synchronize()
            t = time.time()
            q = SL.rounded(torch.cat([first, own]), levels, led)
            assert torch.equal(q[:1] * steps[:1], first)
            codes = SL.written(q, levels)
            took = time.time() - t
            whole, left, there, psnr = of(torch.cat([first, own]))[0], *of(SL.read(codes, z.shape[2]))
            found[key] = {"left": round(100 * (left - 1), 2), "left in training views": round(100 * (there - 1), 2), "psnr": psnr, "kB": round(len(codes) / 1000, 1), "not rounded": round(100 * (whole - 1), 2),
                          "together": round(100 * ((1 + len(codes) / size) * left ** SL.POWER - 1), 2)}
            out.write_text(json.dumps(found, indent=1))
            print(json.dumps({"step": step, "r": r} | found[key] | {"seconds": round(took, 1)}), flush=True)


if __name__ == "__main__":
    main()
