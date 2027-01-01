"""The sent table rounded with its errors led where no picture looks: what rounding a feature's numbers does to a box's rows is made good in the features rounded after it (Optimal Brain Quantization's way,
arXiv 2208.11580; GPTQ, 2210.17323), told by how the pictures tie a box's features to each other. That tie [F, F] a box and path is measured with noise in the place of the pictures' errors, a training view a time:
the slopes' products are then the Gauss-Newton matrix on the mean. Exploratory, dev only.

    e103_shaped.py <checkpoint> <out.json> <a solution's file (e103_paces.py)> ...        AT: the boxes' mean steps; DAMP: shares of the mean diagonal added to it; DEAD: how far the rounding leans to 0;
                                                                                          BY: what the columns' steps go by, <the walk's slopes | noise's>:<power: 0.5 is -1/4, 1 the rule's -1/2>"""
import json, math, os, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from gsclab import fcgs_bridge as fb, fcgs_layer_step, fcgs_restorer as RS, fcgs_sent_layer as SL, table_coder
from gsclab.fcgs_layer_step import slope
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits
from gsclab.fcgs_way_back import Eye


def steps_by_column(square: torch.Tensor, step: float, p: float = 0.5) -> torch.Tensor:
    """[cells, 2, 1, 56]: their mean over the boxes' numbers `step`, finer where the slopes' mean squares [cells, 2, 56] are larger (to the power -p / 2), in quarters of an octave."""
    way = -0.5 * p * square.clamp_min(square.amax() * 1e-12).log2()
    way = (way - way[len(way) > 1:].mean()).clamp(-5, 5) + math.log2(step)
    return ((way * 4).round() / 4).exp2()[:, :, None]


def ties(layer, z: torch.Tensor, views: list, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """[boxes, 2, F, F]: the mean over the views (and the columns) of the slopes' products for noise of +-1 in every number of the picture; [cells, 2, 56]: the slopes' mean squares, column by column."""
    s, d = layer.s, z.device
    gen, d56 = torch.Generator(d).manual_seed(seed), layer.corrections(z)
    out, squares = torch.zeros(layer.many, 2, z.shape[2], z.shape[2], device=d), torch.zeros(len(z), 2, 56, device=d)
    for v in views:
        now = RS.draw(s.pos, s.geo + d56[:, 48:], v, s.dec.float() + d56[:, :48]).clamp(0, 1)
        noise = torch.randint(0, 2, now.shape, generator=gen, device=d).float() * 2 - 1
        g = slope(layer, z, Eye(v, d), now - noise, layer._shown(v)[1], 1.0)[0]
        squares += g.pow(2).sum(2)
        g = g[layer.many > 1:]
        out += g @ g.transpose(2, 3)
    return out / len(views), squares / len(views)


def shaped(w: torch.Tensor, steps: torch.Tensor, tie: torch.Tensor, damp: float, dead: float = 0.0) -> torch.Tensor:
    """Integers for the matrices w [n, F, 56] in the steps [n, 1, 56], feature after feature, the ones that the pictures ask most of first."""
    n, F, _ = w.shape
    size = tie.diagonal(dim1=1, dim2=2)
    order = size.argsort(1, descending=True)
    x = w.gather(1, order[:, :, None].expand_as(w)).clone()
    h = tie.gather(1, order[:, :, None].expand_as(tie)).gather(2, order[:, None].expand_as(tie)).double()
    h.diagonal(dim1=1, dim2=2).add_(damp * size.mean(1, keepdim=True).double().clamp_min(1e-30))
    up = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)), upper=True)
    up = (up / up.diagonal(dim1=1, dim2=2)[:, :, None]).float()                                          # [n, F, F]: row j says what an error at feature j asks of those after it
    q = torch.empty_like(x)
    for j in range(F):
        v = x[:, j] / steps[:, 0]
        q[:, j] = v.sign() * (v.abs() + 0.5 - dead).floor().clamp_min(0)
        left = x[:, j] - q[:, j] * steps[:, 0]
        if j + 1 < F:
            x[:, j + 1:] -= up[:, j, j + 1:, None] * left[:, None]
    return torch.empty_like(q).scatter_(1, order[:, :, None].expand_as(q), q)


def main():
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fcgs_layer_step.AT_ONCE = int(os.environ.get("ROWS_AT_ONCE", fcgs_layer_step.AT_ONCE))
    fb.fcgs()
    state, run, dev = torch.load(sys.argv[1], map_location="cpu", weights_only=False), program("cuda"), {scene_id(p)[:12]: p for p in splits()["dev"]}
    out = Path(sys.argv[2])
    found = json.loads(out.read_text()) if out.exists() else {}
    at, damps, deads = ([float(v) for v in os.environ.get(k, d).split(",")] for k, d in (("AT", "0.02,0.04,0.08"), ("DAMP", "0.01,0.1"), ("DEAD", "0,0.1")))
    for name in sys.argv[3:]:
        saved = torch.load(name, map_location="cpu", weights_only=True)
        sid, lam, ply = saved["scene"], saved["rate"], dev[saved["scene"]]
        model, rate, net = fb.codec(lam), state["rates"].index(lam), of_kind(state, saved["kind"])
        s = RS.Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), net.sets)
        _, (end, _), x, _ = SL.features(s, net, most=30000)
        net.axes[rate] = torch.stack([SL.axes_of(SL.moment(h)) for h in (x[:end], x[end:])])
        del x
        torch.cuda.empty_cache()
        layer, z = SL.Layer(s, net, saved["many"]), saved["z"].cuda()
        s.near = None
        training = RS.training_views(ply)
        vs, near = views_of(ply), RS.spread(training, 24)
        vs = vs[:: max(1, -(-len(vs) // 12))]
        wants = [RS.fine_pictures(s.pos, s.own_geo, some, s.own.float()) for some in (vs, near)]
        plain = [RS.judged(s, {"": lambda: s.dec.float()}, some, want=w)[""] for some, w in zip((vs, near), wants)]

        def of(table: torch.Tensor) -> list:
            def made():
                d = layer.corrections(table)
                return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
            got = [RS.judged(s, {"x": made}, some, want=w)["x"] for some, w in zip((vs, near), wants)]
            return [round(100 * (RS.left(g["errors"], b["errors"]) - 1), 2) for g, b in zip(got, plain)] + [round(got[0]["psnr"] - plain[0]["psnr"], 4)]

        torch.cuda.synchronize()
        t = time.time()
        tie, noise = ties(layer, z, training)
        torch.cuda.synchronize()
        took = time.time() - t
        size = torch.linalg.eigvalsh(tie.double()).flip(-1).clamp_min(0)
        share = size.cumsum(-1) / size.sum(-1, keepdim=True).clamp_min(1e-30)
        print(json.dumps({"solution": Path(name).name, "gaussians": len(s.pos), "not rounded": of(z), "seconds for the ties": round(took, 1),
                          "directions that hold 90 / 99 / 99.9 % (median, fea and feq)": [[int((share[:, p] < v).sum(-1).median()) + 1 for v in (0.9, 0.99, 0.999)] for p in (0, 1)]}), flush=True)
        squares = {"walk": saved["seen"]["by number"].cuda().diagonal(dim1=2, dim2=3), "noise": noise}
        for step, by in ((a, b) for a in at for b in os.environ.get("BY", "walk:0.5").split(",")):
            steps = steps_by_column(squares[by.split(":")[0]], step, float(by.split(":")[1]))
            for form, damp, dead in [("plain", 0, d) for d in deads] + [("shaped", a, d) for a in damps for d in deads]:
                key = f"{Path(name).name} {form} {damp} {dead} {step}" + f" {by}" * (by != "walk:0.5")
                if key in found:
                    continue
                t = time.time()
                if form == "plain":
                    v = z / steps
                    q = v.sign() * (v.abs() + 0.5 - dead).floor().clamp_min(0)
                else:
                    first = (z[:1] / steps[:1]).round() if len(z) > 1 else None                          # (what the scene's own matrix loses goes to the boxes')
                    w = z[1:] + z[:1] - first * steps[:1] if len(z) > 1 else z
                    n, own = len(w), steps[len(z) > 1:]
                    q = shaped(w.reshape(2 * n, *w.shape[2:]), own.reshape(2 * n, 1, 56), tie.reshape(2 * n, *tie.shape[2:]), damp, dead).view_as(w)
                    q = torch.cat([first, q]) if len(z) > 1 else q
                torch.cuda.synchronize()
                took = time.time() - t
                codes = table_coder.write(q.int().cpu().numpy(), SL.GROUP, SL.KIND)
                left, there, psnr = of(q * steps)
                found[key] = {"left": left, "left in training views": there, "psnr": psnr, "kB": round((len(codes) + 40 * len(z)) / 1000, 1)}
                out.write_text(json.dumps(found, indent=1))
                print(json.dumps({"form": form, "damp": damp, "dead": dead, "step": step, "by": by} | found[key] | {"seconds": round(took, 2)}), flush=True)
        del s, layer, z, tie
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
