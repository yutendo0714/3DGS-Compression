"""The scene's own last layer in the module's form with boxes, a second voice and 8-bit features (exploratory, dev only): gsclab.fcgs_sent_layer's solution on renderings of the uncompressed scene, rounded and
written by gsclab.table_coder, read back, and the pictures with it. Real bytes, the real module.

    e103_layers.py <checkpoint> <rates> <dev's scenes, by size, or a name's beginning> <kinds> <forms> [key=value ...]        steps=1200 lr=0.002 views=0 (0: all training views) own=1 at=0.01 test=12 fraction=

kinds: as in e103_sent.py (near, own, dict of the checkpoint; none, means; near+means: a network's last layer that reads the plain numbers, too).
forms: how many boxes, with options of the solution behind a colon each: 4:own=3:steps=2400:views=96; between=1: a camera halfway between every two training views that stand next to each other, too; way=1: every step
a camera of its own, at a drawn place between two neighbours (gsclab.fcgs_sent_layer.along_the_way).
worth=4: the solution pays for its bytes; the decoder's whole error is worth so many bytes a Gaussian (0.32 % of a file for a hundredth of it: about 3.3 at 16e-4, 6.6 at 4e-4, 4.3 at 1e-4).
at: the integers' steps; 0.01x2: the boxes' own matrices twice as coarse (each acts on a part of the rows alone); 0.01x2d0.15: what lies less than so much of a step beyond the middle goes to the smaller one.

Prints per scene, rate, kind and form the pictures' error (% of the decoder's own gone) over the test views, over cameras halfway between training views (the encoder can look at those: does it see there
what the test will show?) and over some of the training views; PSNR's gain on the photographs; the bytes; every test view by itself. "middle view": the same share as "error", but
the geometric mean over the test views (one view cannot carry it away). "apart" (x 1e6, means over the test views): the uncompressed pictures' squared error against the photographs; the decoded ones' against the
uncompressed ones, and what stands between the two sums in the decoded ones' error against the photographs (twice the product of the two differences); the same two numbers with the corrections.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_sent import of_kind
from e103_solver import between

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_sent_layer import Layer, along_the_way, read, written
from gsclab.fcgs_train import scene_id, splits


@torch.no_grad()
def errors(s, colours, geo, views) -> list:
    """Every view's squared error against the uncompressed scene (x 1e6)."""
    return [1e6 * (RS.draw(s.pos, geo, v, colours).clamp(0, 1) - RS.draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1)).pow(2).mean().item() for v in views]


@torch.no_grad()
def photographed(s, colours, geo, views, photographs) -> torch.Tensor:
    """[views, 3] (x 1e6): the squared error of the uncompressed scene's pictures against the photographs, of these pictures against the uncompressed scene's, and against the photographs."""
    out = []
    for v, p in zip(views, photographs):
        own, now, p = RS.draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1), RS.draw(s.pos, geo, v, colours).clamp(0, 1), p.cuda()
        out.append(torch.stack([(own - p).pow(2).mean(), (now - own).pow(2).mean(), (now - p).pow(2).mean()]))
    return 1e6 * torch.stack(out).double().cpu()


def main():
    path, rates, which, kinds, forms = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], sys.argv[3].split(","), sys.argv[4].split(","), sys.argv[5].split(",")
    w = {"steps": "1200", "lr": "0.002", "views": "0", "own": "1", "at": "0.01", "test": "12", **dict(x.split("=") for x in sys.argv[6:])}
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run = torch.load(path, map_location="cpu", weights_only=False), program("cuda")
    dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    plys = [dev[int(v)] if v.isdigit() and int(v) < len(dev) else next(p for p in dev if scene_id(p).startswith(v)) for v in which]
    for ply in plys:
        xyz, fea = fb.read_gaussians_cpu(ply)
        everyone, vs = RS.training_views(ply), views_of(ply)
        vs, middle = vs[:: max(1, -(-len(vs) // int(w["test"])))], RS.spread(between(everyone), 12)
        photographs = [fr.image(v, "cpu") for v in vs]
        for lam in rates:
            model, rate = fb.codec(lam), state["rates"].index(lam)
            for kind in kinds:
                torch.cuda.empty_cache()
                net = of_kind(state, kind)
                s = RS.Decoded(model, run, rate, xyz, fea, net.sets)
                was, base = errors(s, s.dec.float(), s.geo, middle), RS.decoder_error(s, RS.spread(everyone, 8)) + RS.FLOOR
                plain, flat = RS.judged(s, {"": lambda: s.dec.float()}, vs)[""], photographed(s, s.dec.float(), s.geo, vs, photographs)
                print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "kind": kind, "gaussians": len(xyz), "psnr": round(plain["psnr"], 3), "training views": len(everyone)}), flush=True)
                for form in forms:
                    many, *options = form.split(":")
                    o = {**w, **dict(x.split("=") for x in options)}
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
                    views = RS.spread(everyone, int(o["views"])) if int(o["views"]) else everyone
                    looked = RS.spread(views, 12)
                    if int(o.get("between", 0)):
                        views = [v for pair in zip(everyone, [*between(everyone), everyone[-1]]) for v in pair]
                    if int(o.get("way", 0)):
                        views = along_the_way(everyone, int(o["steps"]))
                    t0, layer = time.time(), Layer(s, net, int(many))
                    z = layer.solve(views, int(o["steps"]), float(o["lr"]), base, own=float(o["own"]), **({"price": 1 / (float(o["worth"]) * len(xyz))} if "worth" in o else {}))
                    torch.cuda.synchronize()
                    took = round(time.time() - t0, 1)
                    for at in w["at"].split(","):
                        at_, _, dead = at.partition("d")
                        step, coarser = (*(float(v) for v in at_.split("x")), 1.0)[:2]
                        by = torch.full((len(z), 1, 1, 1), coarser, device=z.device)
                        by[0] = 1
                        q = z / by
                        if dead:
                            q = q.sign() * (q.abs() - float(dead) * step).clamp_min(0)
                        codes = written(q, step) if step else b""
                        back = read(codes, z.shape[2]) * by if step else z

                        def made():
                            d = layer.corrections(back)
                            return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
                        got = RS.judged(s, {"x": made}, vs)["x"]
                        c, g = made()
                        here, by_view = errors(s, c, g, middle), [round(100 * b / a) for a, b in zip(errors(s, s.dec.float(), s.geo, vs), errors(s, c, g, vs))]
                        first = round(100 * (sum(errors(s, c, g, looked)) / sum(errors(s, s.dec.float(), s.geo, looked)) - 1), 2)
                        now = photographed(s, c, g, vs, photographs)
                        apart = {"uncompressed": flat[:, 0].mean(), "decoded": flat[:, 1].mean(), "with it": (flat[:, 2] - flat[:, 0] - flat[:, 1]).mean(), "corrected": now[:, 1].mean(),
                                 "with this": (now[:, 2] - now[:, 0] - now[:, 1]).mean()}
                        del c, g
                        print(json.dumps({"form": form, "step": at, "error": round(100 * (got["error"] / plain["error"] - 1), 2), "psnr": round(got["psnr"] - plain["psnr"], 4), "kB": round(len(codes) / 1000, 1),
                                          "between": round(100 * (sum(here) / sum(was) - 1), 2), "trained": first, "by view": by_view,
                                          "middle view": round(100 * math.exp(sum(math.log(max(v, 1) / 100) for v in by_view) / len(by_view)) - 100, 2),
                                          "dB by view": [round(100 * float(v)) for v in 10 * torch.log10(flat[:, 2] / now[:, 2])], "apart": {k: round(float(v), 1) for k, v in apart.items()}, "seconds": took, "peak": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}),
                              flush=True)
                    del layer, z, back
                del s, net


if __name__ == "__main__":
    main()
