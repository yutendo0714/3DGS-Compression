"""Which rows make a test view worse than decoded (exploratory, dev only): the scene's own last layer is solved, the test view with the most of the decoder's error left is taken, and the rows whose
corrections raise its error the most (slope x change) are set back to their decoded numbers, more and more of them.

    e103_worst_view.py <checkpoint> <rate> <dev's scene, by size> <kind> <form as in e103_layers.py> [key=value ...]
"""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_layers import errors
from e103_sent import of_kind
from e103_solver import between

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_sent_layer import Layer
from gsclab.fcgs_train import scene_id, splits


def main():
    path, lam, which, kind, form = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
    many, *options = form.split(":")
    o = {"steps": "1200", "lr": "0.002", "own": "0", "test": "12", **dict(x.split("=") for x in [*sys.argv[6:], *options])}
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run = torch.load(path, map_location="cpu", weights_only=False), program("cuda")
    ply = sorted(splits()["dev"], key=lambda p: p.stat().st_size)[which]
    xyz, fea = fb.read_gaussians_cpu(ply)
    everyone, vs = RS.training_views(ply), views_of(ply)
    vs = vs[:: max(1, -(-len(vs) // int(o["test"])))]
    net = of_kind(state, kind)
    s = RS.Decoded(fb.codec(lam), run, state["rates"].index(lam), xyz, fea, net.sets)
    layer = Layer(s, net, int(many))
    views = everyone if not int(o.get("between", 0)) else [v for pair in zip(everyone, [*between(everyone), everyone[-1]]) for v in pair]
    z = layer.solve(views, int(o["steps"]), float(o["lr"]), RS.decoder_error(s, RS.spread(everyone, 8)) + RS.FLOOR, own=float(o["own"]))
    d = layer.corrections(z)
    c, g, dec = s.dec.float() + d[:, :48], s.geo + d[:, 48:], s.dec.float()
    was, now = errors(s, dec, s.geo, vs), errors(s, c, g, vs)
    k = max(range(len(vs)), key=lambda j: now[j] / was[j])
    v = vs[k]
    print(json.dumps({"scene": scene_id(ply)[:12], "left, %": [round(100 * b / a) for a, b in zip(was, now)], "the worst": k, "as decoded": round(was[k], 1), "now": round(now[k], 1),
                      "only the colours corrected": round(errors(s, c, s.geo, [v])[0], 1), "only the geometry": round(errors(s, dec, g, [v])[0], 1)}), flush=True)
    gen = torch.Generator("cuda").manual_seed(0)
    here = RS.light(s.pos, s.geo, v, gen)                                # (what an error of a row's colour counts in this view, and in the training views on average)
    there = sum(RS.light(s.pos, s.geo, u, gen) for u in everyone) / len(everyone)
    eyes = torch.stack([RS.fr.matrices(u, "cuda")[2] for u in everyone])
    eye = RS.fr.matrices(v, "cuda")[2]
    want = RS.draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1).detach()
    now_ = torch.cat([c, g], 1).requires_grad_(True)
    slope = torch.autograd.grad((RS.draw(s.pos, now_[:, 48:], v, now_[:, :48]).clamp(0, 1) - want).pow(2).mean() * 1e6, now_)[0]
    harm = slope * d                                                    # (what the error would gain by going back, to first order)
    order = harm.sum(1).argsort(descending=True)
    for n in (0, 10, 30, 100, 300, 1000, 3000, 10000, 30000):
        back = d.clone()
        back[order[:n]] = 0
        print(json.dumps({"rows set back": n, "error": round(errors(s, dec + back[:, :48], s.geo + back[:, 48:], [v])[0], 1)}), flush=True)
    top = order[:100]
    size = s.geo[:, 1:4].topk(2, 1).values
    names = {"count here": here, "count in the training views": there, "distance from the eye": (s.pos - eye).norm(dim=1), "distance from the nearest training eye": None, "opacity": torch.sigmoid(s.geo[:, 0]),
             "largest scale": size[:, 0].exp(), "second scale": size[:, 1].exp(), "fea path": s.fea.float()}
    q = torch.tensor([0.1, 0.5, 0.9], device="cuda")
    for name, x in names.items():
        a = torch.cdist(s.pos[top], eyes).min(1).values if x is None else x[top]
        b = torch.cdist(s.pos[: 1 << 16], eyes).min(1).values if x is None else x[here > 0]
        print(json.dumps({"what": name, "the hundred most harmful (10, 50, 90 %)": [float(f"{t:.3g}") for t in a.quantile(q).tolist()],
                          "all in the view": [float(f"{t:.3g}") for t in b[torch.randint(len(b), (100000,), device="cuda")].quantile(q).tolist()]}), flush=True)
    part = harm[top].clamp_min(0)
    print(json.dumps({"harm by column": {k: round((part[:, a:b].sum() / part.sum()).item(), 3) for k, (a, b) in {"DC": (0, 3), "degree 1": (3, 12), "degree 2": (12, 27), "degree 3": (27, 48), "opacity": (48, 49),
                                                                                                              "scales": (49, 52), "rotation": (52, 56)}.items()},
                      "views in which they count more than a tenth of here, of the training views (10, 50, 90 %)": [round(t, 3) for t in torch.stack([(RS.light(s.pos, s.geo, u, gen)[top] > 0.1 * here[top]).float()
                                                                                                                                                   for u in RS.spread(everyone, 64)]).mean(0).quantile(q).tolist()]}))
    print(json.dumps({"ten of them": [[int(i), round(float(harm[i].sum()), 2), float(f"{float(here[i]):.3g}"), float(f"{float(there[i]):.3g}"), round(float((s.pos[i] - eye).norm()), 3),
                                       [round(x, 3) for x in size[i].exp().tolist()], round(float(torch.sigmoid(s.geo[i, 0])), 3)] for i in order[:10].tolist()],
                      "columns": "row, harm, count here, count in training views, distance, two scales, opacity"}))


if __name__ == "__main__":
    main()
