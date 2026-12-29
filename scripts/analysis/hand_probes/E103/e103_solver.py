"""Fewer bytes for the same pictures from the scene's own last layer (exploratory, dev only). Two things that waste them: Adam moves a number that hardly touches the pictures as far as one that rules them;
and one step for all integers is too fine for the first kind and too coarse for the second.

    e103_solver.py <checkpoint> <rate> <dev's scenes, by size> <kind> <ways> [key=value ...]          steps=600 lr=0.002 views=96 at=0.005,0.01,0.02 test=12

ways, a comma between them, each a grouping of e103_groups.py with options behind colons: eps=0.3 (Adam's divisor is never under so much of its root mean square over all numbers); scale=this: Z's units by
what a change of each number does to the pictures (measured on this scene here; an experiment would take them from training scenes: scale=<another scene's name>); rate=26: the solution pays for its bytes, so many kB for a
hundredth of the decoder's error (0.32 % of the scene's file at 16e-4): log2(1 + (z / 0.01)^2) bits a number; views=0 (all training views), steps=1200; between=1: a camera halfway between every two
training views that stand next to each other in the list, too; rows=0.1: beside the pictures' error so much of the mean squared distance of 65,536 rows' corrections (drawn from all) from their true ones, in
units of the coding's error: it says something about rows and directions of which the views say nothing; by=size: these rows drawn by what a camera anywhere would see of them (opacity x the two largest
scales, at most what one in a thousand has).

`by view`: every test view's error by itself, as decoded (x 1e6) and what is left of it (%). `trained`: the same error over twelve of the training views that the solution looked at (more matrices can learn the views by heart). Prints first how much the pictures answer to a change of the same size (in the coding error's units), by path and column class and by path and band of axes; then as e103_groups.py does.

(Ran with gsclab.fcgs_sent_layer and gsclab.fcgs_restorer as commit cd73237 has them.)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_groups import Grouped, cells, sizes, types
from e103_sent import of_kind

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab import fcgs_restorer as RS
from gsclab import fcgs_sent_layer as SL
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits



def between(views):
    """The cameras halfway between neighbours of the list (their centres' middle, half of the turn)."""
    import dataclasses

    import numpy as np
    from scipy.spatial.transform import Rotation

    out = []
    for a, b in zip(views, views[1:]):
        half = Rotation.from_matrix(a.R) * Rotation.from_rotvec(0.5 * (Rotation.from_matrix(a.R).inv() * Rotation.from_matrix(b.R)).as_rotvec())
        R, eye = half.as_matrix(), 0.5 * (-a.R @ a.T - b.R @ b.T)
        out.append(dataclasses.replace(a, R=R.astype(a.R.dtype), T=(-R.T @ eye).astype(np.asarray(a.T).dtype)))
    return out


BANDS = [0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 1 << 20]
CLASSES = {"DC": range(3), "degree 1": range(3, 12), "degree 2": range(12, 27), "degree 3": range(27, 48), "opacity": [48], "scales": range(49, 52), "rotation": range(52, 56)}


class Solver(Grouped):
    """`scale` [2, F, 56]: Z's own units on top of the coding error's."""

    scale = None

    def matrices(self, z):
        if self.scale is not None:
            z = [z[0] * self.scale, z[1] * self.scale if self.many > 1 else z[1]]
        return super().matrices(z)

    def slope(self, by_number, corrections, seen=None):
        got = super().slope(by_number, corrections, seen)
        return got if self.scale is None else [g * self.scale for g in got]

    def answers(self, views, base):
        """[2, F, 56]: the pictures' mean squared change, in units of `base`, for every number of Z by itself, over the change squared. The slope of a picture whose pixels have random signs is, squared, that
        answer on average, for all numbers at once; a view a draw."""
        s, gen, total = self.s, torch.Generator("cuda").manual_seed(0), torch.zeros_like(self.none()[0])
        for v in views:
            _, seen = self._shown(v)
            rows = torch.cat([rows[i] for rows, i in zip(self.rows, seen)])
            now = self.corrections(self.none(), seen).requires_grad_(True)
            picture = RS.draw(s.pos[rows], s.geo[rows] + now[:, 48:], v, s.dec[rows].float() + now[:, :48]).clamp(0, 1)
            sign = torch.randint(0, 2, picture.shape, generator=gen, device="cuda").float() * 2 - 1
            by = torch.autograd.grad((picture * sign).sum() / picture.numel() ** 0.5, now)[0]
            scale, self.scale = self.scale, None
            total += self.slope(by, now.detach(), seen)[0].pow(2) / base / len(views)
            self.scale = scale
        return total

    def solve(self, views, steps, lr, base, rise=0.1, eps=0.0, worth=0.0, at=0.01, true=0.0, by_size=False):
        s, z, gen = self.s, self.none(), torch.Generator("cuda").manual_seed(1)
        m, v, kept = [torch.zeros_like(x) for x in z], [torch.zeros_like(x) for x in z], {}
        order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
        for k, j in enumerate(order):
            if j in kept:
                want, seen = kept[j][0].float() / 255, kept[j][1]
            else:
                want, seen = self._shown(views[j])
                if len(kept) < 400:
                    kept[j] = (want * 255).round().to(torch.uint8), seen
            rows = torch.cat([rows[i] for rows, i in zip(self.rows, seen)])
            now = self.corrections(z, seen).requires_grad_(True)
            error = (RS.draw(s.pos[rows], s.geo[rows] + now[:, 48:], views[j], s.dec[rows].float() + now[:, :48]).clamp(0, 1) - want).pow(2).mean() / base
            slopes = self.slope(torch.autograd.grad(error, now)[0], now.detach(), seen)
            if true:                                                   # (rows drawn from all, as many of a group as it has)
                n = sum(len(r) for r in self.rows)
                some = [torch.randint(len(r), (max(1, 65536 * len(r) // n),), generator=gen, device="cuda") if len(r) else r for r in self.rows]
                if by_size:
                    if k == 0:
                        large = torch.sigmoid(s.geo[:, 0]) * s.geo[:, 1:4].topk(2, 1).values.sum(1).exp()
                        large = large.clamp_max(large.kthvalue(int(0.999 * len(large))).values)
                        along_ = [large[r].double().cumsum(0) for r in self.rows]
                        parts = [int(65536 * float(a[-1]) / float(sum(b[-1] for b in along_ if len(b)))) + 1 if len(a) else 0 for a in along_]
                    some = [torch.searchsorted(a, torch.rand(m, generator=gen, device="cuda", dtype=torch.float64) * a[-1]).clamp_max(len(a) - 1) if m else a.long() for a, m in zip(along_, parts)]
                c = self.corrections(z, some)
                rows = torch.cat([r[i] for r, i in zip(self.rows, some)])
                unit = self.unit[(~s.fea[rows]).long()]
                want_ = torch.cat([s.own[rows].float() - s.dec[rows].float(), s.own_geo[rows] - s.geo[rows]], 1)
                slopes = [a + b for a, b in zip(slopes, self.slope(2 * true * ((c - want_) / unit).clamp(-3, 3) / unit / c.numel(), c, some))]
            along = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
            for n, g in enumerate(slopes):
                if worth:                                              # (a byte is worth 0.01 / (1000 worth) of the loss)
                    g = g + 0.01 / (8000 * worth) * 2 * z[n] / ((at * at + z[n] * z[n]) * math.log(2))
                m[n].lerp_(g, 0.1)
                v[n].lerp_(g * g, 0.001)
                if n == 0 or self.many > 1:
                    size = (v[n] / (1 - 0.999 ** (k + 1))).sqrt()
                    z[n] -= along * lr * (1 + eps) * (m[n] / (1 - 0.9 ** (k + 1))) / (size + eps * size.pow(2).mean().sqrt() + 1e-12)
        return z


def main():
    path, lam, which, kind, ways = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(","), sys.argv[4], sys.argv[5].split(",")
    w = {"steps": "600", "lr": "0.002", "views": "96", "at": "0.005,0.01,0.02", "test": "12", **dict(x.split("=") for x in sys.argv[6:])}
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run, model = torch.load(path, map_location="cpu", weights_only=False), program("cuda"), fb.codec(lam)
    net = of_kind(state, kind)
    dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    for name in which:
        ply = dev[int(name)]
        xyz, fea = fb.read_gaussians_cpu(ply)
        everyone, vs = RS.training_views(ply), views_of(ply)
        vs = vs[:: max(1, -(-len(vs) // int(w["test"])))]
        s = RS.Decoded(model, run, state["rates"].index(lam), xyz, fea, net.sets)
        want = fr.pictures(s.pos, s.own_geo, vs, s.own.float())
        base, lost = RS.judged(s, {"": lambda: s.dec.float()}, vs, want=want)[""], RS.decoder_error(s, RS.spread(everyone, 8)) + RS.FLOOR
        print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "gaussians": len(xyz), "psnr": round(base["psnr"], 3), "training views": len(everyone)}), flush=True)
        answers = None
        for way in ways:
            torch.cuda.empty_cache()
            grouping, *options = way.split(":")
            o, many = dict(x.split("=") for x in options), int("".join(c for c in grouping if c.isdigit()))
            label = {"": lambda: torch.zeros(len(s.pos), dtype=torch.long, device="cuda"), "cells": lambda: cells(s.pos, many), "types": lambda: types(s, net, many),
                     "size": lambda: sizes(s, many)}[grouping.rstrip("0123456789")]()
            t0, layer = time.time(), Solver(s, net, label, many)
            if "scale" in o:                                            # (this: from this scene; or the beginning of another's name, whose answers a run before has kept)
                keep = Path("outputs/E103/_look") / f"answers_{scene_id(ply)[:12]}_{lam}_{kind}.pt"
                if answers is None:
                    one = layer if many == 1 else Solver(s, net, torch.zeros_like(label), 1)
                    answers = one.answers(RS.spread(everyone, int(w["views"])), lost)
                    del one
                    torch.save(answers.cpu(), keep)
                    F = answers.shape[1]
                    edges = [min(b, F) for b in BANDS if b < F] + [F]
                    print(json.dumps({"what": "answers by column", **{f"{('fea', 'feq')[p]} {c}": float(f"{answers[p][:, list(i)].mean():.3g}") for p in range(2) for c, i in CLASSES.items()}}), flush=True)
                    print(json.dumps({"what": "answers by axis", "from": edges[:-1], **{("fea", "feq")[p]: [float(f"{answers[p, a:b].mean():.3g}") for a, b in zip(edges, edges[1:])] for p in range(2)}}), flush=True)
                a = answers if o["scale"] == "this" else torch.load(next(keep.parent.glob(f"answers_{o['scale']}*_{lam}_{kind}.pt"))).cuda()
                scale = a.clamp_min(1e-4 * a.max()).rsqrt()
                layer.scale = scale / scale.log().mean().exp()          # (as large as the plain units on the (geometric) average: the same steps say the same bytes, about)
            many_views, steps = int(o.get("views", w["views"])), int(o.get("steps", w["steps"]))
            views = RS.spread(everyone, many_views) if many_views else everyone
            looked = RS.spread(views, 12)
            if int(o.get("between", 0)):
                views = [v for pair in zip(everyone, [*between(everyone), everyone[-1]]) for v in pair]
            z = layer.solve(views, steps, float(w["lr"]), lost, eps=float(o.get("eps", 0)), worth=float(o.get("rate", 0)), true=float(o.get("rows", 0)), by_size=o.get("by") == "size")
            torch.cuda.synchronize()
            took = round(time.time() - t0, 1)
            for step in [0.0, *(float(v) for v in w["at"].split(","))]:
                back, size = layer.through_bytes(z, step) if step else (z, 0)

                def made():
                    d = layer.corrections(back)
                    return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
                got = RS.judged(s, {"x": made}, vs, want=want)["x"]
                if not step:
                    c, g = made()
                    pair = [torch.stack([(RS.draw(s.pos, geo, v, colours).clamp(0, 1) - RS.draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1)).pow(2).mean() for v in looked]).mean().item()
                            for geo, colours in ((g, c), (s.geo, s.dec.float()))]
                    trained = round(100 * (pair[0] / pair[1] - 1), 2)
                    shown, plain = fr.pictures(s.pos, g, vs, c), fr.pictures(s.pos, s.geo, vs, s.dec.float())
                    each = [[(a.float() - b.float()).div(255).pow(2).mean().item() for a, b in zip(q, want)] for q in (plain, shown)]
                    by_view = [[round(1e6 * a, 1), round(100 * b / a)] for a, b in zip(*each)]
                    del c, g, shown, plain
                print(json.dumps({"what": f"{way}: {f'step {step}' if step else 'not rounded'}", "error": round(100 * (got["error"] / base["error"] - 1), 2), "psnr": round(got["psnr"] - base["psnr"], 4),
                                  "kB": round(size / 1000, 2), **({} if step else {"seconds": took, "trained": trained, "by view": by_view})}), flush=True)
            del layer, z, back
        print(json.dumps({"peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
        del s


if __name__ == "__main__":
    main()
