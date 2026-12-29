"""The look of e103_refit2.py gone on (exploratory, dev only): a last layer for every part of the scene. A kilobyte of the change costs next to nothing beside the file (one point of the pictures' error is
worth about a third of a percent of the file at lambda 16e-4), so what the change can hold is the question, not what it costs. The scene is cut along a space-filling curve into `cells` pieces of as many
rows, which the decoder cuts as well from the decoded positions; every piece has a change of its own beside the one that all share:

    correction of a row = shared network + h (Z + Z_piece) in the features' own axes

    e103_refit3.py <checkpoint of the restorer> <rates> <dev's scenes, by size> <variant> [<variant> ...]

A variant: <kind>[:key=value ...] with the keys of e103_refit2.py (read, by, lr, steps: those of the change that all pieces share); a kind may also be rand-own or rand-near: the same network before any
training, which corrects nothing by itself: what the features are worth that nobody has taught. And
    (since 07:20 the defaults are lr=0.002 steps=600 begin=zero most=3: the first run showed that a free change goes wild where the training views hardly look, and that the rows' own solution as a beginning
     leaves many numbers that no picture asks for)
    cells=8 more=600 lr2=0.002     pieces, the steps that move their own changes (together with the shared one), and their rate
    price=0.0                      what an integer's size costs while they learn, in units of the decoder's error per kilobyte (by the smooth measure log2(1 + (z / step)^2) / 2 bits a number)
    every=32 | 0                   training views that are looked at (0: all of them)
    begin=rows | zero              the shared change begins at what the rows' own errors ask for, or at none
    by=pixels mix=0.1              the axes of what eight training views' pixels show of the features (drawn like colours), with a share `mix` of the rows' own: a change that all rows of a pixel share counts for
                                   more there than one that averages out (for the look alone: the decoder would need the views, or axes fixed for all scenes)
    flat=1                         the integers' step is the same for the constant colours and for the harmonics, in the numbers' own units (0: in units of each column's error)
    most=0                         the fea path's whole correction stays within so many units of its error (0: free; the feq path's always stays inside its step), smoothly: most * tanh(x / most)
    geo=1                          the change moves the geometry's decoded numbers, too (opacity, log scales, rotation): eight columns more, in units of their rounding's error
(Run with networks from before the module corrected the geometry as well: e103_shape_units.py brings their checkpoints into the form that it reads now.)
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import e103_refit2 as R2  # noqa: E402

from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab import fcgs_render as fr  # noqa: E402
from gsclab import fcgs_restorer as RS  # noqa: E402
from gsclab.fcgs_rapid_near import Curve, program  # noqa: E402
from gsclab.fcgs_rate_quality import views_of  # noqa: E402
from gsclab.fcgs_train import scene_id, splits  # noqa: E402

STEPS = (0.01, 0.02, 0.05)
AT_ONCE = 1 << 17


class Pieces(R2.Change):
    """Z [1 + cells, 2, F, 48 or, with the geometry, 56]: the first for all rows, the others for the pieces."""

    def __init__(self, s, h, first, like, by: str, cells: int, run, geometry: bool = False, begin: str = "rows", most: float = 0.0, views=None, mix: float = 0.1,
                 flat: bool = False):
        super().__init__(s, h, first, like, "plain" if by == "pixels" else by)
        self.most = most
        if by == "pixels":
            for p, rows in enumerate(self.paths):
                if len(rows):
                    g = seen(s, self.h[p], rows, views) + mix * sum(x.double().T @ x.double() for x in self.h[p].split(AT_ONCE)) / len(rows)
                    size, axes = torch.linalg.eigh(g)
                    self.turn[p] = (axes / size.clamp_min(R2.LEAST * size[-1]).sqrt()).flip(1).float()
        self.outs = 56 if geometry else 48
        self.begin = torch.zeros(1 + cells, 2, self.turn.shape[1], self.outs, device=h.device)
        if begin == "rows":
            self.begin[0, :, :, :48] = self.solve(1e-3)
        if geometry:                                                    # (what the rounding errs by, weighted by what the views see of the rows)
            w = s.counts.sum(1).double()
            off = [((s.own_geo[r] - s.geo[r]).double().pow(2) * w[r, None]).sum(0).div(w[r].sum().clamp_min(1e-30)).sqrt().float() for r in self.paths]
            self.unit = torch.cat([self.unit, torch.stack(off)], 1)
        self.grid = torch.ones_like(self.unit)                          # (the integers' step, in units of the coordinates)
        if flat:
            self.grid[:, :48] = self.unit[:, :48].mean(1, keepdim=True) / self.unit[:, :48]
        order = Curve(run, s.pos).order
        cell = torch.empty(len(s.pos), dtype=torch.long, device=s.pos.device)
        cell[order] = torch.arange(len(order), device=order.device) * cells // len(order)
        self.cells, self.cut = cells, []
        for p, rows in enumerate(self.paths):                           # (a path's rows piece by piece)
            by_cell = cell[rows].sort(stable=True)
            self.paths[p], self.h[p] = rows[by_cell.indices], self.h[p][by_cell.indices]
            self.cut.append([0, *torch.bincount(by_cell.values, minlength=cells).cumsum(0).tolist()])

    def slices(self, p: int):
        for c in range(self.cells):
            for a in range(self.cut[p][c], self.cut[p][c + 1], AT_ONCE):
                yield c, slice(a, min(a + AT_ONCE, self.cut[p][c + 1]))

    @torch.no_grad()
    def both(self, z) -> tuple:
        """The colours [N, 48] and the geometry [N, 8] with the change."""
        out, geo = self.first.float(), self.s.geo.float().clone() if self.outs > 48 else self.s.geo
        for p, rows in enumerate(self.paths if z is not None else ()):
            d = torch.einsum("fg,cgk->cfk", self.turn[p], z[0, p] + z[1:, p]) * self.unit[p]
            for c, i in self.slices(p):
                here, by = rows[i], self.h[p][i].float() @ d[c]
                now = out[here] + by[:, :48]
                if p == 0 and self.most:
                    now = self.most * self.unit[0, :48] * torch.tanh(now / (self.most * self.unit[0, :48]))
                out[here] = now if p == 0 else now.clamp(-0.5 * self.step, 0.5 * self.step)
                if self.outs > 48:
                    geo[here] += self.most * self.unit[p, 48:] * torch.tanh(by[:, 48:] / (self.most * self.unit[p, 48:])) if self.most else by[:, 48:]
        return out.add_(self.s.dec), geo

    def colours(self, z) -> torch.Tensor:
        return self.both(z)[0]

    @torch.no_grad()
    def slope(self, z, by_colour, colours=None, geo=None) -> list:
        """by_colour: the slope for the colours, the geometry's behind it where the change moves it; colours: what `both` gave (needed where the fea path's correction is bounded)."""
        g = torch.zeros_like(z)
        for p, rows in enumerate(self.paths):
            for c, i in self.slices(p):
                by = by_colour[rows[i]]
                here = rows[i]
                if p == 0 and self.most:
                    by[:, :48] *= 1 - ((colours[here] - self.s.dec[here].float()) / (self.most * self.unit[0, :48])).pow(2)
                if self.outs > 48 and self.most:
                    by[:, 48:] *= 1 - ((geo[here] - self.s.geo[here].float()) / (self.most * self.unit[p, 48:])).pow(2)
                g[1 + c, p] += self.h[p][i].float().T @ by
            g[1:, p] = torch.einsum("gf,cgk->cfk", self.turn[p], g[1:, p]) * self.unit[p]
        g[0] = g[1:].sum(0)
        return [g]


@torch.no_grad()
def seen(s, h, rows, views, share: int = 8) -> torch.Tensor:
    """[F, F]: the second moments of the features `h` of the rows as the views' pixels show them (one pixel in `share`), over the constant's own."""
    F, g = h.shape[1], 0
    probe = torch.randn(len(s.pos), 3, device=h.device)
    assert torch.allclose(RS.draw(s.pos, s.geo, views[0], flat=-probe), -RS.draw(s.pos, s.geo, views[0], flat=probe), atol=1e-3), "the rasteriser cuts plain colours below 0"
    for k, v in enumerate(views):
        shown = []
        for a in range(0, F, 3):
            flat = torch.zeros(len(s.pos), 3, device=h.device)
            flat[rows, : min(3, F - a)] = h[:, a: a + 3].float()
            picture = RS.draw(s.pos, s.geo, v, flat=flat).flatten(1)
            pick = torch.arange(k % share, picture.shape[1], share, device=h.device) if a == 0 else pick
            shown.append(picture[: min(3, F - a), pick])
        shown = torch.cat(shown).double()
        g = g + shown @ shown.T
    return g / g[-1, -1]


def learn(c, z, views, base: float, steps: int, lr: float, lr2: float, price: float, step: float) -> None:
    """z moved on by Adam, a view a step (the uncompressed scene is drawn beside it); lr: the rate of the change that all pieces share, lr2: of their own."""
    s = c.s
    m, v = torch.zeros_like(z), torch.zeros_like(z)
    rate = torch.full((len(z), 1, 1, 1), lr2, device=z.device)
    rate[0] = lr
    order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()
    for k in range(steps):
        with torch.no_grad():
            want = RS.draw(s.pos, s.own_geo, views[order[k]], s.own.float()).clamp(0, 1)
        shown = [x.requires_grad_(True) for x in c.both(z)[: 1 + (c.outs > 48)]]
        error = (RS.draw(s.pos, shown[1] if c.outs > 48 else s.geo, views[order[k]], shown[0]).clamp(0, 1) - want).pow(2).mean() / base
        g, = c.slope(z, torch.cat(torch.autograd.grad(error, shown), 1), *(x.detach() for x in shown))
        if price:                                                       # (d/dz of price x bits / 8000)
            g += price / 8000 / math.log(2) * z / (step * step + z * z)
        m.lerp_(g, 0.1)
        v.lerp_(g * g, 0.001)
        along = min(1.0, (k + 1) / max(1, 0.1 * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - 0.1 * steps) / (0.9 * steps))))
        z -= along * rate * (m / (1 - 0.9 ** (k + 1))) / ((v / (1 - 0.999 ** (k + 1))).sqrt() + 1e-12)


def of_kind(state: dict, kind: str):
    """The network that gives the features, and the one whose units are used."""
    if kind == "none":
        return None, RS.made(state, "near")
    if kind.startswith("rand-"):
        units = state["nets"]["near"]
        torch.manual_seed(0)
        net = RS.Restorer({k: units[k] for k in RS.UNITS}, kind[5:], state["width"]).cuda().eval()
        for m in net.modules():                                         # (PyTorch's own beginning shrinks what goes through a layer to a third: after five layers all rows would look alike)
            if isinstance(m, torch.nn.Linear) and m is not net.last[-1]:
                torch.nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        return net, net
    return (net := RS.made(state, kind)), net


def main():
    path, rates, which, variants = sys.argv[1], [float(v) for v in sys.argv[2].split(",")], [int(k) for k in sys.argv[3].split(",")], sys.argv[4:]
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run = torch.load(path, map_location="cpu", weights_only=False), program("cuda")
    models = {lam: fb.codec(lam) for lam in rates}
    from gsclab import dl3dv_imgs as di

    dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    for k in which:
        ply = dev[k]
        xyz, fea = fb.read_gaussians_cpu(ply)
        everyone = fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), "train")
        vs = views_of(ply)
        vs, want = vs[:: max(1, -(-len(vs) // 12))], None
        for lam in rates:
            s = RS.Decoded(models[lam], run, state["rates"].index(lam), xyz, fea, 2)
            s.count(RS.spread(everyone, 32), torch.Generator("cuda").manual_seed(0))
            want = fr.pictures(s.pos, s.own_geo, vs, s.own.float()) if want is None else want
            base, lost = RS.judged(s, {"": lambda: s.dec.float()}, vs, want=want)[""], RS.decoder_error(s, RS.spread(everyone, 8))

            def told(what: str, c, z, size: float = 0.0, **more):
                colours, geo = c.both(z)
                kept, s.geo = s.geo, geo
                got = RS.judged(s, {"x": lambda: colours}, vs, want=want)["x"]
                s.geo = kept
                print(json.dumps({"what": what, "error": round(100 * (got["error"] / base["error"] - 1), 2), "psnr": round(got["psnr"] - base["psnr"], 4), "kB": round(size / 1000, 2), **more}), flush=True)

            print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "gaussians": len(xyz), "psnr": round(base["psnr"], 3), "training views": len(everyone)}), flush=True)
            for v in variants:
                kind, *words = v.split(":")
                w = {"read": "last", "by": "plain", "lr": "0.002", "steps": "600", "cells": "1", "more": "0", "lr2": "0.002", "price": "0", "every": "0", "at": "0.02", "begin": "zero", "geo": "0", "most": "3", "mix": "0.1", "flat": "0", **dict(x.split("=") for x in words)}
                net, like = of_kind(state, kind)
                torch.cuda.empty_cache()
                t0 = time.time()
                c = Pieces(s, *R2.features(s, net, like, w["read"]), like, w["by"], int(w["cells"]), run, w["geo"] == "1", w["begin"], float(w["most"]), RS.spread(everyone, 8), float(w["mix"]), w["flat"] == "1")
                views = RS.spread(everyone, int(w["every"])) if int(w["every"]) else everyone
                z = c.begin.clone()
                learn(c, z, views, lost, int(w["steps"]), float(w["lr"]), 0.0, float(w["price"]), float(w["at"]))
                torch.cuda.synchronize()
                first = round(time.time() - t0, 1)
                told(f"{v}: the shared change, not quantised", c, z, 4 * z[0].numel(), seconds=first)
                if int(w["more"]):
                    learn(c, z, views, lost, int(w["more"]), float(w["lr"]) / 3, float(w["lr2"]), float(w["price"]), float(w["at"]))
                    torch.cuda.synchronize()
                    told(f"{v}: and the pieces' own, not quantised", c, z, 4 * z.numel(), seconds=round(time.time() - t0, 1))
                kept = Path("outputs/E103/_look/tokens")                # (for the design of their coder)
                kept.mkdir(parents=True, exist_ok=True)
                torch.save({"z": z.half().cpu(), "variant": v, "scene": scene_id(ply)[:12], "rate": lam}, kept / f"{scene_id(ply)[:12]}_{lam}_{v.replace(':', '_').replace('=', '')}.pt")
                for step in STEPS:
                    n = (z / (step * c.grid[:, None])).round()
                    told(f"{v}: step {step}", c, n * step * c.grid[:, None], R2.bytes_of(n), zero=round(float((n == 0).float().mean()), 3))
                print(json.dumps({"peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
                del c, z
            del s
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
