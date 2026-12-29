"""More than one matrix a path for the scene's own last layer (exploratory, dev only): does a scene gain when groups of its rows have a change of their own beside the one that all rows of the path share?
What is sent grows with the groups, what a point of the pictures' error is worth grows with the scene: a large scene could pay for more.

    e103_groups.py <checkpoint> <rate> <dev's scenes, by size, or a name's beginning> <kinds as in e103_sent.py> <groupings> [key=value ...]       steps=600 lr=0.002 views=96 at=0.01,0.02 test=12

groupings: 1 (none); cells<M>: boxes of the space, halved at the median along their longest side; types<M>: k-means over the decoded colour, opacity and scales; size<M>: by the largest scale, as many rows in each.

Prints as e103_sent.py does; the bytes are gsclab.table_coder's: the shared change's table and the groups' one.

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
from e103_sent import of_kind

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab import fcgs_restorer as RS
from gsclab import fcgs_sent_layer as SL
from gsclab import table_coder
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits


def cells(pos, many):
    """Boxes with as many rows each."""
    label, now = torch.zeros(len(pos), dtype=torch.long, device=pos.device), 1
    while now < many:
        new = label.clone()
        for g in range(now):
            i = (label == g).nonzero()[:, 0]
            x = pos[i]
            along = x[:, (x.quantile(0.95, 0) - x.quantile(0.05, 0)).argmax() if len(x) < 1 << 24 else 0]
            new[i] = 2 * g + (along > along.median())
        label, now = new, 2 * now
    return label


def types(s, net, many):
    x = (torch.cat([s.dec[:, :3].float(), s.geo[:, :4]], 1) - net.mean[s.rate][[0, 1, 2, 48, 49, 50, 51]]) / net.std[s.rate][[0, 1, 2, 48, 49, 50, 51]]
    gen = torch.Generator("cuda").manual_seed(0)
    c = x[torch.randperm(len(x), generator=gen, device=x.device)[: many]]
    for _ in range(30):
        near = torch.cat([torch.cdist(y, c).argmin(1) for y in x.split(1 << 18)])
        c = torch.stack([x[near == g].mean(0) if (near == g).any() else c[g] for g in range(many)])
    return near


def sizes(s, many):
    x = s.geo[:, 1:4].max(1).values
    order = x.argsort()
    label = torch.empty(len(x), dtype=torch.long, device=x.device)
    label[order] = torch.arange(len(x), device=x.device) * many // len(x)
    return label


class Grouped(SL.Layer):
    """Z: [a list of the shared [2, F, 56] and the groups' [M, 2, F, 56]]. `rows`, `h`: path after path, group after group."""

    def __init__(self, s, net, label, many):
        super().__init__(s, net)
        self.many, rows, h = many, [], []
        for p in range(2):
            of, x = label[self.rows[p]], self.h[p].cpu()
            self.h[p] = None
            for g in range(many):
                i = (of == g).nonzero()[:, 0]
                rows.append(self.rows[p][i])
                h.append(x[i.cpu()].cuda())
            del x
        self.rows, self.h = rows, h

    def none(self):
        F = self.turn.shape[1]
        return [torch.zeros(2, F, 56, device="cuda"), torch.zeros(self.many, 2, F, 56, device="cuda")]

    def matrices(self, z):
        """[2 M, F, 56], as `rows`."""
        own = z[0][:, None] + (z[1].transpose(0, 1) if self.many > 1 else 0)                       # [2, M, F, 56]
        return torch.stack([self.turn[p] @ (own[p, g] * self.unit[p]) for p in range(2) for g in range(self.many)])

    @torch.no_grad()
    def corrections(self, z, seen=None):
        d, got = self.matrices(z), []
        path = torch.tensor([True, False], device="cuda")
        for k, i in self._pieces(seen):
            p = k // self.many
            got.append(SL.bounded(self.first[self.rows[k][i]].float() + self.h[k][i].float() @ d[k], path[p], self.unit[p], self.step))
        if seen is not None:
            return torch.cat(got)
        out = self.first.float()
        for (k, i), by in zip(self._pieces(None), got):
            out[self.rows[k][i]] = by
        return out

    @torch.no_grad()
    def slope(self, by_number, corrections, seen=None):
        F = self.turn.shape[1]
        g, a = torch.zeros(2 * self.many, F, 56, device="cuda"), 0
        for k, i in self._pieces(seen):
            p = k // self.many
            here, where = slice(48, 56) if p else slice(0, 56), slice(a, a + len(i))
            by, a = by_number[where].clone(), a + len(i)
            by[:, here] *= 1 - (corrections[where][:, here] / (SL.MOST * self.unit[p, here])).pow(2)
            g[k] += self.h[k][i].float().T @ by
        g = torch.stack([self.turn[k // self.many].T @ g[k] * self.unit[k // self.many] for k in range(len(g))]).view(2, self.many, F, 56)
        return [g.sum(1), g.transpose(0, 1).clone()]

    def solve(self, views, steps, lr, base, rise=0.1):
        s, z = self.s, self.none()
        m, v, kept = [torch.zeros_like(x) for x in z], [torch.zeros_like(x) for x in z], {}
        order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
        for k, j in enumerate(order):
            if j in kept:
                want, seen = kept[j][0].float() / 255, kept[j][1]
            else:
                want, seen = self._shown(views[j])
                kept[j] = (want * 255).round().to(torch.uint8), seen
            rows = torch.cat([rows[i] for rows, i in zip(self.rows, seen)])
            now = self.corrections(z, seen).requires_grad_(True)
            error = (RS.draw(s.pos[rows], s.geo[rows] + now[:, 48:], views[j], s.dec[rows].float() + now[:, :48]).clamp(0, 1) - want).pow(2).mean() / base
            along = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
            for n, g in enumerate(self.slope(torch.autograd.grad(error, now)[0], now.detach(), seen)):
                m[n].lerp_(g, 0.1)
                v[n].lerp_(g * g, 0.001)
                if n == 0 or self.many > 1:
                    z[n] -= along * lr * (m[n] / (1 - 0.9 ** (k + 1))) / ((v[n] / (1 - 0.999 ** (k + 1))).sqrt() + 1e-12)
        return z

    def through_bytes(self, z, step):
        """(Z as it is read back, bytes)."""
        size, back = 1, []
        for n, x in enumerate(z):
            if n and self.many == 1:
                back.append(x)
                continue
            q = (x / step).round().int().cpu().numpy()
            codes = table_coder.write(q, SL.GROUP, SL.KIND)
            size += len(codes)
            back.append(torch.from_numpy(table_coder.read(codes, q.shape, SL.GROUP, SL.KIND)).cuda() * step)
        return back, size


def main():
    path, lam, which, kinds, groupings = sys.argv[1], float(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(","), sys.argv[5].split(",")
    w = {"steps": "600", "lr": "0.002", "views": "96", "at": "0.01,0.02", "test": "12", **dict(x.split("=") for x in sys.argv[6:])}
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run, model = torch.load(path, map_location="cpu", weights_only=False), program("cuda"), fb.codec(lam)
    nets = {k: of_kind(state, k) for k in kinds}
    dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    for name in which:
        ply = dev[int(name)] if len(name) < 3 else next(p for p in dev if scene_id(p).startswith(name))
        xyz, fea = fb.read_gaussians_cpu(ply)
        everyone, vs = RS.training_views(ply), views_of(ply)
        vs = vs[:: max(1, -(-len(vs) // int(w["test"])))]
        s = RS.Decoded(model, run, state["rates"].index(lam), xyz, fea, max(n.sets for n in nets.values()))
        want = fr.pictures(s.pos, s.own_geo, vs, s.own.float())
        base, lost = RS.judged(s, {"": lambda: s.dec.float()}, vs, want=want)[""], RS.decoder_error(s, RS.spread(everyone, 8)) + RS.FLOOR
        print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "gaussians": len(xyz), "psnr": round(base["psnr"], 3), "training views": len(everyone)}), flush=True)
        for kind in kinds:
            for grouping in groupings:
                torch.cuda.empty_cache()
                net, many = nets[kind], int("".join(c for c in grouping if c.isdigit()))
                label = {"": lambda: torch.zeros(len(s.pos), dtype=torch.long, device="cuda"), "cells": lambda: cells(s.pos, many), "types": lambda: types(s, net, many),
                         "size": lambda: sizes(s, many)}[grouping.rstrip("0123456789")]()
                t0, layer = time.time(), Grouped(s, net, label, many)
                z = layer.solve(RS.spread(everyone, int(w["views"])), int(w["steps"]), float(w["lr"]), lost)
                torch.cuda.synchronize()
                took = round(time.time() - t0, 1)
                for step in [0.0, *(float(v) for v in w["at"].split(","))]:
                    back, size = layer.through_bytes(z, step) if step else (z, 0)

                    def made():
                        d = layer.corrections(back)
                        return s.dec.float() + d[:, :48], s.geo + d[:, 48:]
                    got = RS.judged(s, {"x": made}, vs, want=want)["x"]
                    print(json.dumps({"what": f"{kind}, {grouping}: {f'step {step}' if step else 'not rounded'}", "error": round(100 * (got["error"] / base["error"] - 1), 2),
                                      "psnr": round(got["psnr"] - base["psnr"], 4), "kB": round(size / 1000, 2), **({} if step else {"seconds": took, "rows a group": label.bincount(minlength=many).tolist()[: 8]})}), flush=True)
                del layer, z, back
        print(json.dumps({"peak GiB": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)}), flush=True)
        del s


if __name__ == "__main__":
    main()
