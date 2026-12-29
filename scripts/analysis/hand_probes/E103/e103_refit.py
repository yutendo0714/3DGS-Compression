"""A look beside E103 (exploratory, dev only): the shared network's last layer fitted anew to the scene by the encoder, and the change sent with the file.

The networks of gsclab.fcgs_restorer take far more off the rows of the scenes that they are being taught on than off a new scene's: a part of what a network can know of the colours is the scene's own. The
decoder cannot learn it, for it has no true colours of the fea path. The encoder has them. The last layer is linear in the shared network's features h of a row (256 numbers and a 1), so what the encoder
adds to the shared correction is h D, one D [257, 48] a path, and

    rows      the best D for the rows' own errors, each row by what it counts, comes in closed form;
    pictures  the best D for the pictures is found by some hundred steps on the encoder's own renderings of the uncompressed scene (no network runs in them: h is there once and for all).

D is sent in the coordinates of the features' own axes in this scene, which the decoder finds from its decoded rows (a direction in which the features hardly move costs nothing): integers with one step
for all of them, in units of the output's error.

    e103_refit.py <checkpoint of the restorer> <rate> <dev's scenes, by size: 0,2,4> <kinds: none (the row's decoded numbers alone, no shared network), own, dict, near, deep> [steps by pictures] [ridge]
Prints per scene and kind: the pictures' error over the test views (% of the decoder's own gone or come) and PSNR's gain, for the shared network alone and with D as sent at several steps, and D's bytes.
(Run with networks from before the module corrected the geometry as well: e103_shape_units.py brings their checkpoints into the form that it reads now.)
"""
import json
import math
import os
import sys
import time

import torch
from torch import nn

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_render as fr
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits

STEPS = (0.05, 0.1, 0.2, 0.4)                                           # of the integers, in units of the output's error
AT_ONCE = 1 << 17                                                       # rows a piece


@torch.no_grad()
def features(s: RS.Decoded, net: RS.Restorer | None, like: RS.Restorer) -> tuple[torch.Tensor, torch.Tensor]:
    """[N, F] (fp16) what the last layer reads of every row, with a 1 behind; [N, 48] (fp16) the shared network's correction (0 without a network: then the row's decoded numbers are the features)."""
    n, device = len(s.pos), s.pos.device
    if net is None:
        x = (torch.cat([s.dec.float(), s.geo], 1) - like.mean[s.rate]) / like.std[s.rate]
        return torch.cat([x, torch.ones(n, 1, device=device)], 1).half(), torch.zeros(n, 48, dtype=torch.half, device=device)
    kept, h, first = [], None, torch.empty(n, 48, dtype=torch.half, device=device)
    hook = net.last[-1].register_forward_pre_hook(lambda m, a: kept.append(a[0]))
    for i in torch.arange(n, device=device).split(RS.pieces(net)):
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            first[i] = s.corrected(net, i)[:, :48].half()
        x = kept.pop()
        h = torch.empty(n, x.shape[1] + 1, dtype=torch.half, device=device) if h is None else h
        h[i, :-1], h[i, -1] = x.half(), 1.0
    hook.remove()
    return h, first


class Change:
    """The change of the last layer, D = turn · Z · unit a path: Z [2, F, 48] in the features' own axes in this scene, every coordinate in units of the output's error."""

    def __init__(self, s: RS.Decoded, h: torch.Tensor, first: torch.Tensor, like: RS.Restorer):
        self.s, self.first, F = s, first, h.shape[1]
        self.unit, self.step = like.error[s.rate], float(like.step[s.rate])
        self.paths = [s.fea.nonzero()[:, 0], (~s.fea).nonzero()[:, 0]]
        self.h = [h[rows] for rows in self.paths]
        self.turn = torch.zeros(2, F, F, device=h.device)               # [path, F, F]: features -> coordinates that vary by 1 each on this scene's rows
        for p, x in enumerate(self.h):
            if len(x):
                g = sum(v.T @ v for v in (x[i: i + AT_ONCE].double() for i in range(0, len(x), AT_ONCE))) / len(x)
                size, axes = torch.linalg.eigh(g)
                self.turn[p] = (axes / size.clamp_min(1e-6 * size[-1]).sqrt()).flip(1).float()                    # (the liveliest axis first)

    def solve(self, ridge: float) -> torch.Tensor:
        """Z in closed form: the rows' own squared errors, each by what the row counts in the training views."""
        s, z, weight = self.s, torch.zeros(2, self.turn.shape[1], 48, device=self.first.device), self.s.counts.sum(1).double()
        for p, rows in enumerate(self.paths):
            if not len(rows):
                continue
            a = b = 0
            for i in range(0, len(rows), AT_ONCE):
                j = rows[i: i + AT_ONCE]
                x, w = (self.h[p][i: i + AT_ONCE].float() @ self.turn[p]).double(), weight[j][:, None]
                left = (s.own[j].double() - s.dec[j].double() - self.first[j].double()) / self.unit[p].double()
                a, b = a + x.T @ (w * x), b + x.T @ (w * left)
            z[p] = torch.linalg.solve(a + ridge * a.diagonal().mean() * torch.eye(len(a), device=a.device, dtype=a.dtype), b).float()
        return z

    @torch.no_grad()
    def colours(self, z: torch.Tensor | None) -> torch.Tensor:
        """[N, 48]: the decoded colours with the shared network's corrections and the change."""
        out = self.first.float()
        for p, rows in enumerate(self.paths if z is not None else ()):
            d = self.turn[p] @ z[p] * self.unit[p]
            for i in range(0, len(rows), AT_ONCE):
                j = rows[i: i + AT_ONCE]
                now = out[j] + self.h[p][i: i + AT_ONCE].float() @ d
                out[j] = now if p == 0 else now.clamp(-0.5 * self.step, 0.5 * self.step)
        return out.add_(self.s.dec)

    @torch.no_grad()
    def slope(self, z: torch.Tensor, by_colour: torch.Tensor) -> torch.Tensor:
        """The slope by Z of what has the slope by_colour [N, 48] by the colours. (A feq row at the edge of its step keeps its slope: it may come back.)"""
        return torch.stack([self.turn[p].T @ sum((self.h[p][i: i + AT_ONCE].float().T @ by_colour[rows[i: i + AT_ONCE]] for i in range(0, len(rows), AT_ONCE)), torch.zeros_like(z[p])) * self.unit[p]
                            for p, rows in enumerate(self.paths)])


def by_pictures(c: Change, z: torch.Tensor, views: list, want: list, steps: int, lr: float, base: float) -> torch.Tensor:
    """Z moved on along the slope of the training views' pictures against the uncompressed scene's (a view a step, `base`: the decoder's own error), by Adam."""
    z, s = z.clone().requires_grad_(True), c.s
    opt = torch.optim.Adam([z], lr=lr)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    for k in (torch.randperm(steps, generator=torch.Generator().manual_seed(0)) % len(views)).tolist():
        now = c.colours(z).requires_grad_(True)
        shown = RS.draw(s.pos, s.geo, views[k], now).clamp(0, 1)
        z.grad = c.slope(z, torch.autograd.grad((shown - want[k].to(shown.device).float() / 255).pow(2).mean() / base, now)[0])
        opt.step()
        plan.step()
    return z.detach()


def bytes_of(q: torch.Tensor) -> float:
    """What the integers [2, F, 48] cost: per path eight axes at a time, the constant colours' numbers and the others apart, under a two-sided geometric whose mean size is sent (a byte)."""
    bits = 0.0
    for part in q.unbind(0):
        for block in (v for rows in part.split(8) for v in (rows[:, :3], rows[:, 3:])):
            m, n = float(block.abs().double().mean()), block.numel()
            bits += 8
            if m > 0:
                t = (math.sqrt(1 + m * m) - 1) / m
                bits -= n * math.log2((1 - t) / (1 + t)) + float(block.abs().double().sum()) * math.log2(t)
    return bits / 8


def main():
    path, lam, which, kinds = sys.argv[1], float(sys.argv[2]), [int(k) for k in sys.argv[3].split(",")], sys.argv[4].split(",")
    steps, ridge = int(sys.argv[5]) if len(sys.argv) > 5 else 300, float(sys.argv[6]) if len(sys.argv) > 6 else 1e-3
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state = torch.load(path, map_location="cpu", weights_only=False)
    rate, model, run = state["rates"].index(lam), fb.codec(lam), program("cuda")
    from gsclab import dl3dv_imgs as di

    dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)
    for k in which:
        ply = dev[k]
        xyz, fea = fb.read_gaussians_cpu(ply)
        s = RS.Decoded(model, run, rate, xyz, fea, 2)
        train = RS.spread(fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), "train"), 32)
        s.count(train, torch.Generator("cuda").manual_seed(0))
        vs = views_of(ply)
        vs = vs[:: max(1, -(-len(vs) // 12))]
        want, taught = (fr.pictures(s.pos, s.own_geo, v, s.own.float()) for v in (vs, train))
        base, lost = RS.judged(s, {"": lambda: s.dec.float()}, vs, want=want)[""], RS.decoder_error(s, train[::4])
        print(json.dumps({"scene": scene_id(ply)[:12], "gaussians": len(xyz), "fea": round(float(s.fea.float().mean()), 3), "psnr": round(base["psnr"], 3)}), flush=True)

        def told(what: str, colours, size: float = 0.0, **more):
            got = RS.judged(s, {"x": colours}, vs, want=want)["x"]
            print(json.dumps({"what": what, "error": round(100 * (got["error"] / base["error"] - 1), 2), "psnr": round(got["psnr"] - base["psnr"], 4), "kB": round(size / 1000, 2), **more}), flush=True)

        with torch.no_grad():
            told("the true colours", lambda: s.own.float())
        for kind in kinds:
            like = RS.made(state, "near" if kind == "none" else kind)
            t0 = time.time()
            c = Change(s, *features(s, None if kind == "none" else like, like), like)
            z = c.solve(ridge)
            torch.cuda.synchronize()
            took = round(time.time() - t0, 1)
            with torch.no_grad():
                told(f"{kind}: shared alone", lambda: c.colours(None), seconds=took)
                told(f"{kind}: by rows, not quantised", lambda: c.colours(z), 4 * z.numel())
                for step in STEPS:
                    q = (z / step).round()
                    told(f"{kind}: by rows, step {step}", lambda: c.colours(q * step), bytes_of(q), zero=round(float((q == 0).float().mean()), 3))
            for lr in (0.003, 0.01) if steps else ():
                t0 = time.time()
                moved = by_pictures(c, z, train, taught, steps, lr, lost)
                torch.cuda.synchronize()
                took = round(time.time() - t0, 1)
                with torch.no_grad():
                    told(f"{kind}: by pictures (lr {lr}), not quantised", lambda: c.colours(moved), 4 * moved.numel(), seconds=took)
                    for step in STEPS:
                        q = (moved / step).round()
                        told(f"{kind}: by pictures (lr {lr}), step {step}", lambda: c.colours(q * step), bytes_of(q), zero=round(float((q == 0).float().mean()), 3))
            del c, z
            torch.cuda.empty_cache()
        del s
        torch.cuda.empty_cache()
        print(f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
