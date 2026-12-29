"""The look of e103_refit.py gone on (exploratory, dev only): how far does a last layer go that the encoder solves on its own renderings and sends, and what does it take?

    e103_refit2.py <checkpoint of the restorer> <rates: 0.0016,0.0004> <dev's scenes, by size: 0,3> <variant> [<variant> ...]

A variant: <kind>[:key=value ...], kind = none (the row's decoded numbers alone), own, dict, near, deep (gsclab.fcgs_restorer), scene (no shared network: a small network of the scene's own, taught by the
same renderings; `width`, all its numbers are sent). Keys:
    read=last|both      the features: what the last layer reads (256), or what the last two read (512 + 256)
    by=plain|area       the rows by which the features' axes are found: each alike, or by opacity^2 x the area of the two longer axes (the decoder knows both)
    lr=0.003 steps=300 views=1 (a step) begin=rows|zero
    q=0.02              the integers' step while it learns: from the middle on the pictures are drawn with rounded numbers, the slope passes through (0: none)
Prints per variant the pictures' error over the test views (% of the decoder's own gone or come), PSNR's gain and the bytes, at several steps of the integers.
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

STEPS = (0.01, 0.02, 0.03, 0.05, 0.1)
AT_ONCE = 1 << 17
LEAST = 1e-4                                         # (the first run, 12-29 06:54: 1e-6. Axes of which rounding is all that is left are not stretched any more)


@torch.no_grad()
def features(s, net, like, read: str):
    """[N, F] (fp16) what the change of the last layer reads, a 1 behind; [N, 48] (fp16) the shared network's correction."""
    n, device = len(s.pos), s.pos.device
    if net is None:
        x = (torch.cat([s.dec.float(), s.geo], 1) - like.mean[s.rate]) / like.std[s.rate]
        return torch.cat([x, torch.ones(n, 1, device=device)], 1).half(), torch.zeros(n, 48, dtype=torch.half, device=device)
    kept, h, first = [], None, torch.empty(n, 48, dtype=torch.half, device=device)
    layers = [net.last[-1]] if read == "last" else [net.last[2], net.last[-1]]                                 # (the linear layers behind the 512 and the 256)
    hooks = [m.register_forward_pre_hook(lambda m, a: kept.append(a[0])) for m in layers]
    for i in torch.arange(n, device=device).split(RS.pieces(net)):
        with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
            first[i] = s.corrected(net, i)[:, :48].half()
        x = torch.cat(kept, 1).half()
        kept.clear()
        h = torch.empty(n, x.shape[1] + 1, dtype=torch.half, device=device) if h is None else h
        h[i, :-1], h[i, -1] = x, 1.0
    for hook in hooks:
        hook.remove()
    return h, first


class Change:
    """D = turn · Z · unit a path: Z [2, F, 48] in the features' own axes in this scene, every coordinate in units of the output's error."""

    def __init__(self, s, h, first, like, by: str):
        self.s, self.first, F = s, first, h.shape[1]
        self.unit, self.step = like.error[s.rate], float(like.step[s.rate])
        self.paths = [s.fea.nonzero()[:, 0], (~s.fea).nonzero()[:, 0]]
        self.h = [h[rows] for rows in self.paths]
        self.turn = torch.zeros(2, F, F, device=h.device)
        longest = s.geo[:, 1:4].float().sort(1).values
        area = torch.sigmoid(s.geo[:, 0].float()).pow(2) * torch.exp(longest[:, 1] + longest[:, 2]) if by == "area" else torch.ones(len(s.pos), device=h.device)
        for p, (x, rows) in enumerate(zip(self.h, self.paths)):
            if len(x):
                w = area[rows] / area[rows].sum()
                g = sum((x[i: i + AT_ONCE].double() * w[i: i + AT_ONCE, None]).T @ x[i: i + AT_ONCE].double() for i in range(0, len(x), AT_ONCE))
                size, axes = torch.linalg.eigh(g)
                self.turn[p] = (axes / size.clamp_min(LEAST * size[-1]).sqrt()).flip(1).float()

    def solve(self, ridge: float) -> torch.Tensor:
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
    def colours(self, z) -> torch.Tensor:
        out = self.first.float()
        for p, rows in enumerate(self.paths if z is not None else ()):
            d = self.turn[p] @ z[p] * self.unit[p]
            for i in range(0, len(rows), AT_ONCE):
                j = rows[i: i + AT_ONCE]
                now = out[j] + self.h[p][i: i + AT_ONCE].float() @ d
                out[j] = now if p == 0 else now.clamp(-0.5 * self.step, 0.5 * self.step)
        return out.add_(self.s.dec)

    @torch.no_grad()
    def slope(self, z, by_colour) -> list:
        return [torch.stack([self.turn[p].T @ sum((self.h[p][i: i + AT_ONCE].float().T @ by_colour[rows[i: i + AT_ONCE]] for i in range(0, len(rows), AT_ONCE)), torch.zeros_like(z[p])) * self.unit[p]
                             for p, rows in enumerate(self.paths)])]


class Own(nn.Module):
    """A small network of the scene's own from the row's decoded numbers to its correction, both paths' outputs side by side."""

    def __init__(self, s, like, width: int):
        super().__init__()
        self.s, self.unit, self.step = s, like.error[s.rate], float(like.step[s.rate])
        self.x = torch.cat([(torch.cat([s.dec.float(), s.geo], 1) - like.mean[s.rate]) / like.std[s.rate], s.fea[:, None].float()], 1).half()
        torch.manual_seed(0)
        self.net = nn.Sequential(nn.Linear(57, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, 96)).to(s.pos.device)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def some(self, i, net=None):
        s, o = self.s, (net or self.net)(self.x[i].float())
        return torch.where(s.fea[i][:, None], o[:, :48] * self.unit[0], (o[:, 48:] * self.unit[1]).clamp(-0.5 * self.step, 0.5 * self.step))

    @torch.no_grad()
    def colours(self, z=None) -> torch.Tensor:
        return self.s.dec.float() + torch.cat([self.some(slice(a, a + AT_ONCE)) for a in range(0, len(self.x), AT_ONCE)])

    def slope(self, z, by_colour) -> list:
        ps = list(self.net.parameters())
        got = [torch.zeros_like(p) for p in ps]
        for a in range(0, len(self.x), AT_ONCE):
            i = slice(a, a + AT_ONCE)
            for g, v in zip(got, torch.autograd.grad((self.some(i) * by_colour[i]).sum(), ps)):
                g += v
        return got


def learn(c, ps: list, z, views, want, base: float, steps: int, lr: float, each: int, q: float) -> None:
    """The numbers `ps` moved along the slope of the training views' pictures against the uncompressed scene's, `each` views a step. q: from the middle on drawn with the numbers rounded to it."""
    s = c.s
    opt = torch.optim.Adam(ps, lr=lr)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps * each // len(views)))]).tolist()
    for k in range(steps):
        with torch.no_grad():
            at = (z / q).round() * q if q and 2 * k >= steps else z
        now = c.colours(at).requires_grad_(True)
        error = sum((RS.draw(s.pos, s.geo, views[v], now).clamp(0, 1) - want[v].to("cuda").float() / 255).pow(2).mean() for v in order[k * each: (k + 1) * each]) / each
        for p, g in zip(ps, c.slope(at, torch.autograd.grad(error / base, now)[0])):
            p.grad = g
        opt.step()
        plan.step()


def bytes_of(q: torch.Tensor) -> float:
    """What the integers cost: eight axes at a time (a matrix's rows), the constant colours' numbers and the others apart, under a two-sided geometric whose mean size is sent (a byte)."""
    q = q.reshape(-1, *q.shape[-2:]) if q.dim() > 1 else q[None, None]
    q = nn.functional.pad(q.abs().double(), (0, 0, 0, -q.shape[1] % 8))
    bits = 0.0
    for part in ((q[..., :3], q[..., 3:48], q[..., 48:]) if q.shape[2] in (48, 56) else (q,)):
        if not part.shape[2]:
            continue
        total = part.reshape(len(q), -1, 8 * part.shape[2]).sum(2)
        m, n = total / (8 * part.shape[2]), 8 * part.shape[2]
        t = ((1 + m * m).sqrt() - 1) / m.clamp_min(1e-30)
        cost = torch.where(m > 0, -n * torch.log2((1 - t) / (1 + t)) - total * torch.log2(t.clamp_min(1e-300)), 0.0)
        bits += float((cost + 8).sum())
    return bits / 8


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
        train = RS.spread(fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), "train"), 32)
        vs = views_of(ply)
        vs = vs[:: max(1, -(-len(vs) // 12))]
        want = None
        for lam in rates:
            s = RS.Decoded(models[lam], run, state["rates"].index(lam), xyz, fea, 2)
            s.count(train, torch.Generator("cuda").manual_seed(0))
            if want is None:
                want, taught = (fr.pictures(s.pos, s.own_geo, v, s.own.float()) for v in (vs, train))
            base, lost = RS.judged(s, {"": lambda: s.dec.float()}, vs, want=want)[""], RS.decoder_error(s, train[::4])

            def told(what: str, colours, size: float = 0.0, **more):
                got = RS.judged(s, {"x": colours}, vs, want=want)["x"]
                print(json.dumps({"what": what, "error": round(100 * (got["error"] / base["error"] - 1), 2), "psnr": round(got["psnr"] - base["psnr"], 4), "kB": round(size / 1000, 2), **more}), flush=True)

            print(json.dumps({"scene": scene_id(ply)[:12], "rate": lam, "gaussians": len(xyz), "psnr": round(base["psnr"], 3)}), flush=True)
            told("the true colours", lambda: s.own.float())
            kept = {}
            for v in variants:
                kind, *words = v.split(":")
                w = {"read": "last", "by": "plain", "lr": "0.003", "steps": "300", "views": "1", "begin": "rows", "q": "0", "width": "32", **dict(x.split("=") for x in words)}
                like = RS.made(state, "near" if kind in ("none", "scene") else kind)
                t0, q = time.time(), float(w["q"])
                if kind == "scene":
                    c = Own(s, like, int(w["width"]))
                    z, ps = None, list(c.net.parameters())
                else:
                    if kept.get("of") != (kind, w["read"]):
                        kept = {}
                        torch.cuda.empty_cache()
                        kept = {"of": (kind, w["read"]), "h": features(s, None if kind == "none" else like, like, w["read"])}
                    c = Change(s, *kept["h"], like, w["by"])
                    z = c.solve(1e-3) if w["begin"] == "rows" else torch.zeros(2, c.turn.shape[1], 48, device="cuda")
                    ps = [z]
                    if v == variants[0] or not any(u.startswith(kind + ":") or u == kind for u in variants[: variants.index(v)]):
                        told(f"{kind}: shared alone", lambda: c.colours(None))
                learn(c, ps, z, train, taught, lost, int(w["steps"]), float(w["lr"]), int(w["views"]), q)
                torch.cuda.synchronize()
                took = round(time.time() - t0, 1)
                numbers = sum(p.numel() for p in ps)
                told(f"{v}: not quantised", lambda: c.colours(z), 4 * numbers, seconds=took)
                for step in STEPS if not q else (q,):
                    if kind == "scene":
                        with torch.no_grad():
                            keep = [p.clone() for p in ps]
                            size = 0.0
                            for p in ps:                                # (a step for each matrix, by the spread of its numbers)
                                d = step * 4 * p.std() + 1e-12
                                n = (p / d).round()
                                size += bytes_of(n) + 2
                                p.copy_(n * d)
                            told(f"{v}: step {step}", lambda: c.colours(), size)
                            for p, old in zip(ps, keep):
                                p.copy_(old)
                    else:
                        n = (z / step).round()
                        told(f"{v}: step {step}", lambda: c.colours(n * step), bytes_of(n), zero=round(float((n == 0).float().mean()), 3))
                del c
            kept = {}
            del s
            torch.cuda.empty_cache()
        print(f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
