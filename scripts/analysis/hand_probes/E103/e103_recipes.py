"""A look before E103 (exploratory): which recipe teaches the restoring network what holds on scenes that it has never seen? Several recipes learn side by side from one stream of scenes, by the rows' own
errors as gsclab.fcgs_restorer.train's first phase does; some training scenes are left out of the stream, and every 250 steps the rows' errors on these are read: the networks take half of the error off
the rows of the scenes that they are being taught on, and a tenth off the pictures of new ones.

    e103_recipes.py <out folder> <recipes> <steps> [key=value ...]

A recipe is a kind of gsclab.fcgs_restorer (near, own, dict, deep, random) with words behind it:
    w128      the network's width
    sub       of a row's neighbours only a part is shown, drawn anew at every step (8 to all 32 of a set; the others are shown twice)
    tame      a row's error weighs by the root of what the row counts, not by all of it (the hundredth of the rows that count most hold two thirds of the weight)
    wd0.1     weight decay
    lr3e-4    rate of learning
    fit       every scene has a last layer of its own (a change D of the shared one, solved in closed form from the scene's rows as the encoder would, and again every some steps), and the network
              learns from the errors with and without it: features that serve a last layer fitted to the scene
Read for each: the shared network's error on the scenes left out, and the error with a last layer solved on one half of such a scene's rows and read on the other half.

Keys: held=12 mixed=12 visit=16 draws=50000 vary=none|mirror|all checked=12 most_million=0.75 rows=3072 seed=0 dev=6 (dev's smallest scenes, pictures at the end; 0: none) units=<file>
"""
import copy
import dataclasses
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_train import scene_id, splits

RIDGE = 1e-2                                                            # of the closed form, in units of the features' mean square


class Recipe:
    def __init__(self, name: str, units: dict, steps: int, seed: int):
        kind, *words = name.split("+")
        self.name, self.words = name, set(words)
        get = lambda k, d: next((float(m[1]) for m in (re.fullmatch(k + r"([0-9.e-]+)", w) for w in words) if m), d)                  # noqa: E731
        torch.manual_seed(seed)
        self.net = RS.Restorer(units, kind, int(get("w", 256))).cuda()
        self.mean = copy.deepcopy(self.net).eval()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=get("lr", 1e-3), weight_decay=get("wd", 1e-3))
        self.plan = torch.optim.lr_scheduler.OneCycleLR(self.opt, get("lr", 1e-3), total_steps=steps, pct_start=0.05)

    def shown(self, s, i, thin: bool):
        got = s.shown(self.net, i)
        if not (thin and self.net.sets):
            return got
        n, K = len(i), RS.K
        many = torch.randint(8, K + 1, (n, self.net.sets, 1), device=i.device)
        order = torch.rand(n, self.net.sets, K, device=i.device).argsort(-1)                                  # (the first `many` of a drawn order, again and again)
        pick = order.gather(2, torch.arange(K, device=i.device).expand(n, self.net.sets, K) % many) + K * torch.arange(self.net.sets, device=i.device)[:, None]
        pick = pick.flatten(1)
        own, fea, rate, dec, other, off = got
        return own, fea, rate, dec.gather(1, pick[..., None].expand(-1, -1, 56)), other.gather(1, pick), off.gather(1, pick[..., None].expand(-1, -1, 3))


def run_with_features(net, args):
    """The corrections, and what the last layer has read (with a 1 behind)."""
    kept = []
    hook = net.last[-1].register_forward_pre_hook(lambda m, a: kept.append(a[0]))
    out = net(*args)
    hook.remove()
    return out, torch.cat([kept[0].float(), torch.ones(len(out), 1, device=out.device)], 1)


def solve(h, fea, left, w):
    """[2, F, 48]: a path's least squares (left: what is missing, in units of the path's error)."""
    out = []
    for here in (fea, ~fea):
        r = (w * here).sqrt()[:, None].double()                         # (the other path's rows count 0: no question to the card how many there are)
        x, y = h.double() * r, left.double() * r
        a = x.T @ x
        a = a + (RIDGE * a.diagonal().mean() + 1e-12) * torch.eye(len(a), device=a.device, dtype=a.dtype)
        out.append(torch.cholesky_solve(x.T @ y, torch.linalg.cholesky_ex(a).L).float())
    return torch.stack(out)


def changed(net, more, h, fea, D, rate):
    """The shared correction and the scene's own change of it (D [2, F, 48], or one per row's scene [n, 2, F, 48] as (table, which))."""
    unit, step = net.error[rate], net.step[rate][:, None]
    if isinstance(D, tuple):
        table, which = D
        a, b = (torch.stack([h[which == k] @ table[k, p] for k in range(len(table))]).flatten(0, 1) for p in (0, 1))                    # (the rows stand scene by scene, as many of each)
    else:
        a, b = h @ D[0], h @ D[1]
    return torch.where(fea[:, None], more + a * unit[:, 0], (more + b * unit[:, 1]).clamp(-0.5 * step, 0.5 * step))


@torch.no_grad()
def solved(net, s, i):
    """The last layer that the encoder would send for the scene s, from its rows i."""
    parts = []
    for j in i.split(RS.pieces(net)):
        with torch.autocast("cuda", torch.float16):
            more, h = run_with_features(net, s.shown(net, j))
        w = s.counts[j].sum(1).sqrt()                                   # (the rows are drawn by the other root)
        parts.append((h, s.fea[j], (s.own[j].float() - s.dec[j].float() - more) / torch.where(s.fea[j][:, None], net.error[s.rate, 0], net.error[s.rate, 1]), w))
    return solve(*(torch.cat(v) for v in zip(*parts)))


@torch.no_grad()
def on_rows(net, s, i, D=None):
    """The rows' error with the network (and D) over the decoder's own."""
    base = got = 0
    for j in i.split(RS.pieces(net)):
        with torch.autocast("cuda", torch.float16):
            more, h = run_with_features(net, s.shown(net, j))
        if D is not None:
            more = changed(net, more, h, s.fea[j], D, torch.full((len(j),), s.rate, device=j.device))
        v = s.views(j)
        got, base = got + RS.seen_errors(*v, more).sum(), base + RS.seen_errors(*v, torch.zeros_like(more)).sum()
    return got / base


def tamed(views):
    """The views' weights of every row brought to a sum of 1 (RS.Decoded.views has them at the root of what the row counts)."""
    y, w, dec, true = views
    return y, w / w.sum(1, keepdim=True).clamp_min(1e-15), dec, true


def varied(xyz, fea, vs, rng, how: str):
    if how == "none":
        return xyz, fea, vs
    if how == "all":
        return RS.varied(xyz, fea, vs, rng)

    class Quiet:                                                        # (RS.varied's draws: the axes, no exchange of the colours, no gains)
        integers, permutation = rng.integers, rng.permutation
        random, normal = staticmethod(lambda: 1.0), staticmethod(lambda m, s, n=None: 0.0 if n is None else np.zeros(n))

    return RS.varied(xyz, fea, vs, Quiet)


def main():
    out, names, steps, opts = Path(sys.argv[1]), sys.argv[2].split(","), int(sys.argv[3]), dict(a.split("=", 1) for a in sys.argv[4:])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "not_now").exists():                                      # (left out of a chain that is already running)
        return
    num = lambda k, d: type(d)(opts.get(k, d))                          # noqa: E731
    held_, mixed, visit, draws, rows, seed = num("held", 12), num("mixed", 12), num("visit", 16), num("draws", 50000), num("rows", 3072), num("seed", 0)
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    units = torch.load(opts.get("units", "outputs/E103/units_small.pt"), map_location="cpu", weights_only=True)
    models, run = [fb.codec(lam) for lam in units["rates"]], program("cuda")
    plys = RS.smaller(splits()["train"], num("most_million", 0.75))
    apart = plys[:: max(1, len(plys) // max(1, num("checked", 12)))][: num("checked", 12)]
    plys = [p for p in plys if p not in apart]
    recipes = [Recipe(n, units, steps, seed) for n in names]
    sets = max(r.net.sets for r in recipes)
    rng, gen, changes = np.random.default_rng([103, seed]), torch.Generator("cuda").manual_seed(seed), np.random.default_rng([104, seed])
    print(json.dumps({"scenes": len(plys), "left out": len(apart), "recipes": {r.name: sum(p.numel() for p in r.net.parameters()) for r in recipes}, "opts": opts}), flush=True)

    def excerpt(got, rate, many, vary):
        _, xyz, fea, vs = got
        xyz, fea, vs = varied(xyz, fea, vs, changes, vary)
        torch.cuda.empty_cache()
        s = RS.Decoded(models[rate], run, rate, xyz, fea, sets)
        s.count(RS.spread(vs, 16, float(rng.random())), gen)
        with torch.no_grad():                                           # (the drawn rows' mean loss without a correction, where a row weighs by the root)
            tame = torch.cat([RS.seen_errors(*tamed(s.views(j)), torch.zeros(len(j), 48, device="cuda")) for j in s.drawn(1 << 15).split(8192)]).mean() + 1e-12
        s = s.excerpt(many)
        s.tame = tame
        return s

    checked = [excerpt(RS.Coming.read(p), k % len(models), 12000, "none") for k, p in enumerate(apart)]
    held, turns, seen, t0, waited = [], [], [], time.time(), 0.0
    coming = RS.Coming(plys, rng, -(-steps // visit) + held_)
    fits = {}                                                           # {(recipe, scene's id()): D}

    def check(step):
        got = {r.name: [] for r in recipes}
        for s in checked:
            a, b = s.turn[: len(s.turn) // 2], s.turn[len(s.turn) // 2:]                                  # (rows as they were drawn: by the root of what they count)
            for r in recipes:
                got[r.name].append([on_rows(r.mean, s, b), on_rows(r.mean, s, b, solved(r.mean, s, a))])
        rec = {"step": step, "seconds": round(time.time() - t0), "for scenes": round(waited)}
        for n, v in got.items():
            v = 100 * (torch.tensor([[float(x) for x in p] for p in v]) - 1)
            rec[n] = {"shared": round(v[:, 0].mean().item(), 2), "refit": round(v[:, 1].mean().item(), 2)}
        if seen:
            rec["taught"] = {n: round(100 * (torch.stack([g[n] for g in seen]).mean().item() / torch.stack([g["decoded"] for g in seen]).mean().item() - 1), 2) for n in names}
            seen.clear()
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec) + f" peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)

    (out / "metrics.jsonl").write_text("")
    for k in range(steps):
        t1 = time.time()
        while len(held) < held_ or (k % visit == 0 and k and not held[-1]["came"] == k):
            if len(held) >= held_:
                old = held.pop(0)
                fits = {key: v for key, v in fits.items() if key[1] != id(old["scene"])}
                del old
            turns = turns or list(rng.permutation(len(models)))
            held.append({"scene": excerpt(coming.take(), int(turns.pop()), draws, opts.get("vary", "none")), "came": k})
        waited += time.time() - t1
        scenes = [held[j]["scene"] for j in rng.permutation(held_)[:mixed]]
        drawn = [(s, s.drawn(rows // len(scenes))) for s in scenes]
        with torch.no_grad():
            views = [torch.cat(v) for v in zip(*(s.views(i) for s, i in drawn))]
            unit = torch.cat([s.size.expand(len(i)) for s, i in drawn])
            soft, soft_unit = tamed(views), torch.cat([s.tame.expand(len(i)) for s, i in drawn])
            got = {"decoded": (RS.seen_errors(*views, torch.zeros_like(views[2])) / unit).mean()}
        for r in recipes:
            if "fit" in r.words:                                        # (the scenes' own last layers: solved when they come, then one a step in turn)
                for s in [s for s in scenes if (r.name, id(s)) not in fits] + [held[k % held_]["scene"]]:
                    fits[r.name, id(s)] = solved(r.net, s, s.drawn(4096))
            r.opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                more, h = run_with_features(r.net, [torch.cat(v) for v in zip(*(r.shown(s, i, "sub" in r.words) for s, i in drawn))])
            error = (RS.seen_errors(*views, more) / unit).mean()
            loss = error if "tame" not in r.words else (RS.seen_errors(*soft, more) / soft_unit).mean()
            if "fit" in r.words:
                n = rows // len(scenes)
                table = torch.stack([fits[r.name, id(s)] for s in scenes])
                fea, rate = torch.cat([s.fea[i] for s, i in drawn]), torch.cat([torch.full((n,), s.rate, device="cuda") for s in scenes])
                x = h.view(len(scenes), n, -1)
                a, b = ((x @ table[:, p]).flatten(0, 1) for p in (0, 1))
                u, step = r.net.error[rate], r.net.step[rate][:, None]
                fitted = torch.where(fea[:, None], more + a * u[:, 0], (more + b * u[:, 1]).clamp(-0.5 * step, 0.5 * step))
                loss = loss + (RS.seen_errors(*views, fitted) / unit).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(r.net.parameters(), 1.0)
            r.opt.step()
            r.plan.step()
            got[r.name] = error.detach()
            with torch.no_grad():
                f = min(0.998, (1 + k) / (10 + k))
                torch._foreach_lerp_(list(r.mean.parameters()), list(r.net.parameters()), 1 - f)
        seen.append(got)
        if (k + 1) % 250 == 0:
            check(k + 1)
    coming.close()
    held.clear()
    fits.clear()
    torch.save({"nets": {r.name: {n: v.cpu() for n, v in r.mean.state_dict().items()} for r in recipes}, "rates": units["rates"], "opts": opts}, out / "checkpoint.pt")
    many = num("dev", 6)
    if many:
        checked.clear()
        torch.cuda.empty_cache()
        dev = sorted(splits()["dev"], key=lambda p: p.stat().st_size)[:many]
        t1 = time.time()
        got = RS.on_dev({r.name: r.mean for r in recipes}, models, run, dev, 12)
        rec = {r.name: {str(lam): [round(v, 4) for v in RS.mean_of(got[k], r.name)] for k, lam in enumerate(units["rates"])} for r in recipes}
        (out / "dev.json").write_text(json.dumps({"mean": rec, "scenes": {str(lam): got[k] for k, lam in enumerate(units["rates"])}}, indent=1))
        print(json.dumps({"dev, pictures": rec, "seconds": round(time.time() - t1)}), flush=True)


if __name__ == "__main__":
    main()
