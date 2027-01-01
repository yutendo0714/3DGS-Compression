"""Another walk to the sent layer's solution: paces by the curvature itself instead of Adam's by the size of the slopes seen so far. The picture is linear in the colours, so the solution is that of least
squares, and Adam, whose every step is about as long whatever is left to go, needs many steps to come near and wanders where nothing pulls. The curvature is there for the asking: the slope for noise in the
place of the pictures' error has the Gauss-Newton matrix as its second moment (what gsclab.fcgs_sent_layer measures for the rounding on the last round), and the mean square of its entries along any axes is
that matrix's diagonal there. So: over the first rounds of the views the noise's slopes are taken beside the true ones; their moments over the features (a path) and over the numbers (a matrix and path)
give the axes, their squares along these the curvature; a step is the running mean of the slopes over (curvature + damping). Everything else (views' order, targets, rounding, what is printed) is that of
hand_probes/E103/e103_table.py, whose arguments this takes, and of its own by the words

    walk=newton  eta=<share of the way to the minimum a step goes, default 0.1>  damp=<of a matrix's middle curvature, default 0.01>  rounds=<of the views that measure it, default 1>
    most=<longest move of a number a step, default 0.02>  sight=<power of a matrix's share of the views in its pace, default 1>  hold=<steps before the first move, default 16>  mean=<Adam's b1, default 0.9>

    walk=adam  mean=<b1, default 0.9>  square=<b2, default 0.999>  flat=<share of the steps at the full pace, default 0>: the module's own walk with other memories
    walk=adam  saga=<the most of a view's last slope that is taken out of its new one, default 0>  from=<after so many rounds of the views, default 0>
    walk=adam  tilt=<how much shorter steps are along axes of a large curvature, default 0>  low=, high=<the pace's factor is held between these, default 0.05 and 1>
    walk=kfac  eta= damp= rounds= hold= mean= most=<largest rms of a matrix's move>: `solve_whole`
    walk=adam  keep=<share of the means of the error's tiles that is sent back at first, default 1>  tile=<pixels a side, default 16>  open=<from this share of the steps on all of it, default 1>  bend=<how late it opens: 1 - (share of the walk / open)^bend of the way is left, default 1>
    walk=adam  ramp=<wavelength in pixels>  power=<default 1>  keep=<floor>: instead of tiles a smooth filter, every wave of the error times (its frequency x ramp)^power, held between keep and 1
    walk=adam  rise=<share of the steps in which the pace rises, default 0.1>
    walk=adam  decay=<every step takes pace x lr x decay of each number away (AdamW), default 0>  floor=<beside the root of an axis's own mean square, this share of its matrix's in Adam's denominator, default 0>
    walk=adam  hear=1: prints at three moments how strongly a step answers a picture's error, by its wavelength (`hear`)

(commas between the words of one walk, semicolons between walks: "walk=newton,eta=0.1,steps=1200;walk=adam,steps=1200").

Exploratory, dev only."""
import inspect, math, os, sys, textwrap
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import e103_table as look
from gsclab import fcgs_sent_layer as SL

HOW = {"eta": 0.1, "damp": 0.01, "rounds": 1.0, "most": 0.02, "sight": 1.0, "hold": 16.0, "mean": 0.9, "square": 0.999, "flat": 0.0, "saga": 0.0, "from": 0.0, "tilt": 0.0, "low": 0.05, "high": 1.0, "keep": 1.0, "tile": 16.0, "open": 1.0, "ramp": 0.0, "power": 1.0, "hear": 0.0, "bend": 1.0, "decay": 0.0, "floor": 0.0, "rise": 0.1}
TRACE = []                                                              # (the mean squared error of every step's picture before the step)
AT = [0.0]                                                              # (how far the walk is, 0 to 1)


def filtered(off: torch.Tensor) -> torch.Tensor:
    """What is sent back of a picture's error [3, H, W]: all of it but the means of its squares of `tile` pixels a side, of which only a share stays, `keep` at the walk's beginning and all from its share `open`
    on. A box's numbers move all of its rows together, so an even error of a region pulls at thousands of them at once and every step goes too far with it (tomography's ramp filter is there for the same)."""
    TRACE.append(off.pow(2).mean())
    left = max(0.0, 1 - (AT[0] / HOW["open"]) ** HOW["bend"])
    share = HOW["keep"] ** left
    if share == 1:
        return off
    if HOW["ramp"]:
        H, W = off.shape[1:]
        fy, fx = torch.fft.fftfreq(H, device=off.device)[:, None], torch.fft.rfftfreq(W, device=off.device)[None]
        way = ((fx * fx + fy * fy).sqrt() * HOW["ramp"]).pow(HOW["power"]).clamp(HOW["keep"], 1.0) ** left
        return torch.fft.irfft2(torch.fft.rfft2(off) * way, s=(H, W))
    a = int(HOW["tile"])
    H, W = off.shape[1:]
    full = torch.nn.functional.pad(off[None], (0, -W % a, 0, -H % a), mode="replicate")
    mean = torch.nn.functional.avg_pool2d(full, a).repeat_interleave(a, 2).repeat_interleave(a, 3)[0, :, :H, :W]
    return off - (1 - share) * mean


def slope_of():
    """gsclab.fcgs_layer_step.slope with `filtered` between the picture and what it sends back."""
    from gsclab import fcgs_layer_step as LS

    def slope(layer, z, eye, want, seen, scale):
        return LS.slope(layer, z, eye, want, seen, scale, filtered if HOW["keep"] < 1 and AT[0] < HOW["open"] else None)

    return slope


HEARD = {}                                                              # (step: what `hear` found)


def hear(self, z, axes, v, eyes, kept, base, k: int, steps: int) -> None:
    """How strongly a step answers an error of the picture, wave by wave: noise n in the error's place goes back to the numbers, is paced as Adam paces it now (without its memory) and is shown again, r. For waves of
    a frequency f the mean of conj(n) r over that of |n|^2 is the share by which one step of pace 1 would lower such an error in this view: where it is large steps go too far, where it is small they hardly do anything.
    The filter that evens it out is its inverse. (Printed by octaves of the wavelength, a mean over some views.)"""
    if not k:
        del TRACE[:-1]
    if k == steps - 1 and TRACE:
        from gsclab.fcgs_restorer import FLOOR

        each = torch.stack(TRACE[: steps]) / (base - FLOOR)
        at = [0, *(int(steps * a) for a in (0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1))]
        print("  the pictures' error on the way (% of what it is with nothing sent; means between these steps): " + ", ".join(f"-{b}: {100 * float(each[a: b].mean()):.0f}" for a, b in zip(at, at[1:])), flush=True)
    if k in (0, 1, 50, steps - 1):
        print(f"  step {k}: {torch.cuda.memory_allocated() / 2 ** 30:.2f} GiB held now, {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} at most, {torch.cuda.memory_reserved() / 2 ** 30:.2f} reserved", flush=True)
    if not HOW["hear"] or k not in [int(steps * a) for a in (0.1, 0.3, 0.6)]:
        return
    from gsclab import fcgs_layer_step as LS

    up, down, was, now, gen = {}, {}, {}, {}, torch.Generator(z.device).manual_seed(k)
    names = list(kept)
    for j in names[:: max(1, len(names) // 8)][:8]:
        want, seen = SL.unpacked(kept[j][0]), kept[j][1]
        got = []

        def show(off):
            got.append(off.clone())
            return off * 0

        noise = torch.randn(want.shape, generator=gen, device=z.device)
        by = LS.slope(self, z, eyes[j], want, seen, 2 / (want.numel() * base), show, noise)[3]
        way = axes.back(axes.there(by) / ((v / (1 - HOW["square"] ** (k + 1))).sqrt() + 1e-12))
        far = 2e-3 / float(way.pow(2).mean().sqrt())
        LS.slope(self, z + far * way, eyes[j], want, seen, 2 / (want.numel() * base), show)
        LS.slope(self, 0 * z, eyes[j], want, seen, 2 / (want.numel() * base), show)
        N, R = torch.fft.rfft2(noise), torch.fft.rfft2((got[1] - got[0]) / far)
        H, W = want.shape[1:]
        f = (torch.fft.fftfreq(H, device=z.device)[:, None] ** 2 + torch.fft.rfftfreq(W, device=z.device)[None] ** 2).sqrt()
        for o in range(1, 11):
            on = (f > 2.0 ** -(o + 0.5)) & (f <= 2.0 ** -(o - 0.5))
            up[o] = up.get(o, 0) + float((N.conj() * R).real[:, on].mean())
            down[o] = down.get(o, 0) + float(N.abs().pow(2)[:, on].mean())
            was[o], now[o] = (a.get(o, 0) + float(torch.fft.rfft2(got[i])[:, on].abs().pow(2).sum()) for a, i in ((was, 2), (now, 0)))
    HEARD[k] = {2 ** o: up[o] / down[o] for o in up}
    print(f"  step {k}: a step's answer by wavelength (pixels: share per pace of 1): " + ", ".join(f"{w}: {h:.3g}" for w, h in HEARD[k].items()), flush=True)
    whole = sum(was.values())
    print("    the error's shares by wavelength with nothing sent -> now (% of the first's whole): " + ", ".join(f"{2 ** o}: {100 * was[o] / whole:.1f} -> {100 * now[o] / whole:.2f}" for o in was), flush=True)


def tilted(v: torch.Tensor):
    """What an axis's pace is multiplied by: (its slopes' mean square / the geometric mean of the matrix's) ^ -tilt, held between `low` and `high`. The slopes' squares go with the curvature, so Adam, whose steps
    are as long on every axis, goes too far where the pictures are most sensitive, and trembles there; a tilt of 1/2 would be Newton's pace."""
    if HOW["floor"]:                                                    # (Adam's denominator is sqrt(v) alone; here with a share of the matrix's root mean square beside it)
        return v.sqrt() / (v.sqrt() + HOW["floor"] * v.mean((2, 3), keepdim=True).sqrt() + 1e-30)
    if not HOW["tilt"]:
        return 1.0
    way = v.clamp_min(1e-30).log()
    return ((way - way.mean((2, 3), keepdim=True)) * -HOW["tilt"]).exp().clamp(HOW["low"], HOW["high"])


class Cut:
    """What a view's slope is known to have of its own is taken out of it (SAGA, arXiv 1407.0202, with the coefficient that leaves the least variance): the boxes' slopes [boxes, 2, F, 56] of every view at its
    last visit are kept (bfloat16), and with them their mean over all views; a new slope g of a view whose last one was `old` becomes g - a (old - mean). On the mean over the views nothing changes; what does
    is the noise: at the solution the views' slopes are not 0, only their sum is. a: a box and path, the running <g - mean, old - mean> / <old - mean, old - mean>, at most `saga`."""

    def __init__(self):
        self.table, self.up, self.down, self.last = {}, None, None, None

    def __call__(self, g: torch.Tensor, j: int, k: int, n: int) -> torch.Tensor:
        if not HOW["saga"]:
            return g
        many = len(g) > 1
        new = g[many:]
        if k == 0:
            self.table, self.mean = {}, torch.zeros_like(new)
            self.up, self.down = (torch.zeros(len(new), 2, 1, 1, device=g.device) for _ in range(2))
        out, old = new, self.table.get(j)
        if old is not None:
            old = old.float()
            off, was = new - self.mean, old - self.mean
            for a, b in ((self.up, (off * was).sum((2, 3), keepdim=True)), (self.down, was.pow(2).sum((2, 3), keepdim=True))):
                a.lerp_(b, 0.05)
            self.a = (self.up / self.down.clamp_min(1e-30)).clamp(0, HOW["saga"])
            if k >= HOW["from"] * n:
                out = new - self.a * was
            if k % 400 == 399:
                print(f"  step {k + 1}: a {float(self.a.mean()):.3f}; the slopes' own squares {float(off.pow(2).sum()):.3e}, after the cut {float((out - self.mean).pow(2).sum()):.3e}, the mean's {float(self.mean.pow(2).sum()):.3e}", flush=True)
            self.mean += (new - old) / n
        else:
            self.mean += new / n
        self.table[j] = new.to(torch.bfloat16)
        return torch.cat([out.sum(0, keepdim=True), out]) if many else out


CUT = Cut()


def adam_of():
    """gsclab.fcgs_sent_layer's own walk with HOW's memories (`mean`, `square`: Adam's b1 and b2) and with a pace held for the share `flat` of the steps before it falls."""
    text = textwrap.dedent(inspect.getsource(SL.Layer.solve))
    for old, new in (("    from .fcgs_layer_step import slope\n", "    slope, rise = slope_of(), HOW['rise']\n"), ("g, lit, more = slope(", "AT[0] = k / steps\n        g, lit, more = slope("),
                     ("here = slope(self,", "AT[0] = 1.0\n            here = slope(self,"), ("(want.numel() * base))[0] - g\n", "(want.numel() * base))[0] - (g if HOW['keep'] == 1 else slope(self, z, eyes[j], want, seen, 2 / (want.numel() * base))[0])\n"),
                     ("m, g = axes.take(g, m)", "hear(self, z, axes, v, eyes, kept, base, k, steps)\n        g = CUT(g, j, k, len(views))\n        m, g = axes.take(g, m)"), ("axes.back((m /", "axes.back(tilted(v) * (m /"), ("m.lerp_(g, 0.1)", "m.lerp_(g, 1 - HOW['mean'])"), ("v.lerp_(g * g, 0.001)", "v.lerp_(g * g, 1 - HOW['square'])"), ("(1 - 0.9 ** (k + 1))", "(1 - HOW['mean'] ** (k + 1))"), ("(1 - 0.999 ** (k + 1))", "(1 - HOW['square'] ** (k + 1))"),
                     ("        z -= pace * lr * ", "        z *= 1 - pace * lr * HOW['decay']\n        z -= pace * lr * "),
                     ("(k + 1 - rise * steps) / ((1 - rise) * steps)", "(k + 1 - (rise + HOW['flat']) * steps) / ((1 - rise - HOW['flat']) * steps)")):
        assert text.count(old) == 1, (old, text.count(old))
        text = text.replace(old, new)
    space = dict(vars(SL), HOW=HOW, CUT=CUT, tilted=tilted, AT=AT, slope_of=slope_of, hear=hear)
    exec(compile(text.replace("from .", "from gsclab."), "e103_newton.adam_of", "exec"), space)
    return space["solve"]


def turned(a: torch.Tensor) -> torch.Tensor:
    return torch.linalg.eigh((a / a.diagonal(dim1=2, dim2=3).sum(-1).clamp_min(1e-30)[..., None, None]).double())[1].float()


def solve(self, views: list, steps: int, lr: float, base: float, z=None, rise: float = 0.1, own: float = 0.0) -> torch.Tensor:
    from gsclab.fcgs_layer_step import slope
    from gsclab.fcgs_way_back import Eye

    z, w, eyes, kept, room = self.none(), HOW, {}, {}, SL.KEPT
    dev, (cells, _, F, wide), b1 = z.device, z.shape, w["mean"]
    crowded, gen = torch.zeros(1, dtype=torch.bool, device=dev), torch.Generator(dev).manual_seed(0)
    m, h, count, prior = torch.zeros_like(z), torch.zeros_like(z), 0, None
    by_feature, by_number, met = torch.zeros(1, 2, F, F, device=dev), torch.zeros(cells, 2, wide, wide, device=dev), torch.zeros(cells, 2, 1, 1, device=dev)
    U, V = torch.eye(F, device=dev).expand(1, 2, F, F), torch.eye(wide, device=dev).expand(cells, 2, wide, wide)
    asked, ties = torch.zeros(cells, 2, wide, device=dev), torch.zeros(2 * self.many, F, F, device=dev)
    order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
    measured = int(w["rounds"] * len(views))
    for k, j in enumerate(order):
        if j not in eyes:
            eyes[j] = Eye(views[j], dev)
        want, seen = (SL.unpacked(kept[j][0]), kept[j][1]) if j in kept else self._shown(views[j])
        scale = 2 / (want.numel() * base)
        g, lit, more = slope(self, z, eyes[j], want, seen, scale)
        crowded |= more
        last = k >= steps - len(views)
        if k < measured or last:
            n = slope(self, z, eyes[j], want + torch.randint(0, 2, want.shape, generator=gen, device=dev).float() - 0.5, seen, scale)[0] - g
            if last:
                asked += n.pow(2).sum(2)
                here = n[self.many > 1:].flatten(0, 1)
                ties.baddbmm_(here, here.transpose(1, 2))
        if j not in kept and room > 0:
            seen = self._named(seen[0][lit])
            room -= 4 * (want[0].numel() + len(seen[0]))
            if room >= 0:
                kept[j] = SL.packed(want), seen
        if k < measured:
            by_feature += (n @ n.transpose(2, 3)).sum(0, keepdim=True)
            by_number += n.transpose(2, 3) @ n
            if k + 1 >= w["hold"] and (k + 1) % w["hold"] == 0 and math.log2((k + 1) / w["hold"]) % 1 == 0:
                m = U @ m @ V.transpose(2, 3)
                U, V = turned(by_feature), turned(by_number)
                m = U.transpose(2, 3) @ m @ V
                a, b = (U * (by_feature @ U)).sum(2), (V * (by_number @ V)).sum(2)
                prior, h, count = (a / a.sum(-1, keepdim=True))[..., None] * b[:, :, None] / (k + 1), torch.zeros_like(z), 0                # (as far as it is a product of the two)
            h += (U.transpose(2, 3) @ n @ V).pow(2)
            count += 1
        met += g.abs().amax((2, 3), keepdim=True) > 0
        m.lerp_(U.transpose(2, 3) @ g @ V, 1 - b1)
        if prior is None:
            continue
        curve = 4 / scale * (32 * prior + h) / (32 + count)                              # (the noise's variance is 1/4; the mean over all views, those that do not see a box among them)
        down = curve + w["damp"] * curve.flatten(2).median(2)[0][..., None, None] + 1e-30
        pace = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
        move = w["eta"] * pace * ((met + 1) / (k + 2)) ** w["sight"] * m / (1 - b1 ** (k + 1)) / down
        z -= U @ move.clamp_(-w["most"], w["most"]) @ V.transpose(2, 3)
        if (k + 1) % 400 == 0:
            print(f"  step {k + 1}: largest number {float(z.abs().max()):.2f}, rms {float(z.pow(2).mean().sqrt()):.4f}, moves at the bound {float((move.abs() >= w['most']).float().mean()):.3f}, rms of the moves {float(move.pow(2).mean().sqrt()):.2e}", flush=True)
    self.asked, self.ties = asked, ties.view(self.many, 2, F, F)
    assert not crowded, "the tiles' lists of some view grew by more than half since its first visit (gsclab.fcgs_way_back.Eye)"
    return z


def inverse(a: torch.Tensor, damp: float) -> torch.Tensor:
    """(a + damp x its mean diagonal)^-1 of symmetric matrices [..., n, n]."""
    n = a.shape[-1]
    even = a.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-30)[..., None, None]
    whole = a.double() / even + damp * torch.eye(n, device=a.device, dtype=torch.double)
    return (torch.cholesky_inverse(torch.linalg.cholesky(whole)) / even).float()


def solve_whole(self, views: list, steps: int, lr: float, base: float, z=None, rise: float = 0.1, own: float = 0.0) -> torch.Tensor:
    """walk=kfac: the boxes' matrices alone (the scene's stays 0), a box and path at a time: the running mean of the slopes times the inverses of the curvature's two factors, between the features [F, F] and
    between the numbers [56, 56], both measured by noise over the first `rounds` of the views (inverted anew at the steps hold x 1, 2, 4 ...)."""
    from gsclab.fcgs_way_back import Eye

    slope, z, w, eyes, kept, room = slope_of(), self.none(), HOW, {}, {}, SL.KEPT
    dev, (cells, _, F, wide), b1, first = z.device, z.shape, w["mean"], int(self.many > 1)
    crowded, gen = torch.zeros(1, dtype=torch.bool, device=dev), torch.Generator(dev).manual_seed(0)
    asked, ties = torch.zeros(cells, 2, wide, device=dev), torch.zeros(2 * self.many, F, F, device=dev)
    deep, broad, m, left, right = torch.zeros(self.many, 2, F, F, device=dev), torch.zeros(self.many, 2, wide, wide, device=dev), torch.zeros_like(z[first:]), None, None
    order = torch.cat([torch.randperm(len(views), generator=torch.Generator().manual_seed(k)) for k in range(-(-steps // len(views)))]).tolist()[: steps]
    measured = int(w["rounds"] * len(views))
    for k, j in enumerate(order):
        if j not in eyes:
            eyes[j] = Eye(views[j], dev)
        want, seen = (SL.unpacked(kept[j][0]), kept[j][1]) if j in kept else self._shown(views[j])
        scale, last, AT[0] = 2 / (want.numel() * base), k >= steps - len(views), 1.0
        noise = torch.randint(0, 2, want.shape, generator=gen, device=dev).float() - 0.5
        g, lit, more = slope(self, z, eyes[j], want, seen, scale)
        crowded |= more
        if k < measured or last:
            n = (slope(self, z, eyes[j], want + noise, seen, scale)[0] - g)
            if last:
                asked += n.pow(2).sum(2)
                here = n[first:].flatten(0, 1)
                ties.baddbmm_(here, here.transpose(1, 2))
        if j not in kept and room > 0:
            seen = self._named(seen[0][lit])
            room -= 4 * (want[0].numel() + len(seen[0]))
            if room >= 0:
                kept[j] = SL.packed(want), seen
        if k < measured:
            here = n[first:]
            deep += here @ here.transpose(2, 3)
            broad += here.transpose(2, 3) @ here
            if k + 1 >= w["hold"] and math.log2((k + 1) / w["hold"]) % 1 == 0 or k + 1 == measured:
                even = deep.diagonal(dim1=2, dim2=3).sum(-1)[..., None, None]                    # (the curvature is 4 / scale x deep (x) broad / even / the steps so far)
                left, right = inverse(deep, w["damp"]), inverse(broad, w["damp"]) * even * scale / 4 * (k + 1)
        m.lerp_(g[first:], 1 - b1)
        if left is None:
            continue
        pace = min(1.0, (k + 1) / max(1.0, rise * steps)) * 0.5 * (1 + math.cos(math.pi * max(0.0, (k + 1 - rise * steps) / ((1 - rise) * steps))))
        move = left @ (m / (1 - b1 ** (k + 1))) @ right
        far = move.pow(2).mean((2, 3), keepdim=True).sqrt()
        z[first:] -= w["eta"] * pace * move * (w["most"] / (w["eta"] * far).clamp_min(1e-30)).clamp_max(1)
        if (k + 1) % 300 == 0:
            print(f"  step {k + 1}: rms of the numbers {float(z.pow(2).mean().sqrt()):.4f}, of a whole step {float(far.mean()):.2e}, the slopes' squares {float(g[first:].pow(2).sum()):.3e}", flush=True)
    self.asked, self.ties = asked, ties.view(self.many, 2, F, F)
    assert not crowded, "the tiles' lists of some view grew by more than half since its first visit (gsclab.fcgs_way_back.Eye)"
    return z


if __name__ == "__main__":
    SL.KEPT = int(float(os.environ.get("TARGETS_GIB", 1)) * 2 ** 30)       # (the walk made here has the module's constants as they are now: e103_table.py's KEPT_GIB comes too late for it)
    adam, given, fresh = adam_of(), sys.argv[:], dict(HOW)
    for words in given[7].split(";"):                                   # (one process for many walks: the kernels are compiled once)
        words = [w for w in words.split(",") if w]
        HOW.update(fresh | {k: float(v) for k, v in (w.split("=") for w in words) if k in HOW})
        SL.Layer.solve = solve if "walk=newton" in words else solve_whole if "walk=kfac" in words else adam
        sys.argv = given[:7] + [w for w in words if w != "walk=adam"]
        print("##", " ".join(words), flush=True)
        look.main()
