"""FCGS's decoded colours given back better, without a bit (docs/experiments/E103_restored_colours.md).

FCGS's decoder gives the 48 colour numbers of a row back from the integers of an autoencoder (the fea path) or as the middle of a step (the feq path). Once a scene is decoded no order binds the
reader any more: a network that all scenes share corrects every row's colours from the row itself and from the rows decoded around it, the 32 nearest and the 32 nearest of the feq path, whose colours are
all but exact. The files stay what they are, and nothing of the entropy coder reads the corrections, so the arithmetic need not repeat to the bit.

    python -m gsclab.launch --exp E103 --name train/lmb0.0016/seed0 --module gsclab.fcgs_restorer --config configs/fcgs/e103.yaml --output ... -- mode=train lam=0.0016 seed=0
    ... mode=quality scene_set=official lam=0.0016 arms=...

Training goes by rows first: rows of the scenes that lie on the card, drawn by what their colours count in the scene's training views, each row's error read in the colours that those views see
(coefficients for directions from which no view looks are arbitrary). Then by pictures: a scene as it is decoded is drawn from one of its training views with the corrected colours and compared with the
uncompressed scene's picture, in a tile of it at a time. (Errors that neighbours share add up in a pixel, others average out: a network taught by the rows' own errors helps the rows more than the
pictures.) A tile hangs on some ten thousand rows, more than the network's graph has room for. So the corrections of all rows that hold the tile's light are made without a graph, the picture's slope by the colours is taken, some thousand rows are drawn by the size of
their slope, and the network is moved along slope x correction over them, which is the slope of the picture's loss by the network's numbers on average. (With corrections kept from earlier steps it ran
away: a step moves all rows together, and the kept ones do not show it.)

Kinds of networks, of one size and taught side by side on the same views: own (the row alone), dict (it reads a learnt dictionary, the same for all scenes, as DCAE's latent residual prediction does),
near (it reads the row's neighbours in the scene), pairs (near, and of the feq path's rows it also sees what FCGS's known fea path would have made of them: how a colour like this one was damaged here),
random (as many rows drawn from the whole scene in the place of the neighbours). Beside them, arms that go on learning in the scene: inside (near; the
feq path's rows, sent through FCGS's known fea path, give pairs of a damaged and a true colour that the decoder has for nothing) and fresh (inside, begun untaught).
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import fcgs_bridge as fb
from . import fcgs_render as fr
from .fcgs_memory_train import load_config
from .fcgs_train import scene_id, splits

K = 32                                               # neighbours a set
KINDS = {"own": 0, "dict": 0, "near": 2, "pairs": 2, "random": 2}                            # how many sets of the scene's rows a network reads: the nearest of all rows, the nearest of the feq path
ENTRIES = 128                                        # of the learnt dictionary (DCAE's number)
FLOOR = 1e-4                                         # squared error added to the decoder's own where a picture's error is taken in units of it


# ---------------------------------------------------------------- the network

class Restorer(nn.Module):
    """Everything in units of the training rows: `mean`, `std` [56] of the decoded numbers, `error` [2, 48] the size of what the coding took, by path (fea, feq). `step`: the feq path's quantisation step:
    a corrected value stays inside it. `kind`: what the attentions read (the module's text): nothing, `sets` sets of K rows, or ENTRIES learnt tokens, each with a colour of its own."""

    def __init__(self, mean, std, error, step: float, kind: str, width: int = 256, heads: int = 8):
        super().__init__()
        for k, v in (("mean", mean), ("std", std), ("error", error)):
            self.register_buffer(k, v.clone())
        sets, w = KINDS[kind], width
        self.kind, self.sets, self.heads, self.step, self.width = kind, sets, heads, step, width
        self.own = nn.Sequential(nn.Linear(57 + sets, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        if sets:
            self.token = nn.Sequential(nn.Linear(48 * (1 + (kind == "pairs")) + 8 + 8 + 1 + 3 + 2 + sets, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        if kind == "dict":
            self.entries, self.tints = nn.Parameter(torch.randn(ENTRIES, w)), nn.Parameter(torch.randn(ENTRIES, 48) * 0.1)
        if kind != "own":
            self.query, self.key, self.value = nn.Linear(w, 16 * heads), nn.Linear(w, 16 * heads), nn.Linear(w, 32 * heads)
            self.none = nn.Parameter(torch.zeros(heads))                # (a head may look away from all of them)
        self.last = nn.Sequential(nn.Linear(w + (heads * (48 * (1 + (kind == "pairs")) + 32) if kind != "own" else 0), 2 * w), nn.GELU(), nn.Linear(2 * w, w), nn.GELU(), nn.Linear(w, 96))
        nn.init.zeros_(self.last[-1].weight)                            # (untaught it corrects nothing)
        nn.init.zeros_(self.last[-1].bias)

    def forward(self, own, fea, dec=None, other=None, off=None, hurt=None):
        """The correction [n, 48] of the rows own [n, 56] (colours, geometry), fea [n] whether they took the fea path; their neighbours, set by set: dec [n, sets * K, 56], other [n, sets * K] their paths,
        off [n, sets * K, 3] where they lie from the row, hurt [n, sets * K, 48] their colours as the fea path gives them back (the fea path's own rows: as they are)."""
        n, x = len(own), (own - self.mean) / self.std
        if not self.sets:
            h = self.own(torch.cat([x, fea[:, None].float()], 1))
            if self.kind == "dict":
                a = (self.query(h).view(n, 1, self.heads, 16) * self.key(self.entries).view(1, ENTRIES, self.heads, 16)).sum(-1) / 4
                a = torch.softmax(torch.cat([a, self.none.expand(n, 1, -1).to(a.dtype)], 1), 1)[:, :-1]
                h = torch.cat([h, torch.einsum("nkh,kc->nhc", a, self.tints.to(a.dtype)).flatten(1),
                               torch.einsum("nkh,khv->nhv", a, self.value(self.entries).view(ENTRIES, self.heads, 32)).flatten(1)], 1)
            return self.out(h, fea)
        size, far = own[:, 49:52].max(1, keepdim=True).values, off.norm(dim=-1)                          # (log scale)
        mean = far.view(n, self.sets, K).mean(2).clamp_min(1e-9)
        h = self.own(torch.cat([x, fea[:, None].float(), (torch.log(mean) - size).clamp(-8, 8) / 4], 1))
        unit = mean.repeat_interleave(K, 1)
        kind = torch.eye(self.sets, device=own.device).repeat_interleave(K, 0).expand(n, -1, -1)
        away = (dec[..., :48] - own[:, None, :48]) / self.std[:48]
        geo = (dec[..., 48:] - self.mean[48:]) / self.std[48:]
        more = [(hurt - own[:, None, :48]) / self.std[:48]] if self.kind == "pairs" else []
        t = self.token(torch.cat([away, *more, geo, geo - x[:, None, 48:], other[..., None].float(), off / unit[..., None], torch.log(far.clamp_min(1e-9) / unit)[..., None].clamp(-8, 8),
                                  (torch.log(far.clamp_min(1e-9)) - size).clamp(-8, 8)[..., None] / 4, kind], -1))
        a = (self.query(h).view(n, 1, self.heads, 16) * self.key(t).view(n, self.sets * K, self.heads, 16)).sum(-1) / 4
        a = torch.softmax(torch.cat([a, self.none.expand(n, 1, -1).to(a.dtype)], 1), 1)[:, :-1]
        read = torch.einsum("nkh,nkc->nhc", a, away.to(a.dtype)).flatten(1), torch.einsum("nkh,nkhv->nhv", a, self.value(t).view(n, self.sets * K, self.heads, 32)).flatten(1)
        if more:
            read = *read, torch.einsum("nkh,nkc->nhc", a, ((dec[..., :48] - hurt) / self.error[0].clamp_min(1e-6)).clamp(-100, 100).to(a.dtype)).flatten(1)              # (what the path took from them)
        return self.out(torch.cat([h, *read], 1), fea)

    def out(self, h, fea):
        o = self.last(h).float()
        return torch.where(fea[:, None], o[:, :48] * self.error[0], 0.5 * self.step * torch.tanh(o[:, 48:] * 2 * self.error[1] / self.step))


def made(state: dict, kind: str, device="cuda") -> Restorer:
    """A network of a checkpoint."""
    s = state["nets"][kind]
    net = Restorer(s["mean"], s["std"], s["error"], state["step"], kind, state["width"])
    net.load_state_dict(s)
    return net.to(device).eval()


def step_of(model) -> float:
    """The feq path's quantisation step of the colours, one for all of them (FCGS.compress)."""
    ad = model.ad_fe
    return ((model.Q_fe * ad[:, 0:1] + ad[:, 1:2]) * (1 + torch.tanh(ad[:, 2:3]))).item()


# ---------------------------------------------------------------- a scene as it is decoded

def nearest(run, xyz: torch.Tensor, among: torch.Tensor, k: int = K) -> torch.Tensor:
    """[n, k] (int32): the k nearest of the rows `among` (row numbers) for every row, itself left out, the nearest first (gsclab.fcgs_rapid_near's tree). Where there are too few, they stand again."""
    from .fcgs_rapid_near import AT_ONCE, THREADS, Curve, Tree

    n, device = len(xyz), xyz.device
    if len(among) < k + 1:
        among = among[torch.arange(k + 1, device=device) % len(among)]
    xyz = xyz.contiguous()
    along = Curve(run, xyz[among])
    tree, none = Tree(xyz[among][along.order], among[along.order]), Tree(xyz[:1], torch.zeros(1, device=device))
    order, out = Curve(run, xyz).order, torch.zeros(n, k + 1, dtype=torch.int32, device=device)
    place = along.places(xyz[order])
    for i in range(0, n, AT_ONCE):
        asked, at = order[i: i + AT_ONCE].int().contiguous(), place[i: i + AT_ONCE].contiguous()
        run("nearest", -(-len(asked) // THREADS), *tree.args(), *none.args()[:3], 0, 0, xyz, asked, at, torch.zeros_like(at), out, 0, 0, k + 1, len(asked))
    me = out == torch.arange(n, device=device, dtype=torch.int32)[:, None]
    me[~me.any(1), -1] = True                                           # (not among them, or many twins at one place: the farthest goes)
    me &= me.cumsum(1) == 1
    return out[~me].view(n, k)


class Decoded:
    """A scene on the card as FCGS's decoder gives it: `pos` [N, 3], `dec` [N, 48] (fp16) the colours, `geo` [N, 8], `fea` [N] whether a row took the fea path, `near` [N, sets * K] its neighbours. With
    `own`: the uncompressed numbers in the same order (`own`, `own_geo`). With `pairs`: `hurt` [N, 48], the colours as the fea path gives them back, for the feq path's rows too."""

    turn = None

    def __init__(self, model, run, xyz: torch.Tensor, fea: torch.Tensor, sets: int, own: bool = True, device: str = "cuda", pairs: bool = False):
        from model.gpcc_utils import sorted_orig_voxels

        n = len(xyz)
        self.pos, self.dec, self.geo = torch.empty(n, 3, device=device), torch.empty(n, 48, dtype=torch.half, device=device), torch.empty(n, 8, device=device)
        self.fea, self.near = torch.empty(n, dtype=torch.bool, device=device), None
        self.own, self.own_geo = (torch.empty_like(self.dec), torch.empty_like(self.geo)) if own else (None, None)
        for a in range(0, n, fb.STEP):
            x, f = xyz[a: a + fb.STEP].to(device), fea[a: a + fb.STEP].to(device)
            pos, dec, mask = fr.reconstruct(model, x, f)
            here = slice(a, a + len(x))
            self.pos[here], self.dec[here], self.geo[here], self.fea[here] = pos, dec[:, :48].half(), dec[:, 48:], mask
            if own:
                x, f = sorted_orig_voxels(x, f)
                torch.manual_seed(1)                                    # (FCGS's own order: fcgs_render.reconstruct)
                order = torch.randperm(len(x))
                assert torch.equal(x[order], pos)
                self.own[here], self.own_geo[here] = f[order, :48].half(), f[order, 48:]
            del x, f, pos, dec, mask
        if sets:
            among = torch.arange(n, device=device), (~self.fea).nonzero()[:, 0]
            self.near = torch.cat([nearest(run, self.pos, v if len(v) else among[0]) for v in among[: sets]], 1)
        if pairs:
            self.hurt = self.damaged(model)

    def to(self, device: str) -> Decoded:
        s = object.__new__(Decoded)
        vars(s).update({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in vars(self).items()})
        return s

    @torch.no_grad()
    def damaged(self, model) -> torch.Tensor:
        """`hurt`."""
        out = self.dec.clone()
        for i in (~self.fea).nonzero()[:, 0].split(1 << 16):
            out[i] = through_the_fea_path(model, torch.cat([self.dec[i].float(), self.geo[i]], 1)).half()
        return out

    def shown(self, net: Restorer, i: torch.Tensor, own: torch.Tensor | None = None, fea: torch.Tensor | None = None) -> tuple:
        """What the network reads of the rows i (Restorer.forward); own, fea: other colours and paths than the decoded ones to show for them."""
        own = torch.cat([self.dec[i].float() if own is None else own, self.geo[i]], 1)
        fea = self.fea[i] if fea is None else fea
        if not net.sets:
            return own, fea
        if net.kind == "random":                                        # (from the whole scene, set by set as the neighbours are; drawn anew at every pass)
            feq = (~self.fea).nonzero()[:, 0]
            near = torch.randint(1 << 40, (len(i), net.sets, K), device=self.pos.device)
            near = torch.cat([near[:, 0] % len(self.pos), feq[near[:, 1] % len(feq)] if len(feq) else near[:, 1] % len(self.pos)], 1)
        else:
            near = self.near[i, : net.sets * K].long()
        rows = own, fea, torch.cat([self.dec[near].float(), self.geo[near]], 2), self.fea[near], self.pos[near] - self.pos[i][:, None]
        return (*rows, self.hurt[near].float()) if net.kind == "pairs" else rows

    def corrected(self, net: Restorer, i: torch.Tensor, own: torch.Tensor | None = None, fea: torch.Tensor | None = None) -> torch.Tensor:
        """The network's corrections [n, 48] of the rows i."""
        return net(*self.shown(net, i, own, fea))

    def count(self, views: list, generator: torch.Generator):
        """What the rows count: `counts` [N, V], what an error of a row's colour adds to the squared error of each view's picture (`light`; over the views 1 a row on average); `eyes` [V, 3]."""
        self.weigh(torch.stack([light(self.pos, self.geo, v, generator) for v in views], 1), torch.stack([fr.matrices(v, self.pos.device)[2] for v in views]))

    def weigh(self, counts: torch.Tensor, eyes: torch.Tensor):
        """With `chance` [N], by which rows are drawn: the running sum of the roots of what they count (the other root stands on their loss); and `size`, a drawn row's loss without a correction."""
        self.counts, self.eyes = counts / counts.sum(1).double().mean().clamp_min(1e-30).float(), eyes
        self.chance = self.counts.sum(1).sqrt().double().cumsum(0)
        with torch.no_grad():
            i = self.drawn(1 << 16)
            self.size = torch.cat([seen_errors(*self.views(j), torch.zeros(len(j), 48, device=j.device)) for j in i.split(8192)]).mean() + 1e-12

    def drawn(self, n: int) -> torch.Tensor:
        if self.turn is not None:                                       # (an excerpt)
            return self.turn[torch.randint(len(self.turn), (n,), device=self.turn.device)]
        return torch.searchsorted(self.chance, torch.rand(n, device=self.chance.device, dtype=torch.float64) * self.chance[-1]).clamp_max(len(self.pos) - 1)

    def excerpt(self, n: int) -> Decoded:
        """The scene with only what n draws of its rows read, in a room of its own: the drawn rows first, then their neighbours. `drawn` gives rows out of these draws from then on."""
        rows, turn = self.drawn(n).unique(return_inverse=True)
        near, others = None, rows[:0]
        if self.near is not None:
            near = self.near[rows].long()
            left = torch.zeros(len(self.pos), dtype=torch.bool, device=rows.device)
            left[near.flatten()] = True
            left[rows] = False
            others = left.nonzero()[:, 0]
        who, place = torch.cat([rows, others]), torch.empty(len(self.pos), dtype=torch.int32, device=rows.device)
        place[who] = torch.arange(len(who), dtype=torch.int32, device=rows.device)
        s = object.__new__(Decoded)
        s.pos, s.dec, s.geo, s.fea = (v[who] for v in (self.pos, self.dec, self.geo, self.fea))
        s.near, s.own, s.counts, s.eyes, s.size, s.turn = None if near is None else place[near], self.own[rows], self.counts[rows], self.eyes, self.size, turn
        if hasattr(self, "hurt"):
            s.hurt = self.hurt[who]
        return s

    def views(self, i: torch.Tensor) -> tuple:
        """For the errors of the rows i (`seen_errors`): the harmonics [n, V, 16] of the directions that the views see them from, what they count there [n, V], decoded and true colours [n, 48]."""
        w = self.counts[i]
        return harmonics(nn.functional.normalize(self.pos[i][:, None] - self.eyes, dim=-1)), w / w.sum(1, keepdim=True).sqrt().clamp_min(1e-15), self.dec[i].float(), self.own[i].float()

    @torch.no_grad()
    def all(self, net: Restorer, rows: torch.Tensor | None = None) -> torch.Tensor:
        """The corrections of all rows (or of the given ones; the others' are 0): [N, 48] (fp16)."""
        out = torch.zeros(len(self.pos), 48, dtype=torch.half, device=self.pos.device)
        for i in (torch.arange(len(self.pos), device=self.pos.device) if rows is None else rows).split(pieces(net)):
            with torch.autocast(self.pos.device.type, torch.float16, enabled=self.pos.device.type == "cuda"):
                got = self.corrected(net, i)
            out[i] = got.half()
        return out


def pieces(net: Restorer) -> int:
    """Rows a pass without a graph takes."""
    return 4096 // max(1, net.sets)


def draw(pos, geo, view: fr.View, colours=None, flat=None) -> torch.Tensor:
    """[3, H, W], as gsclab.fcgs_render.render; flat [N, 3]: plain colours in the place of the harmonics [N, 48]."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    device = pos.device
    wv, full, centre = fr.matrices(view, device)
    settings = GaussianRasterizationSettings(image_height=view.height, image_width=view.width, tanfovx=math.tan(view.fovx * 0.5), tanfovy=math.tan(view.fovy * 0.5), bg=torch.zeros(3, device=device),
                                             scale_modifier=1.0, viewmatrix=wv, projmatrix=full, sh_degree=3, campos=centre, prefiltered=False, debug=False)
    out = GaussianRasterizer(raster_settings=settings)(
        means3D=pos, means2D=torch.zeros_like(pos), shs=None if colours is None else colours.reshape(len(pos), 16, 3), colors_precomp=flat, opacities=torch.sigmoid(geo[:, 0:1]),
        scales=torch.exp(geo[:, 1:4]), rotations=nn.functional.normalize(geo[:, 4:8]), cov3D_precomp=None)
    return out[0] if isinstance(out, tuple) else out


def light(pos, geo, view: fr.View, generator: torch.Generator | None = None, tile: tuple = (slice(None), slice(None))) -> torch.Tensor:
    """[N]: what a tile of the picture takes from each Gaussian, its weights in the pixels summed; with a generator the sum of their squares (on average: the squared slope of a picture whose pixels have
    random signs): what an error of its colour counts in the picture's squared error."""
    with torch.enable_grad():
        flat = torch.full((len(pos), 3), 0.5, device=pos.device, requires_grad=True)
        picture = draw(pos, geo, view, flat=flat)[:, tile[0], tile[1]]
        if generator is None:
            return torch.autograd.grad(picture.sum(), flat)[0][:, 0]
        sign = torch.randint(0, 2, picture.shape, generator=generator, device=pos.device).float() * 2 - 1
        return torch.autograd.grad((picture * sign).sum(), flat)[0].pow(2).mean(1)


@torch.no_grad()
def decoder_error(s: Decoded, views: list) -> float:
    """The mean squared error of the pictures as decoded against the uncompressed scene's."""
    return sum((draw(s.pos, s.geo, v, s.dec.float()).clamp(0, 1) - draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1)).pow(2).mean().item() for v in views) / len(views)


# ---------------------------------------------------------------- learning by rows

def seen_errors(y, w, dec, true, more, plain: float = 0.01) -> torch.Tensor:
    """[n]: the squared error of the colours that the views see of each row once `more` [n, 48] is added to the decoded ones, by what it counts there (Decoded.views). The rasteriser takes a colour below 0
    as 0: what is wrong below it is not seen. plain: how much of the coefficients' own squared error is added."""
    see = lambda c: (torch.einsum("nvk,nkc->nvc", y, c.view(-1, 16, 3)) + 0.5).clamp_min(0)                                      # noqa: E731
    return ((see(dec + more) - see(true)).pow(2).sum(2) * w).sum(1) + plain * (dec + more - true).pow(2).sum(1) * w.sum(1)


def row_step(nets: dict, scenes: list, rows: int) -> dict:
    """The slopes of the rows' own errors, added to each network's: as many rows of every scene, each scene's errors in units of its decoder's. {"decoded": what these rows count without a correction,
    name: with each network's (tensors)}."""
    drawn = [(s, s.drawn(rows // len(scenes))) for s in scenes]
    with torch.no_grad():
        views = [torch.cat(v) for v in zip(*(s.views(i) for s, i in drawn))]
        unit = torch.cat([s.size.expand(len(i)) for s, i in drawn])
        out = {"decoded": (seen_errors(*views, torch.zeros_like(views[2])) / unit).mean()}
    for name, net in nets.items():
        with torch.autocast(unit.device.type, torch.bfloat16, enabled=unit.device.type == "cuda"):
            more = net(*(torch.cat(v) for v in zip(*(s.shown(net, i) for s, i in drawn))))
        error = (seen_errors(*views, more) / unit).mean()
        error.backward()
        out[name] = error.detach()
    return out


# ---------------------------------------------------------------- learning by pictures

def picture_step(nets: dict, s: Decoded, view: fr.View, rows: int, base: float, tile: tuple = (slice(None), slice(None)), share: float = 0.99, measure: bool = True) -> dict | None:
    """The slopes of a tile of one view, added to each network's: see the module's text. The loss is the tile's squared error in units of the scene's own (`base`: decoder_error). {name: the tile's squared
    error with each network's correction, "decoded": without one (with `measure`: a picture more; tensors), "rows": those that were corrected, "lit": those that the tile shows}; None: nothing to learn."""
    y, x = tile
    with torch.no_grad():                                               # (few questions to the card: beside other jobs each waits for their kernels)
        size, order = light(s.pos, s.geo, view, tile=tile).sort(descending=True)
        most = size.double().cumsum(0)
        n, m = torch.stack([(size > 0).sum(), torch.searchsorted(most, share * most[-1:])[0] + 1]).tolist()
        if not n:
            return None
        lit, m = order[: n], min(n, m)                                  # (the others are not in the tile: they need not be drawn; the first m are corrected)
        pos, geo, dec = s.pos[lit], s.geo[lit], s.dec[lit].float()
        want = draw(pos, s.own_geo[lit], view, s.own[lit].float())[:, y, x].clamp(0, 1)
        out = {"rows": m, "lit": n, **({"decoded": (draw(pos, geo, view, dec)[:, y, x].clamp(0, 1) - want).pow(2).mean()} if measure else {})}
        unit = (~s.fea[lit[: m]]).long()
    for name, net in nets.items():
        now = dec.clone()
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for a in range(0, m, pieces(net)):
                b = min(m, a + pieces(net))
                now[a: b] += s.corrected(net, lit[a: b])
        now.requires_grad_(True)
        error = (draw(pos, geo, view, now)[:, y, x].clamp(0, 1) - want).pow(2).mean()
        slope = torch.autograd.grad(error / (base + FLOOR), now)[0]
        out[name] = error.detach()
        with torch.no_grad():
            chance = (slope[: m] * net.error[unit]).norm(dim=1).double() + 1e-300
            along = chance.cumsum(0)
            j = torch.searchsorted(along, torch.rand(rows, device=pos.device, dtype=torch.float64) * along[-1]).clamp_max(m - 1)
            weight = (along[-1] / chance[j]).float()
        with torch.autocast("cuda", torch.bfloat16):
            more = s.corrected(net, lit[j])
        ((slope[j] * more).sum(1) * weight).mean().backward()
    return out


class Coming:
    """Training scenes in a drawn order, read ahead by a thread: (scene's name, positions, numbers, its training views)."""

    def __init__(self, plys: list[Path], rng: np.random.Generator, count: int):
        self.order = [p for _ in range(-(-count // len(plys))) for p in (plys[k] for k in rng.permutation(len(plys)))][: count]
        self.reader, self.next, self.at = ThreadPoolExecutor(1), None, 0

    @staticmethod
    def read(ply: Path) -> tuple:
        from . import dl3dv_imgs as di

        return scene_id(ply), *fb.read_gaussians_cpu(ply), fr.views(di.scene_dir(ply.parents[3].name, scene_id(ply)), "train")

    def ask(self):
        if self.next is None and self.at < len(self.order):
            self.next, self.at = self.reader.submit(self.read, self.order[self.at]), self.at + 1

    def take(self) -> tuple:
        self.ask()
        got, self.next = self.next.result(), None
        self.ask()
        return got

    def close(self):
        self.reader.shutdown(wait=False, cancel_futures=True)


def units(model, run, plys: list[Path], views: int = 8) -> dict:
    """The network's units from some training scenes: means and spreads of the decoded numbers over the rows, and the sizes of what the coding took, by path, each row by what it counts in pictures."""
    one, two, many, wrong, weight = torch.zeros(56, dtype=torch.float64), torch.zeros(56, dtype=torch.float64), 0, torch.zeros(2, 48, dtype=torch.float64), torch.zeros(2, 1, dtype=torch.float64)
    coming = Coming(plys, np.random.default_rng(0), len(plys))
    for k in range(len(plys)):
        _, xyz, fea, vs = coming.take()
        s = Decoded(model, run, xyz, fea, 0)
        gen = torch.Generator("cuda").manual_seed(k)
        w = sum(light(s.pos, s.geo, v, gen) for v in vs[:: max(1, len(vs) // views)][: views]).double()
        w = w / w.mean().clamp_min(1e-30)
        for i in torch.arange(len(s.pos), device="cuda").split(1 << 18):
            x = torch.cat([s.dec[i].double(), s.geo[i].double()], 1)
            one, two, many = one + x.sum(0).cpu(), two + x.pow(2).sum(0).cpu(), many + len(i)
            e = (s.own[i].double() - s.dec[i].double()).pow(2) * w[i][:, None]
            for p, here in enumerate((s.fea[i], ~s.fea[i])):
                wrong[p] += e[here].sum(0).cpu()
                weight[p] += w[i][here].sum().cpu()
        del s, w
        torch.cuda.empty_cache()
    coming.close()
    mean = one / many
    return {"mean": mean.float(), "std": (two / many - mean.pow(2)).clamp_min(1e-8).sqrt().float(), "error": (wrong / weight.clamp_min(1e-30)).sqrt().float()}


# ---------------------------------------------------------------- learning inside a scene, without a bit

def harmonics(way: torch.Tensor) -> torch.Tensor:
    """[..., 16]: 3DGS's spherical harmonics (its order and signs) of the unit directions [..., 3]."""
    x, y, z = way.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    c = (0.28209479177387814, 0.4886025119029199, 1.0925484305920792, 0.31539156525252005, 0.5462742152960396, 0.5900435899266435, 2.890611442640554, 0.4570457994644658, 0.3731763325901154,
         1.445305721320277)
    return torch.stack([torch.full_like(x, c[0]), -c[1] * y, c[1] * z, -c[1] * x, c[2] * x * y, -c[2] * y * z, c[3] * (2 * zz - xx - yy), -c[2] * x * z, c[4] * (xx - yy),
                        -c[5] * y * (3 * xx - yy), c[6] * x * y * z, -c[7] * y * (4 * zz - xx - yy), c[8] * z * (2 * zz - 3 * xx - 3 * yy), -c[7] * x * (4 * zz - xx - yy), c[9] * z * (xx - yy),
                        -c[5] * x * (xx - 3 * yy)], -1)


def through_the_fea_path(model, rows: torch.Tensor) -> torch.Tensor:
    """[n, 48]: the colours that FCGS's fea path gives back for the rows [n, 56] (as gsclab.fcgs_render.reconstruct computes them)."""
    latent = torch.round(model.Encoder_fea(rows) / model.Q) * model.Q
    x = model.Decoder_fea(latent)
    return torch.cat([model.head_f_dc(x), model.head_f_rst(x)], -1)


def counts(s: Decoded) -> torch.Tensor:
    """[N]: what a row's colour counts, as far as the decoder knows it without a camera: the square of opacity x area (what it gives to the picture of a camera at a fixed distance)."""
    long = s.geo[:, 1:4].sort(1).values[:, 1:].sum(1)
    w = (torch.sigmoid(s.geo[:, 0]).double() * torch.exp(long.double())).pow(2)
    return (w / w.mean()).float()


def taught_inside(net: Restorer, s: Decoded, model, steps: int, rate: float, rows: int = 2048, ways: int = 16, plain: float = 0.01) -> tuple[Restorer, dict]:
    """The network after it went on learning on the scene's own pairs: the feq path's rows as the fea path would have damaged them, with the neighbours that the decoder sees. An error is that of the colours
    seen from `ways` random directions (the rasteriser takes a colour below 0 as 0), and counts as the row does."""
    device = s.pos.device
    feq, gen = (~s.fea).nonzero()[:, 0], torch.Generator(device).manual_seed(0)
    if not len(feq):
        return net, {"pairs": 0}
    with torch.no_grad():
        hurt = torch.cat([through_the_fea_path(model, torch.cat([s.dec[i].float(), s.geo[i]], 1)) for i in feq.split(65536)])
        root = counts(s)[feq].sqrt()
        chance = root.double().cumsum(0)
    net, curve = copy.deepcopy(net).train(), []
    opt, yes = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.0), torch.ones(rows, dtype=torch.bool, device=device)
    for k in range(steps):
        for g in opt.param_groups:
            g["lr"] = rate * min(1, (k + 1) / 20) * (1 - k / steps)
        j = torch.searchsorted(chance, torch.rand(rows, device=device, dtype=torch.float64, generator=gen) * chance[-1]).clamp_max(len(feq) - 1)
        i, w = feq[j], root[j]
        true = s.dec[i].float()
        new = hurt[j] + s.corrected(net, i, own=hurt[j], fea=yes)
        y = harmonics(nn.functional.normalize(torch.randn(rows, ways, 3, device=device, generator=gen), dim=-1))
        seen = lambda c: (torch.einsum("nvk,nkc->nvc", y, c.view(-1, 16, 3)) + 0.5).clamp_min(0)                                  # noqa: E731
        want = seen(true)
        a, b = ((seen(c) - want).pow(2).sum(2).mean(1) for c in (new, hurt[j]))
        loss = ((a + plain * (new - true).pow(2).sum(1)) * w).sum() / (b * w).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        curve.append(loss.detach())
    ends = torch.stack(curve[:20]).mean().item(), torch.stack(curve[-20:]).mean().item()
    return net.eval(), {"pairs": len(feq), "loss": [round(v, 4) for v in ends]}


# ---------------------------------------------------------------- judging

@torch.no_grad()
def judged(s: Decoded, colours: dict, vs: list, with_lpips: bool = False, whole: bool = False, want: list | None = None) -> dict:
    """{name: {"error": the pictures' squared error against the uncompressed scene's, "psnr", ... against the photographs}} over the views, for each of `colours` {name: a function that gives [N, 48]}; the
    pictures are rounded to 8 bits. whole: SSIM (and LPIPS) too, and every view's PSNR (gsclab.fcgs_render.scores). want: the uncompressed scene's pictures, where they are there."""
    want = fr.pictures(s.pos, s.own_geo, vs, s.own.float()) if want is None else want
    out = {}
    for name, make in colours.items():
        c = make()
        shown = fr.pictures(s.pos, s.geo, vs, c)
        del c
        error = sum((a.float() - b.float()).div(255).pow(2).mean().item() for a, b in zip(shown, want, strict=True)) / len(vs)
        if whole:
            torch.cuda.empty_cache()
            out[name] = {"error": error, **fr.scores(shown, vs, with_lpips=with_lpips)}
        else:
            out[name] = {"error": error, "psnr": sum(fr.psnr(a.to("cuda").float() / 255, fr.image(v)) for a, v in zip(shown, vs, strict=True)) / len(vs)}
    return out


def looked_at(nets: dict, model, run, ply: Path, most_views: int) -> tuple:
    """(scene, as it is decoded, some of its test views, the uncompressed scene's pictures from there), in main memory."""
    from .fcgs_rate_quality import views_of

    s = Decoded(model, run, *fb.read_gaussians_cpu(ply), max(net.sets for net in nets.values()), pairs=any(n.kind == "pairs" for n in nets.values()))
    vs = views_of(ply)
    vs = vs[:: max(1, -(-len(vs) // most_views))]
    out = scene_id(ply)[:12], s.to("cpu"), vs, fr.pictures(s.pos, s.own_geo, vs, s.own.float())
    del s
    torch.cuda.empty_cache()
    return out


def on_dev(nets: dict, scenes) -> dict:
    """{scene: {name: [the pictures' error, % of the decoder's own gone or come; PSNR's gain in dB]}} over `looked_at`'s scenes."""
    out = {}
    for name, s, vs, want in scenes:
        torch.cuda.empty_cache()
        s = s.to("cuda")
        got = judged(s, {"": lambda: s.dec.float(), **{k: (lambda n=n: s.dec.float() + s.all(n).float()) for k, n in nets.items()}}, vs, want=want)
        out[name] = {k: [round(100 * (v["error"] / got[""]["error"] - 1), 3), round(v["psnr"] - got[""]["psnr"], 4)] for k, v in got.items() if k}
        del s
    torch.cuda.empty_cache()
    return out


def spread(views: list, many: int, phase: float = 0.0) -> list:
    """So many of them, evenly along the list (some twice where there are too few); phase: where in its stretch each lies, 0 to 1."""
    return [views[min(len(views) - 1, int((k + phase) * len(views) / many))] for k in range(many)]


def mean_of(judgement: dict, name: str) -> tuple[float, float]:
    return tuple(sum(r[name][k] for r in judgement.values()) / len(judgement) for k in (0, 1))


# ---------------------------------------------------------------- the runs

def smaller(plys: list[Path], million: float) -> list[Path]:
    return [p for p in plys if p.stat().st_size < million * 248e6]


def train(cfg: dict) -> dict:
    """The networks `kinds` for one rate, side by side. (The rasteriser's slopes do not repeat to the bit: a stopped training begins anew.)"""
    from .fcgs_rapid_near import program

    out, lam, seed, steps = Path(cfg["data.model_path"]), float(cfg["lam"]), int(cfg["seed"]), int(cfg["steps"])
    out.mkdir(parents=True, exist_ok=True)
    model, run = fb.codec(lam), program("cuda")
    s = splits()
    plys, dev = smaller(s["train"], float(cfg["most_million"])), sorted(s["dev"], key=lambda p: p.stat().st_size)[: int(cfg["curve_scenes"])]
    plys = plys[: int(cfg["train_scenes"])] if cfg.get("train_scenes") else plys
    known = Path(cfg["units"])
    if known.exists():
        unit = torch.load(known, map_location="cpu", weights_only=True)
    else:
        unit = units(model, run, plys[: int(cfg["unit_scenes"])])
        known.parent.mkdir(parents=True, exist_ok=True)
        torch.save(unit, known.with_suffix(f".{os.getpid()}.tmp"))
        os.replace(known.with_suffix(f".{os.getpid()}.tmp"), known)
    torch.manual_seed(seed)
    kinds, width = str(cfg["kinds"]).split(","), int(cfg["width"])
    sets, nets = max(KINDS[k] for k in kinds), {k: Restorer(unit["mean"], unit["std"], unit["error"], step_of(model), k, width).cuda() for k in kinds}
    if cfg.get("start"):
        begun = torch.load(cfg["start"], map_location="cpu", weights_only=False)
        assert begun["lam"] == lam and begun["width"] == width, (begun["lam"], begun["width"])
        for k, net in nets.items():
            net.load_state_dict(begun["nets"][k])
    means = {k: copy.deepcopy(net).eval() for k, net in nets.items()}   # (running averages of the weights: what is judged and kept)
    opts = {k: torch.optim.AdamW(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])) for k, net in nets.items()}
    plans = [torch.optim.lr_scheduler.OneCycleLR(opt, float(cfg["lr"]), total_steps=steps, pct_start=float(cfg["rise"])) for opt in opts.values()]
    rows, tile, tiles, by_rows = (int(cfg[k]) for k in ("rows", "tile", "tiles", "row_steps"))
    rng, gen = np.random.default_rng([103, seed]), torch.Generator("cuda").manual_seed(seed)
    phases = {True: (int(cfg["row_visit"]), int(cfg["row_held"])), False: (int(cfg["visit"]), int(cfg["held"]))}                   # (steps between two new scenes, scenes on the card)
    coming = Coming(plys, rng, sum(-(-n // phases[p][0]) + phases[p][1] for p, n in ((True, by_rows), (False, steps - by_rows))))
    held, seen, t0 = [], [], time.time()
    print(f"[restorer] {len(plys)} training scenes under {cfg['most_million']} M Gaussians, {', '.join(f'{k} {sum(p.numel() for p in net.parameters())}' for k, net in nets.items())} numbers, "
          f"the feq path's step {next(iter(nets.values())).step:.4f}", flush=True)

    def log(record: dict, told: bool = True):
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        if told:
            print(f"[train] {json.dumps(record)}; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)

    seen_views = int(cfg["curve_views"])

    def curve(scenes, step: int) -> dict:
        got = on_dev(means, scenes)
        log({"iteration": step, **{f"test_{what}_{k}": mean_of(got, k)[i] for k in kinds for i, what in enumerate(("error", "psnr_gain"))}, "seconds": round(time.time() - t0)})
        return got

    (out / "metrics.jsonl").write_text("")
    dev = [looked_at(means, model, run, p, seen_views) for p in dev] if steps > int(cfg["curve_every"]) else []
    for k in range(steps):
        visit, hold = phases[k < by_rows]
        if k == by_rows:                                                # (what the rows' phase holds of its scenes draws no picture)
            seen.clear()
            held.clear()
        while len(held) > hold or len(held) < hold or (k % visit == 0 and k and not held[-1][2] == k):     # (a new scene in the place of the oldest)
            if len(held) >= hold:
                held.pop(0)
            if len(held) >= hold:
                continue
            torch.cuda.empty_cache()
            name, xyz, fea, vs = coming.take()
            new = Decoded(model, run, xyz, fea, sets, pairs="pairs" in kinds)
            if k < by_rows:
                new.count(spread(vs, int(cfg["row_views"]), float(rng.random())), gen)
                new = new.excerpt(int(cfg["row_draws"]))
            held.append([new, vs, k, None])
            del xyz, fea, new
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        if k < by_rows:
            seen.append(row_step(nets, [h[0] for h in held], rows))
        for _ in range(0 if k < by_rows else tiles):
            chosen = held[int(rng.integers(hold))]
            scene, vs = chosen[:2]
            chosen[3] = decoder_error(scene, vs[:: max(1, len(vs) // 6)][: 6]) if chosen[3] is None else chosen[3]
            v = vs[int(rng.integers(len(vs)))]
            y, x = (int(rng.integers(max(1, side - tile + 1))) for side in (v.height, v.width))
            got = picture_step(nets, scene, v, rows // tiles, chosen[3], (slice(y, y + tile), slice(x, x + tile)), float(cfg["share"]), measure=k % 4 == 0)
            del scene, chosen
            if got is not None and "decoded" in got:
                seen.append(got)
        for name, opt in opts.items():
            if any(p.grad is not None for p in nets[name].parameters()):
                nn.utils.clip_grad_norm_(nets[name].parameters(), float(cfg["clip"]))
                opt.step()
        for plan in plans:
            plan.step()
        with torch.no_grad():
            f = min(float(cfg["average"]), (1 + k) / (10 + k))
            for name in kinds:
                torch._foreach_lerp_(list(means[name].parameters()), list(nets[name].parameters()), 1 - f)
        if (k + 1) % 100 == 0:
            last = {n: torch.stack([torch.as_tensor(g[n], dtype=torch.float32, device="cuda") for g in seen]).mean().item() for n in seen[0]}
            seen.clear()
            log({"iteration": k + 1, **{f"error_{n}": 100 * (last[n] / last["decoded"] - 1) for n in kinds}, **{n: last[n] for n in ("rows", "lit") if n in last}, "seconds": round(time.time() - t0)},
                told=False)
        if (k + 1) % int(cfg["curve_every"]) == 0 and k + 1 < steps:
            curve(dev, k + 1)
    coming.close()
    held.clear()
    torch.cuda.empty_cache()
    state = {"nets": {k: {n: v.cpu() for n, v in net.state_dict().items()} for k, net in means.items()}, "step": next(iter(nets.values())).step, "width": width, "lam": lam, "seed": seed, "cfg": cfg}
    torch.save(state, out / "checkpoint.tmp")
    os.replace(out / "checkpoint.tmp", out / "checkpoint.pt")
    took = round(time.time() - t0)
    dev = {d[0]: d for d in dev}
    got = curve((dev.get(scene_id(p)[:12]) or looked_at(means, model, run, p, seen_views) for p in smaller(s["dev"], float(cfg["dev_million"]))), steps)
    return {**{k: dict(zip(("error", "psnr_gain"), mean_of(got, k))) for k in kinds}, "scenes": got, "training_seconds": took}


def quality(cfg: dict) -> dict:
    """The test views of a set of scenes at one rate, per arm: `arms` {name: {"net": a checkpoint, "kind", "inside": whether it goes on learning in the scene, "fresh": whether it begins untaught}}."""
    from . import main_memory
    from .fcgs_combined_train import plys_of
    from .fcgs_rapid_near import program
    from .fcgs_rate_quality import views_of
    from .scene_store import SceneStore

    out, lam, arms = Path(cfg["data.model_path"]), float(cfg["lam"]), dict(cfg["arms"])
    out.mkdir(parents=True, exist_ok=True)
    model, run = fb.codec(lam), program("cuda")
    plys = plys_of(str(cfg["scene_set"]))
    files = sorted({str(a["net"]) for a in arms.values()})
    states = {f: torch.load(f, map_location="cpu", weights_only=False) for f in files}
    assert all(s["lam"] == lam for s in states.values()), {f: s["lam"] for f, s in states.items()}
    nets = {(str(a["net"]), str(a["kind"])): made(states[str(a["net"])], str(a["kind"])) for a in arms.values()}
    store, sets = SceneStore(out, cfg, plys, [fb.FCGS_ROOT / "checkpoints" / f"checkpoint_{lam}.pkl", *files]), max(n.sets for n in nets.values())
    for k, ply in enumerate(plys, 1):
        if store.has(ply):
            continue
        main_memory.wait_for(1.0 + 1.0 * ply.stat().st_size / 248e6, f"the restored pictures of {scene_id(ply)[:12]}")
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        s = Decoded(model, run, *fb.read_gaussians_cpu(ply), sets, pairs=any(n.kind == "pairs" for n in nets.values()))
        rec = {"gaussians": len(s.pos), "fea": int(s.fea.sum()), "inside": {}, "seconds": {"decoding and neighbours": round(time.time() - t0, 2)}}

        def corrected(name: str) -> torch.Tensor:
            t1, arm = time.time(), arms[name]
            net = nets[str(arm["net"]), str(arm["kind"])]
            first = s.all(net)
            if arm.get("inside"):
                start = net
                if arm.get("fresh"):
                    torch.manual_seed(int(arm.get("seed", 0)))
                    start = Restorer(net.mean, net.std, net.error, net.step, net.kind, net.width).cuda()
                taught, rec["inside"][name] = taught_inside(start, s, model, int(arm["steps"]), float(arm["rate"]))
                fea = s.fea.nonzero()[:, 0]
                first[fea] = s.all(taught, fea)[fea]                    # (the feq path's rows keep the shared network's corrections: the scene has no pairs for them)
                if arm.get("fresh"):
                    first[~s.fea] = 0
            torch.cuda.synchronize()
            rec["seconds"][name] = round(time.time() - t1, 2)
            return s.dec.float() + first.float()

        got = judged(s, {"fcgs": lambda: s.dec.float(), **{a: (lambda a=a: corrected(a)) for a in arms}}, views_of(ply), bool(cfg.get("lpips", True)), whole=True)
        rec |= {"arms": got, "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), "wall_seconds": round(time.time() - t0, 1)}
        store.keep(ply, rec)
        del s
        torch.cuda.empty_cache()
        print(f"[restored] {scene_id(ply)[:12]}: {rec['gaussians']} Gaussians, PSNR {got['fcgs']['psnr']:.3f}, " + ", ".join(
            f"{a} {got[a]['psnr'] - got['fcgs']['psnr']:+.4f} ({100 * (got[a]['error'] / got['fcgs']['error'] - 1):+.1f} %)" for a in arms) + f", {rec['wall_seconds']} s, peak {rec['peak_gib']} GiB", flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"iteration": k, **{f"test_psnr_gain_{a}": got[a]["psnr"] - got["fcgs"]["psnr"] for a in arms}}) + "\n")
    return {"set": cfg["scene_set"], "lam": lam, "scenes": store.records_of(plys)}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    cfg = load_config(argv[0], argv[1:])
    fb.fcgs()
    got = {"train": train, "quality": quality}[str(cfg["mode"])](cfg)
    out = Path(cfg["data.model_path"])
    (out / "results.json").write_text(json.dumps({"restorer": got}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"restorer": {}}))
    print(json.dumps({k: v for k, v in got.items() if k != "scenes"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
