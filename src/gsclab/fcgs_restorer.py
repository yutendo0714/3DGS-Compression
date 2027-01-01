"""FCGS's decoded numbers given back better by what all scenes share and some thousand bytes of the scene's own (docs/experiments/E103_restored_values.md).

FCGS's decoder gives the 48 colour numbers of a row back from the integers of an autoencoder (the fea path) or as the middle of a step (the feq path), and the geometry's 8 as the middle of a step. Once a
scene is decoded no order binds the reader any more: a network that all scenes and all rates share corrects every row from the row itself and from the rows decoded around it, the 32 nearest and the 32
nearest of the feq path, whose colours are all but exact. How a scene's numbers err is partly the scene's own; the decoder cannot learn that, for the true numbers never arrive there. So the encoder solves
the network's last layer for the scene, on renderings, and sends the change (gsclab.fcgs_sent_layer). Nothing of the entropy coder reads the corrections: the arithmetic need not repeat to the bit.

    python -m gsclab.launch --exp E103 --name train/seed0 --module gsclab.fcgs_restorer --config configs/fcgs/e103.yaml --output ... -- mode=train seed=0
    ... mode=quality scene_set=official lam=0.0016 arms=...

Training goes by rows first: rows of the scenes that lie on the card, drawn by what their colours count in the scene's training views, each row's error read in the colours that those views see
(coefficients for directions from which no view looks are arbitrary). Then by pictures: a scene as it is decoded is drawn from one of its training views with the corrected numbers and compared with the
uncompressed scene's picture, in a tile of it at a time. (Errors that neighbours share add up in a pixel, others average out: a network taught by the rows' own errors helps the rows more than the
pictures. And what the rounding does to a row's geometry cannot be told from the row at all, but what all of them do to the pictures can be made good.) A tile hangs on some ten thousand rows, more than the
network's graph has room for. So the corrections of all rows that hold the tile's light are made without a graph, the picture's slope by the numbers is taken, some thousand rows are drawn by the size of
their slope, and the network is moved along slope x correction over them, which is the slope of the picture's loss by the network's numbers on average. (With corrections kept from earlier steps it ran
away: a step moves all rows together, and the kept ones do not show it.) With `fit_steps` every scene's own change of the last layer is solved when the scene comes and stays in place while the network
learns from it: so it learns what the encoder's change needs to read. (At the solution the loss does not move with the change, so its slope by the network is the whole one.) The network's own last layer
does not learn by slopes then, for what it does the changes undo: it drifts. It follows the changes that the scenes ask for (`follow`), so it comes to stand in their middle, and what is sent is short.

Kinds of networks, of one size and taught side by side on the same rows and views: own (the row alone), dict (it reads a learnt dictionary, the same for all scenes, as DCAE's latent residual prediction
does), near (it reads the row's neighbours in the scene, by attention), pooled (it is shown how the averages of its neighbours differ from the row, without attention), random (as many rows drawn from the
whole scene in the place of the neighbours). And two that nobody teaches, for what the encoder sends alone:
none (the row's decoded numbers), means (these and how the averages of its neighbours differ from them).

(The looks before the experiment, scripts/analysis/hand_probes/E103, ran with this module as commit 8a4195a has it: a network a rate, and kinds that did not help, such as learning on inside the scene.)
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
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
from .fcgs_sent_layer import Layer, along_the_way, axes_of, bounded, features, many_for, moment, read, written
from .fcgs_train import scene_id, splits

K = 32                                               # neighbours a set
KINDS = {"own": 0, "dict": 0, "near": 2, "random": 2, "deep": 2, "pooled": 2, "none": 0, "means": 2}          # how many sets of the scene's rows a network reads: the nearest of all, the nearest of the feq path
UNTAUGHT = "none", "means"                           # (no networks: `Numbers`)
ENTRIES = 128                                        # of the learnt dictionary (DCAE's number)
UNITS = ("mean", "std", "error", "shape", "step")    # what the numbers are measured in, by rate
FLOOR = 1e-4                                         # squared error added to the decoder's own where a picture's error is taken in units of it


# ---------------------------------------------------------------- the network

class Restorer(nn.Module):
    """One network for every rate. `units`, by rate: `mean`, `std` [R, 56] of the decoded numbers, `error` [R, 2, 48] the size of what the coding took of the colours, by path (fea, feq), `shape` [R, 2, 8]
    the same of the geometry, `step` [R] the feq path's quantisation step, inside which a corrected colour stays. `kind`: what the attentions read (the module's text): nothing, `sets` sets of K rows, or
    ENTRIES learnt tokens, each with a colour of its own. skip: the last layer reads the decoded numbers, too, beside what the network makes of them (`plain_numbers`: 56, with neighbours 280)."""

    def __init__(self, units: dict, kind: str, width: int = 256, heads: int = 8, skip: bool = False):
        super().__init__()
        for k in UNITS:
            self.register_buffer(k, units[k].clone())
        self.kind, self.sets, self.heads, self.width, self.rates, self.skip = kind, KINDS[kind], heads, width, len(units["step"]), skip
        sets, w = self.sets, width
        attends = kind not in ("own", "pooled")
        self.own = nn.Sequential(nn.Linear(57 + self.rates + sets + 112 * sets * (kind == "pooled"), w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        if sets and attends:
            self.token = nn.Sequential(nn.Linear(48 + 8 + 8 + 1 + 3 + 2 + sets, w), nn.GELU(), nn.Linear(w, w), nn.GELU())
        if kind == "dict":
            self.entries, self.tints = nn.Parameter(torch.randn(ENTRIES, w)), nn.Parameter(torch.randn(ENTRIES, 48) * 0.1)
        if attends:
            self.query, self.key, self.value = nn.Linear(w, 16 * heads), nn.Linear(w, 16 * heads), nn.Linear(w, 32 * heads)
            self.none = nn.Parameter(torch.zeros(heads))                # (a head may look away from all of them)
        if kind == "deep":                                              # (it reads a second time, with what the first reading has told it)
            self.think = nn.Sequential(nn.Linear(w + heads * (48 + 32), w), nn.GELU(), nn.Linear(w, w))
            self.query2, self.key2, self.value2 = nn.Linear(w, 16 * heads), nn.Linear(w, 16 * heads), nn.Linear(w, 32 * heads)
            self.none2 = nn.Parameter(torch.zeros(heads))
        reads = w + 56 * (1 + 2 * sets) * skip
        self.last = nn.Sequential(nn.Linear(w + heads * (48 + 32) * attends, 2 * w), nn.GELU(), nn.Linear(2 * w, w), nn.GELU(), nn.Linear(reads, 96))
        self.form = nn.Linear(reads, 16)                                # (the geometry's corrections, from what the last layer reads)
        for m in (self.last[-1], self.form):                            # (untaught it corrects nothing)
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)
        self.reads = nn.Identity()                                      # (what the last layer reads passes here: `Asked`)
        self.register_buffer("axes", torch.zeros(self.rates, 2, reads + 1, reads + 1))                       # (gsclab.fcgs_sent_layer's, by rate and path; 0 until `measured_axes`)

    def forward(self, own, fea, rate, dec=None, other=None, off=None, change=None):
        """The correction [n, 56] (`bounded`) of the rows own [n, 56] (colours, geometry), fea [n] whether they took the fea path, rate [n] which rate they were coded at; their neighbours, set by set:
        dec [n, sets * K, 56], other [n, sets * K] their paths, off [n, sets * K, 3] where they lie from the row. change [2, width + 1, 56]: what the encoder sends for the scene, a matrix a path
        (gsclab.fcgs_sent_layer), which reads what the last layer reads."""
        n, mean, std = len(own), self.mean[rate], self.std[rate]
        x = (own - mean) / std
        known = [x, fea[:, None].float(), nn.functional.one_hot(rate, self.rates).float()]
        if not self.sets:
            h = self.own(torch.cat(known, 1))
            if self.kind == "dict":
                a = (self.query(h).view(n, 1, self.heads, 16) * self.key(self.entries).view(1, ENTRIES, self.heads, 16)).sum(-1) / 4
                a = torch.softmax(torch.cat([a, self.none.expand(n, 1, -1).to(a.dtype)], 1), 1)[:, :-1]
                h = torch.cat([h, torch.einsum("nkh,kc->nhc", a, self.tints.to(a.dtype)).flatten(1),
                               torch.einsum("nkh,khv->nhv", a, self.value(self.entries).view(ENTRIES, self.heads, 32)).flatten(1)], 1)
            return self.out(h, fea, rate, change, x if self.skip else None)
        size, far = own[:, 49:52].max(1, keepdim=True).values, off.norm(dim=-1)                          # (log scale)
        away_mean = far.view(n, self.sets, K).mean(2).clamp_min(1e-9)
        known.append((torch.log(away_mean) - size).clamp(-8, 8) / 4)
        away = (dec[..., :48] - own[:, None, :48]) / std[:, None, :48]
        geo = (dec[..., 48:] - mean[:, None, 48:]) / std[:, None, 48:]
        plain = plain_numbers(x, torch.cat([away, geo - x[:, None, 48:]], 2), self.sets) if self.skip or self.kind == "pooled" else None
        if self.kind == "pooled":
            return self.out(self.own(torch.cat([*known, plain[:, 56:]], 1)), fea, rate, change, plain if self.skip else None)
        h = self.own(torch.cat(known, 1))
        unit = away_mean.repeat_interleave(K, 1)
        kind = torch.eye(self.sets, device=own.device).repeat_interleave(K, 0).expand(n, -1, -1)
        t = self.token(torch.cat([away, geo, geo - x[:, None, 48:], other[..., None].float(), off / unit[..., None], torch.log(far.clamp_min(1e-9) / unit)[..., None].clamp(-8, 8),
                                  (torch.log(far.clamp_min(1e-9)) - size).clamp(-8, 8)[..., None] / 4, kind], -1))

        def read(query, key, value, none):
            a = (query(h).view(n, 1, self.heads, 16) * key(t).view(n, self.sets * K, self.heads, 16)).sum(-1) / 4
            a = torch.softmax(torch.cat([a, none.expand(n, 1, -1).to(a.dtype)], 1), 1)[:, :-1]
            return torch.cat([h, torch.einsum("nkh,nkc->nhc", a, away.to(a.dtype)).flatten(1),
                              torch.einsum("nkh,nkhv->nhv", a, value(t).view(n, self.sets * K, self.heads, 32)).flatten(1)], 1)

        got = read(self.query, self.key, self.value, self.none)
        if self.kind == "deep":
            h = h + self.think(got)
            got = read(self.query2, self.key2, self.value2, self.none2)
        return self.out(got, fea, rate, change, plain)

    def sizes(self, rate: int) -> torch.Tensor:
        """[2, 56]: what the coding took of the colours and of the geometry at the rate, by path."""
        return torch.cat([self.error[rate], self.shape[rate]], 1)

    def by_itself(self, x, fea, rate):
        """What the network's own last layer makes [n, 56] of what it reads [n, reads], not yet bounded."""
        o, g = self.last[-1](x).float(), self.form(x).float()
        return torch.where(fea[:, None], torch.cat([o[:, :48], g[:, :8]], 1), torch.cat([o[:, 48:], g[:, 8:]], 1)) * torch.cat([self.error, self.shape], 2)[rate, (~fea).long()]

    def out(self, h, fea, rate, change=None, beside=None):
        x = self.last[:-1](h)
        x = self.reads(x if beside is None else torch.cat([x, beside.to(x.dtype)], 1))
        by, unit, path = self.by_itself(x, fea, rate), torch.cat([self.error, self.shape], 2)[rate, (~fea).long()], fea[:, None]
        if change is not None:
            with torch.autocast(x.device.type, enabled=False):
                by = by + torch.where(path, x.float() @ change[0, :-1] + change[0, -1], x.float() @ change[1, :-1] + change[1, -1])
        return bounded(by, path, unit, self.step[rate][:, None])

    @torch.no_grad()
    def move(self, by: torch.Tensor):
        """The network's own last layer changed as by a change [2, reads + 1, 56] in units of `sizes`."""
        for m, here, k in ((self.last[-1], slice(0, 48), 48), (self.form, slice(48, 56), 8)):
            m.weight += torch.cat([by[0, :-1, here], by[1, :-1, here]], 1).T
            m.bias += torch.cat([by[0, -1, here], by[1, -1, here]])


def plain_numbers(x: torch.Tensor, away: torch.Tensor, sets: int) -> torch.Tensor:
    """[n, 56 (1 + 2 sets)]: the rows' own decoded numbers x [n, 56] and how the averages of their 4 and of their 32 nearest rows differ from them, set by set; away [n, sets * K, 56]: the rows' differences
    (all in the units of the numbers' spreads)."""
    away = away.view(len(x), sets, K, 56)
    return torch.cat([x, away[:, :, :4].mean(2).flatten(1), away.mean(2).flatten(1)], 1)


class Numbers(Restorer):
    """Nothing taught: what the last layer reads are the row's own decoded numbers (none), or these and how the averages of its 4 and of its 32 nearest rows differ from them, set by set (means): as many
    numbers as the networks give. By itself it corrects nothing; it is there for what the encoder sends (gsclab.fcgs_sent_layer)."""

    def __init__(self, units: dict, kind: str):
        nn.Module.__init__(self)
        for k in UNITS:
            self.register_buffer(k, units[k].clone())
        self.kind, self.sets, self.rates, self.width = kind, KINDS[kind], len(units["step"]), 56 * (1 + 2 * KINDS[kind])
        self.last, self.form = nn.Sequential(nn.Identity(), nn.Linear(self.width, 96)), nn.Linear(self.width, 16)
        for p in self.parameters():
            nn.init.zeros_(p)
        self.reads = nn.Identity()
        self.register_buffer("axes", torch.zeros(self.rates, 2, self.width + 1, self.width + 1))

    def forward(self, own, fea, rate, dec=None, other=None, off=None, change=None):
        x = (own - self.mean[rate]) / self.std[rate]
        return self.out(plain_numbers(x, (dec - own[:, None]) / self.std[rate][:, None], self.sets) if self.sets else x, fea, rate, change)


def made(state: dict, kind: str, device="cuda") -> Restorer:
    """A network of a checkpoint."""
    if kind in UNTAUGHT:
        net = Numbers({k: next(iter(state["nets"].values()))[k] for k in UNITS}, kind)
        if kind in state.get("axes", {}):
            net.axes.copy_(state["axes"][kind])
        return net.to(device).eval()
    s = state["nets"][kind]
    net = Restorer({k: s[k] for k in UNITS}, kind, state["width"], skip=s["form.weight"].shape[1] > state["width"])
    net.load_state_dict(s)
    return net.to(device).eval()


def begun(net: Restorer, s: dict):
    """The network with a checkpoint's weights; what a last layer with `skip` reads beyond those of one without counts nothing at first."""
    s, reads = dict(s), net.form.in_features
    for k in ("last.4.weight", "form.weight"):
        s[k] = nn.functional.pad(s[k], (0, reads - s[k].shape[1]))
    s["axes"] = torch.zeros_like(net.axes)
    net.load_state_dict(s)


def with_skip(net: Restorer, units: dict) -> Restorer:
    """The same network, whose last layer reads the decoded numbers, too: by itself it makes of them nothing, what the encoder sends can."""
    out = Restorer(units, net.kind, net.width, skip=True).to(net.step.device)
    begun(out, net.state_dict())
    return out.eval()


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
    del tree, none, order, place, along
    left = torch.empty(n, k, dtype=torch.int32, device=device)
    for i in range(0, n, 1 << 18):                                      # (piece by piece: for two million rows at once the counts and the mask's places take one and a half gigabytes)
        part = out[i: i + (1 << 18)]
        me = part == torch.arange(i, i + len(part), device=device, dtype=torch.int32)[:, None]
        me[~me.any(1), -1] = True                                       # (not among them, or many twins at one place: the farthest goes)
        me &= me.cumsum(1) == 1
        left[i: i + len(part)] = part[~me].view(len(part), k)
    return left


class Decoded:
    """A scene on the card as FCGS's decoder gives it at one rate (`rate`: its place among the networks'): `pos` [N, 3], `dec` [N, 48] (fp16) the colours, `geo` [N, 8], `fea` [N] whether a row took the
    fea path, `near` [N, sets * K] its neighbours; `own`, `own_geo` the uncompressed numbers in the same order."""

    turn = accurate = None                                              # (an excerpt's draws; the feq path's rows, once `random` has asked for them)
    change = {}                                                         # {kind of the network: what the encoder has sent for the scene}
    fits = {}                                                           # (the phase by rows: {name of the network: `Fitted`})

    def __init__(self, model, run, rate: int, xyz: torch.Tensor, fea: torch.Tensor, sets: int, device: str = "cuda"):
        from model.gpcc_utils import sorted_orig_voxels

        n, self.rate = len(xyz), rate
        self.pos, self.dec, self.geo = torch.empty(n, 3, device=device), torch.empty(n, 48, dtype=torch.half, device=device), torch.empty(n, 8, device=device)
        self.fea, self.near, self.own, self.own_geo = torch.empty(n, dtype=torch.bool, device=device), None, torch.empty_like(self.dec), torch.empty_like(self.geo)
        for a in range(0, n, fb.STEP):
            x, f = xyz[a: a + fb.STEP].to(device), fea[a: a + fb.STEP].to(device)
            pos, dec, mask = fr.reconstruct(model, x, f)
            here = slice(a, a + len(x))
            self.pos[here], self.dec[here], self.geo[here], self.fea[here] = pos, dec[:, :48].half(), dec[:, 48:], mask
            del dec, mask
            x, f = sorted_orig_voxels(x, f)
            torch.manual_seed(1)                                        # (FCGS's own order: fcgs_render.reconstruct)
            order = torch.randperm(len(x))
            assert torch.equal(x[order], pos)
            self.own[here], self.own_geo[here] = f[order, :48].half(), f[order, 48:]
            del x, f, pos
        if sets:
            self.search(run, sets)

    def search(self, run, sets: int):
        """The rows that the network reads beside each: `near`."""
        torch.cuda.empty_cache()                                        # (the decoder's large buffers go first: what stays here would hold them in pieces that nothing large fits in)
        among = torch.arange(len(self.pos), device=self.pos.device), (~self.fea).nonzero()[:, 0]
        self.near = torch.cat([nearest(run, self.pos, v if len(v) else among[0]) for v in among[: sets]], 1)

    # -------- the network's side
    def shown(self, net: Restorer, i: torch.Tensor) -> tuple:
        """What the network reads of the rows i (Restorer.forward)."""
        row = torch.cat([self.dec[i].float(), self.geo[i]], 1), self.fea[i], torch.full((len(i),), self.rate, device=i.device)
        if not net.sets:
            return row
        if net.kind == "random":                                        # (from the whole scene, set by set as the neighbours are; drawn anew at every pass)
            if self.accurate is None:
                self.accurate = (~self.fea).nonzero()[:, 0]
            near, feq = torch.randint(1 << 40, (len(i), net.sets, K), device=self.pos.device), self.accurate
            near = torch.cat([near[:, 0] % len(self.pos), feq[near[:, 1] % len(feq)] if len(feq) else near[:, 1] % len(self.pos)], 1)
        else:
            near = self.near[i, : net.sets * K].long()
        return *row, torch.cat([self.dec[near].float(), self.geo[near]], 2), self.fea[near], self.pos[near] - self.pos[i][:, None]

    def corrected(self, net: Restorer, i: torch.Tensor) -> torch.Tensor:
        """The network's corrections [n, 56] of the rows i, with what the encoder has sent for the scene."""
        return net(*self.shown(net, i), change=self.change.get(net.kind))

    @torch.no_grad()
    def all(self, net: Restorer, rows: torch.Tensor | None = None) -> torch.Tensor:
        """The corrections of all rows (or of the given ones; the others' are 0): [N, 56] (fp16)."""
        out = torch.zeros(len(self.pos), 56, dtype=torch.half, device=self.pos.device)
        for i in (torch.arange(len(self.pos), device=self.pos.device) if rows is None else rows).split(pieces(net)):
            with torch.autocast(self.pos.device.type, torch.float16, enabled=self.pos.device.type == "cuda"):
                got = self.corrected(net, i)
            out[i] = got.half()
        return out

    def better(self, net: Restorer) -> tuple[torch.Tensor, torch.Tensor]:
        """All rows' colours [N, 48] and geometry [N, 8] with the network's corrections."""
        more = self.all(net)
        return self.dec.float().add_(more[:, :48]), self.geo.float() + more[:, 48:]

    # -------- what the rows count, and rows drawn by it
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
        if self.turn is not None:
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
        s.pos, s.dec, s.geo, s.fea = self.pos[who], self.dec[who], self.geo[who].half(), self.fea[who]
        s.near, s.own, s.counts, s.eyes, s.size, s.turn, s.rate = None if near is None else place[near], self.own[rows], self.counts[rows], self.eyes, self.size, turn, self.rate
        return s

    def views(self, i: torch.Tensor) -> tuple:
        """For the errors of the rows i (`seen_errors`): the harmonics [n, V, 16] of the directions that the views see them from, what they count there [n, V], decoded and true colours [n, 48]."""
        w = self.counts[i]
        return harmonics(nn.functional.normalize(self.pos[i][:, None] - self.eyes, dim=-1)), w / w.sum(1, keepdim=True).sqrt().clamp_min(1e-15), self.dec[i].float(), self.own[i].float()


def pieces(net: Restorer) -> int:
    """Rows a pass without a graph takes."""
    return 4096 // max(1, net.sets)


def harmonics(way: torch.Tensor) -> torch.Tensor:
    """[..., 16]: 3DGS's spherical harmonics (its order and signs) of the unit directions [..., 3]."""
    x, y, z = way.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    c = (0.28209479177387814, 0.4886025119029199, 1.0925484305920792, 0.31539156525252005, 0.5462742152960396, 0.5900435899266435, 2.890611442640554, 0.4570457994644658, 0.3731763325901154,
         1.445305721320277)
    return torch.stack([torch.full_like(x, c[0]), -c[1] * y, c[1] * z, -c[1] * x, c[2] * x * y, -c[2] * y * z, c[3] * (2 * zz - xx - yy), -c[2] * x * z, c[4] * (xx - yy),
                        -c[5] * y * (3 * xx - yy), c[6] * x * y * z, -c[7] * y * (4 * zz - xx - yy), c[8] * z * (2 * zz - 3 * xx - 3 * yy), -c[7] * x * (4 * zz - xx - yy), c[9] * z * (xx - yy),
                        -c[5] * x * (xx - 3 * yy)], -1)


def draw(pos, geo, view: fr.View, colours=None, flat=None, radii: bool = False):
    """[3, H, W], as gsclab.fcgs_render.render; flat [N, 3]: plain colours in the place of the harmonics [N, 48]; radii: with [N] how many pixels each Gaussian reaches (0: the picture is the same without
    it)."""
    from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer

    device = pos.device
    wv, full, centre = fr.matrices(view, device)
    settings = GaussianRasterizationSettings(image_height=view.height, image_width=view.width, tanfovx=math.tan(view.fovx * 0.5), tanfovy=math.tan(view.fovy * 0.5), bg=torch.zeros(3, device=device),
                                             scale_modifier=1.0, viewmatrix=wv, projmatrix=full, sh_degree=3, campos=centre, prefiltered=False, debug=False)
    out = GaussianRasterizer(raster_settings=settings)(
        means3D=pos, means2D=torch.zeros_like(pos), shs=None if colours is None else colours.reshape(len(pos), 16, 3), colors_precomp=flat, opacities=torch.sigmoid(geo[:, 0:1]),
        scales=torch.exp(geo[:, 1:4]), rotations=nn.functional.normalize(geo[:, 4:8]), cov3D_precomp=None)
    return out if radii else out[0] if isinstance(out, tuple) else out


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
    return torch.stack([(draw(s.pos, s.geo, v, s.dec.float()).clamp(0, 1) - draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1)).pow(2).mean() for v in views]).mean().item()


# ---------------------------------------------------------------- learning by rows

def seen_errors(y, w, dec, true, more, plain: float = 0.01) -> torch.Tensor:
    """[n]: the squared error of the colours that the views see of each row once `more` [n, 48] is added to the decoded ones, by what it counts there (Decoded.views). The rasteriser takes a colour below 0
    as 0: what is wrong below it is not seen. plain: how much of the coefficients' own squared error is added."""
    see = lambda c: (torch.einsum("nvk,nkc->nvc", y, c.view(-1, 16, 3)) + 0.5).clamp_min(0)                                      # noqa: E731
    return ((see(dec + more) - see(true)).pow(2).sum(2) * w).sum(1) + plain * (dec + more - true).pow(2).sum(1) * w.sum(1)


class Asked:
    """What the last layers read of the rows that pass, while it is open: `read`."""

    def __init__(self, net: Restorer):
        self.read, self.net = [], net

    def __enter__(self):
        self.hook = self.net.reads.register_forward_pre_hook(lambda m, a: self.read.append(a[0].float()))
        return self.read

    def __exit__(self, *_):
        self.hook.remove()


class Fitted:
    """What the encoder would send for a scene's colours if the rows' own errors were what counts: the change of a network's last layer that is best, in the squares of the colours' numbers, for the rows
    drawn from the scene so far, every row by what it counts (`xx` [2, F, F], `xy` [2, F, 48]: the sums over them, by path). For the phase by rows: there it stands beside the network as the sent change does
    beside the finished one, so that the network learns what such a change needs to read. The sums fade: the network moves on."""

    FADE, HOLD, FIRST = 0.98, 0.003, 1 << 15             # what a step leaves of the sums; what holds the change back (a share of each number's own square); rows for the first sums

    def __init__(self, s: Decoded, net: Restorer):
        F, device = net.last[-1].in_features + 1, s.pos.device
        self.xx, self.xy = torch.zeros(2, F, F, device=device), torch.zeros(2, F, 48, device=device)
        with torch.no_grad(), Asked(net) as read:
            for i in s.drawn(self.FIRST).split(pieces(net)):
                with torch.autocast(device.type, torch.float16, enabled=device.type == "cuda"):
                    shown = s.shown(net, i)
                    net(*shown)
                    x = read.pop()
                    by = net.by_itself(x, *shown[1:3])
                self.add(x, s.own[i].float() - s.dec[i].float() - by[:, :48], s.fea[i], s.counts[i].sum(1).sqrt(), 1.0)

    @torch.no_grad()
    def add(self, x, left, fea, weight, fade: float = FADE):
        """Rows [n]: what the last layer read of them [n, F - 1], what the network by itself leaves of their colours' errors [n, 48], their paths, what they count."""
        x = nn.functional.pad(x, (0, 1), value=1.0)
        for p, here in enumerate((fea, ~fea)):
            of = x * (weight * here)[:, None]
            self.xx[p], self.xy[p] = fade * self.xx[p] + of.T @ x, fade * self.xy[p] + of.T @ left


@torch.no_grad()
def changes(fits: list) -> torch.Tensor:
    """[scenes, 2, F, 56]: each one's change (the geometry's columns 0)."""
    xx, xy = torch.stack([f.xx for f in fits]), torch.stack([f.xy for f in fits])
    size = torch.diagonal(xx, dim1=2, dim2=3).clamp_min(1e-12 * xx.abs().amax((2, 3))[..., None] + 1e-30).sqrt()                       # (every number read at one size)
    xx = xx / size[..., None] / size[:, :, None] + Fitted.HOLD * torch.eye(xx.shape[-1], device=xx.device)
    return nn.functional.pad(torch.cholesky_solve(xy / size[..., None], torch.linalg.cholesky_ex(xx)[0]) / size[..., None], (0, 8))


@torch.no_grad()
def follow(net: Restorer, name: str, scenes: list, asked: torch.Tensor):
    """The network's own last layer moved as `asked` [2, F, 56] (in units of `sizes`), and what stands beside it for the scenes moved back by as much: both together are what they were."""
    net.move(asked)
    for s in scenes:
        by = asked * net.sizes(s.rate)[:, None]
        if name in s.fits:
            s.fits[name].xy -= s.fits[name].xx @ by[..., :48]
        if name in s.change:
            s.change = {**s.change, name: s.change[name] - by}


def row_step(nets: dict, scenes: list, rows: int, fitted: bool = False) -> dict:
    """The slopes of the rows' own errors, added to each network's: as many rows of every scene, each scene's errors in units of its decoder's. {"decoded": what these rows count without a correction,
    name: with each network's (tensors)}. fitted: with every scene's own change of the last layer in place (`Fitted`, from the rows of the steps before; these rows are added to it after they were asked)."""
    drawn = [(s, s.drawn(rows // len(scenes))) for s in scenes]
    with torch.no_grad():
        views = [torch.cat(v) for v in zip(*(s.views(i) for s, i in drawn))]
        unit = torch.cat([s.size.expand(len(i)) for s, i in drawn])
        out = {"decoded": (seen_errors(*views, torch.zeros_like(views[2])) / unit).mean()}
    for name, net in nets.items():
        shown = [torch.cat(v) for v in zip(*(s.shown(net, i) for s, i in drawn))]
        with Asked(net) as read, torch.autocast(unit.device.type, torch.bfloat16, enabled=unit.device.type == "cuda"):
            more = net(*shown)
        if fitted:
            x, fea, rate = read[0], shown[1], shown[2]
            for s, _ in drawn:
                if name not in s.fits:
                    s.fits = {**s.fits, name: Fitted(s, net)}
            by, d = net.by_itself(x, fea, rate), changes([s.fits[name] for s, _ in drawn])
            of = x.view(len(drawn), -1, x.shape[1])
            own = torch.where(fea[:, None], *((of @ d[:, p, :-1] + d[:, p, -1:]).flatten(0, 1) for p in (0, 1)))
            more = bounded(by + own, fea[:, None], torch.cat([net.error, net.shape], 2)[rate, (~fea).long()], net.step[rate][:, None])
        error = (seen_errors(*views, more[:, :48]) / unit).mean()        # (what the rounding does to a row's geometry cannot be told from the row: it is learnt from pictures alone)
        error.backward()
        out[name] = error.detach()
        if fitted:
            left, count = views[3] - views[2] - by[:, :48].detach(), views[1].sum(1)
            for k, (s, i) in enumerate(drawn):
                here = slice(k * len(i), (k + 1) * len(i))
                s.fits[name].add(x[here].detach(), left[here], fea[here], count[here])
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
        path = (~s.fea[lit[: m]]).long()
    for name, net in nets.items():
        now = torch.cat([dec, geo], 1)
        with torch.no_grad(), torch.autocast("cuda", torch.float16):
            for a in range(0, m, pieces(net)):
                b = min(m, a + pieces(net))
                now[a: b] += s.corrected(net, lit[a: b])
        now.requires_grad_(True)
        error = (draw(pos, now[:, 48:], view, now[:, :48])[:, y, x].clamp(0, 1) - want).pow(2).mean()
        slope = torch.autograd.grad(error / (base + FLOOR), now)[0]
        out[name] = error.detach()
        with torch.no_grad():
            chance = (slope[: m] * net.sizes(s.rate)[path]).norm(dim=1).double() + 1e-300
            along = chance.cumsum(0)
            j = torch.searchsorted(along, torch.rand(rows, device=pos.device, dtype=torch.float64) * along[-1]).clamp_max(m - 1)
            weight = (along[-1] / chance[j]).float()
        with torch.autocast("cuda", torch.bfloat16):
            more = s.corrected(net, lit[j])
        ((slope[j] * more).sum(1) * weight).mean().backward()
    return out


def sent(s: Decoded, nets: dict, views: list, steps: int, lr: float, base: float, noise: float, gen: torch.Generator) -> dict:
    """What the encoder would send for the scene, for each network as it is now (gsclab.fcgs_sent_layer); noise: the step of the integers, as noise of that width."""
    out = {}
    for net in nets.values():
        layer = Layer(s, net)
        z = layer.solve(views, steps, lr, base)
        out[net.kind] = layer.matrices(z + noise * (torch.rand(z.shape, device=z.device, generator=gen) - 0.5))
        del layer, z
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- scenes

def training_views(ply: Path) -> list:
    """The cameras that a scene's 3DGS was fitted to (gsclab.fcgs_rate_quality.views_of: the others)."""
    from . import dl3dv_imgs as di
    from . import standard_scenes as ss

    name = scene_id(ply)
    if name in ss.SCENES:
        return fr.views(ss.scene_dir(name), "train", ss.protocol(name)["images"])
    return fr.views(di.scene_dir(ply.parents[3].name, name), "train")


class Coming:
    """Training scenes in a drawn order, read ahead by a thread: (scene's name, positions, numbers, its training views)."""

    def __init__(self, plys: list[Path], rng: np.random.Generator, count: int):
        self.order = [p for _ in range(-(-count // len(plys))) for p in (plys[k] for k in rng.permutation(len(plys)))][: count]
        self.reader, self.next, self.at = ThreadPoolExecutor(1), None, 0

    @staticmethod
    def read(ply: Path) -> tuple:
        return scene_id(ply), *fb.read_gaussians_cpu(ply), training_views(ply)

    def ask(self):
        if self.next is None and self.at < len(self.order):
            self.next, self.at = self.reader.submit(self.read, self.order[self.at]), self.at + 1

    def take(self) -> tuple:
        self.ask()
        got, self.next = self.next.result(), None
        self.ask()
        return got

    def taken(self) -> int:
        return self.at - (self.next is not None)

    def close(self):
        self.reader.shutdown(wait=False, cancel_futures=True)


def varied(xyz: torch.Tensor, fea: torch.Tensor, vs: list, rng: np.random.Generator) -> tuple:
    """The scene as it could have been as well: mirrored along any of its axes, in half the cases its three colours exchanged, a little lighter or darker, each colour by itself too. FCGS codes what comes
    out, so the errors are its own. The views are mirrored with the scene: they show the same picture, mirrored nowhere, in the new colours."""
    flip = rng.integers(0, 2, 3) * 2 - 1
    F = torch.tensor(flip, dtype=fea.dtype)
    way = nn.functional.normalize(torch.randn(64, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)), dim=1)
    sign = (harmonics(way * F) * harmonics(way)).sum(0).sign().to(fea.dtype)                                  # (every harmonic is even or odd in each axis)
    order = torch.from_numpy(rng.permutation(3) if rng.random() < 0.5 else np.arange(3))
    gain = torch.tensor(np.exp(rng.normal(0, 0.15) + rng.normal(0, 0.1, 3)), dtype=fea.dtype)
    colours = fea[:, :48].view(-1, 16, 3)[:, :, order] * (sign[:, None] * gain)
    colours[:, 0] += 0.5 * (gain - 1) / harmonics(way)[0, 0].item()                                           # (a colour is 0.5 + its harmonics)
    turn = torch.tensor([1, *(flip * flip.prod())], dtype=fea.dtype)                                          # (a mirror does to an ellipsoid what a half turn does)
    return xyz * F, torch.cat([colours.flatten(1), fea[:, 48:52], fea[:, 52:56] * turn], 1), [dataclasses.replace(v, R=np.diag(flip).astype(v.R.dtype) @ v.R) for v in vs]


def smaller(plys: list[Path], million: float) -> list[Path]:
    return [p for p in plys if p.stat().st_size < million * 248e6]


def spread(views: list, many: int, phase: float = 0.0) -> list:
    """So many of them, evenly along the list (some twice where there are too few); phase: where in its stretch each lies, 0 to 1."""
    return [views[min(len(views) - 1, int((k + phase) * len(views) / many))] for k in range(many)]


def measured_units(models: list, run, plys: list[Path], views: int = 8) -> dict:
    """The network's units, by rate, from some training scenes: means and spreads of the decoded numbers over the rows, the sizes of what the coding took, by path, each row by what it counts in pictures,
    and the feq path's steps."""
    R = len(models)
    one, two, many = torch.zeros(R, 56, dtype=torch.float64), torch.zeros(R, 56, dtype=torch.float64), 0
    wrong, weight = torch.zeros(R, 2, 56, dtype=torch.float64), torch.zeros(R, 2, 1, dtype=torch.float64)
    coming = Coming(plys, np.random.default_rng(0), len(plys))
    for k in range(len(plys)):
        _, xyz, fea, vs = coming.take()
        many += len(xyz)
        for r, model in enumerate(models):
            s = Decoded(model, run, r, xyz, fea, 0)
            gen = torch.Generator("cuda").manual_seed(k)
            w = sum(light(s.pos, s.geo, v, gen) for v in spread(vs, views)).double()
            w = w / w.mean().clamp_min(1e-30)
            for i in torch.arange(len(s.pos), device="cuda").split(1 << 18):
                x = torch.cat([s.dec[i].double(), s.geo[i].double()], 1)
                one[r], two[r] = one[r] + x.sum(0).cpu(), two[r] + x.pow(2).sum(0).cpu()
                e = torch.cat([s.own[i].double() - s.dec[i].double(), s.own_geo[i].double() - s.geo[i].double()], 1).pow(2) * w[i][:, None]
                for p, here in enumerate((s.fea[i], ~s.fea[i])):
                    wrong[r, p] += e[here].sum(0).cpu()
                    weight[r, p] += w[i][here].sum().cpu()
            del s, w
            torch.cuda.empty_cache()
    coming.close()
    mean, size = one / many, (wrong / weight.clamp_min(1e-30)).sqrt().float()
    return {"mean": mean.float(), "std": (two / many - mean.pow(2)).clamp_min(1e-8).sqrt().float(), "error": size[..., :48].clone(), "shape": size[..., 48:].clone(), "step": torch.tensor([step_of(m) for m in models])}


@torch.no_grad()
def measured_axes(nets: dict, models: list, run, plys: list[Path], rows: int = 1 << 13):
    """Every network's `axes`: from the mean products of what its last layer reads, by rate and path, over `rows` rows of each of some training scenes, every scene counted alike."""
    total = {k: torch.zeros(len(models), 2, *net.axes.shape[2:], dtype=torch.float64, device=net.axes.device) for k, net in nets.items()}
    for ply in plys:
        xyz, fea = fb.read_gaussians_cpu(ply)
        for r, model in enumerate(models):
            s = Decoded(model, run, r, xyz, fea, max(net.sets for net in nets.values()))
            for k, net in nets.items():
                _, (cut, n), x, _ = features(s, net, rows)
                for p, h in enumerate((x[: cut], x[cut: n])):
                    if len(h):
                        total[k][r, p] += moment(h) / len(plys)
            del s
            torch.cuda.empty_cache()
    for k, net in nets.items():
        net.axes.copy_(torch.stack([torch.stack([axes_of(m) for m in by_path]) for by_path in total[k]]))


# ---------------------------------------------------------------- judging

@torch.no_grad()
def left(errors: list, before: list) -> float:
    """How much of the pictures' error is left: the geometric mean over the views of errors / before. (Where a few rows close to the camera spoil a view of the uncompressed scene itself, a picture that stands
    farther from that view may stand closer to the photograph: such a view must not carry the mean away. PSNR takes the mean of logarithms, too.)"""
    return math.exp(sum(math.log((a + 1e-9) / (b + 1e-9)) for a, b in zip(errors, before, strict=True)) / len(before))


@torch.no_grad()
def fine_pictures(pos, geo, vs: list, colours) -> list:
    """The views' pictures [3, H, W] in 16 bits a number, on the CPU. (Pictures rounded to 8 bits bring 1.3e-6 each into a squared difference: at the finest rate that counts.)"""
    return [(fr.render(pos, geo, v, colours).clamp(0, 1) * 65535).round().to(torch.int32).to(torch.uint16).cpu() for v in vs]


def judged(s: Decoded, colours: dict, vs: list, whole: tuple = (), with_lpips: bool = False, want: list | None = None) -> dict:
    """{name: {"error": the pictures' squared error against the uncompressed scene's ("errors": view by view), both as they are drawn, "psnr": against the photographs, of the pictures rounded to 8 bits}} over
    the views, for each of `colours` {name: a function that gives the colours [N, 48], or these and the geometry [N, 8]}. whole: names of which SSIM (and LPIPS) are taken too, and every view's PSNR
    (gsclab.fcgs_render.scores). want: the uncompressed scene's pictures (`fine_pictures`, or 8 bits), where they are there."""
    want = fine_pictures(s.pos, s.own_geo, vs, s.own.float()) if want is None else want
    with ThreadPoolExecutor(4) as reading:                              # (the photographs, read once for all that are judged by them; they stay in main memory)
        photographs = list(reading.map(lambda v: fr.image(v, "cpu"), vs))
    out = {}
    for name, make in colours.items():
        c = make()
        c, geo = c if isinstance(c, tuple) else (c, s.geo)
        shown, errors = [], []
        for v, w in zip(vs, want, strict=True):
            with torch.no_grad():
                r = fr.render(s.pos, geo, v, c).clamp(0, 1)
            errors.append((r - w.cuda().float() / (255 if w.dtype == torch.uint8 else 65535)).pow(2).mean())
            shown.append((r * 255).round().to(torch.uint8).cpu())
        del c, geo, r
        errors = torch.stack(errors).tolist()
        assert all(map(math.isfinite, errors)), f"{name}: a picture holds numbers that are not finite"
        error = {"error": sum(errors) / len(errors), "errors": [float(f"{v:.4g}") for v in errors]}
        if name in whole:
            torch.cuda.empty_cache()
            out[name] = {**error, **fr.scores(shown, vs, with_lpips=with_lpips, photographs=photographs)}
        else:
            out[name] = {**error, "psnr": sum(fr.psnr(a.to("cuda").float() / 255, b.to("cuda")) for a, b in zip(shown, photographs, strict=True)) / len(vs)}
    return out


def on_dev(nets: dict, models: list, run, plys: list[Path], most_views: int) -> dict:
    """{rate's place: {scene: {name: [the pictures' error, % of the decoder's own gone or come (`left`); PSNR's gain in dB]}}}."""
    from .fcgs_rate_quality import views_of

    out, sets = {r: {} for r in range(len(models))}, max(net.sets for net in nets.values())
    for ply in plys:
        xyz, fea = fb.read_gaussians_cpu(ply)
        vs, want = views_of(ply), None
        vs = vs[:: max(1, -(-len(vs) // most_views))]
        for r, model in enumerate(models):
            torch.cuda.empty_cache()
            s = Decoded(model, run, r, xyz, fea, sets)
            want = fine_pictures(s.pos, s.own_geo, vs, s.own.float()) if want is None else want                  # (the uncompressed scene: the same at every rate)
            got = judged(s, {"": lambda: s.dec.float(), **{k: (lambda n=n: s.better(n)) for k, n in nets.items()}}, vs, want=want)
            out[r][scene_id(ply)[:12]] = {k: [round(100 * (left(v["errors"], got[""]["errors"]) - 1), 3), round(v["psnr"] - got[""]["psnr"], 4)] for k, v in got.items() if k}
            del s
    torch.cuda.empty_cache()
    return out


def mean_of(judgement: dict, name: str) -> tuple[float, float]:
    return tuple(sum(r[name][k] for r in judgement.values()) / len(judgement) for k in (0, 1))


# ---------------------------------------------------------------- the runs

def leave(path: Path, k: int, nets: dict, means: dict, opts: dict, plans: list, rng, gen, coming: Coming, turns: list, seconds: float):
    """A training as it stands after k steps, for `come_back`: everything but the scenes on the card."""
    state = {"k": k, "nets": {n: net.state_dict() for n, net in nets.items()}, "means": {n: net.state_dict() for n, net in means.items()}, "opts": {n: opt.state_dict() for n, opt in opts.items()},
             "plans": [plan.state_dict() for plan in plans], "rng": rng.bit_generator.state, "gen": gen.get_state(), "taken": coming.taken(), "turns": [int(v) for v in turns], "seconds": seconds,
             "order": [scene_id(p) for p in coming.order]}
    torch.save(state, path.with_suffix(".tmp"))
    os.replace(path.with_suffix(".tmp"), path)


def come_back(path: Path, nets: dict, means: dict, opts: dict, plans: list, rng, gen, coming: Coming) -> tuple[int, list, float]:
    """-> (steps behind, rates left of the round, seconds): the training goes on with the scenes that would have come next. (Not the same training to the bit: the scenes that lay on the card are gone.)"""
    state = torch.load(path, map_location="cpu", weights_only=False)
    assert state["order"] == [scene_id(p) for p in coming.order], "the saved training drew its scenes in another order"
    for name, net in nets.items():
        net.load_state_dict(state["nets"][name])
        means[name].load_state_dict(state["means"][name])
        opts[name].load_state_dict(state["opts"][name])
    for plan, was in zip(plans, state["plans"], strict=True):
        plan.load_state_dict(was)
    rng.bit_generator.state = state["rng"]
    gen.set_state(state["gen"])
    coming.at = state["taken"]
    return state["k"], state["turns"], state["seconds"]


def train(cfg: dict) -> dict:
    """The networks `kinds` for the rates `rates`, side by side. A stopped training goes on from its last save (`save_every`), with new scenes on the card."""
    from .fcgs_rapid_near import program

    out, rates, seed, steps = Path(cfg["data.model_path"]), [float(v) for v in str(cfg["rates"]).split(",")], int(cfg["seed"]), int(cfg["steps"])
    out.mkdir(parents=True, exist_ok=True)
    models, run = [fb.codec(lam) for lam in rates], program("cuda")
    s = splits()
    plys, dev = smaller(s["train"], float(cfg["most_million"])), sorted(s["dev"], key=lambda p: p.stat().st_size)
    fit = int(cfg.get("fit_steps") or 0)                                # (steps by which every scene's own change of the last layer is solved before the phase by pictures learns from it)
    known = Path(cfg["units"])
    if known.exists():
        units = torch.load(known, map_location="cpu", weights_only=True)
    else:
        units = {**measured_units(models, run, plys[: int(cfg["unit_scenes"])]), "rates": rates}
        known.parent.mkdir(parents=True, exist_ok=True)
        torch.save(units, known.with_suffix(f".{os.getpid()}.tmp"))
        os.replace(known.with_suffix(f".{os.getpid()}.tmp"), known)
    assert units["rates"] == rates, (units["rates"], rates)
    torch.manual_seed(seed)
    kinds, width, skip = str(cfg["kinds"]).split(","), int(cfg["width"]), str(cfg["skip"]).lower()
    assert skip in ("true", "false", "after"), skip
    sets, nets = max(KINDS[k] for k in kinds), {k: Restorer(units, k, width, skip=skip == "true").cuda() for k in kinds}
    if cfg.get("start"):
        was = torch.load(cfg["start"], map_location="cpu", weights_only=False)
        assert was["rates"] == rates and was["width"] == width, (was["rates"], was["width"])
        for k, net in nets.items():
            begun(net, was["nets"][k])
    means = {k: copy.deepcopy(net).eval() for k, net in nets.items()}   # (running averages of the weights: what is judged and kept)
    plain = {k: Numbers(units, k).cuda() for k in UNTAUGHT}
    opts = {k: torch.optim.AdamW(net.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"])) for k, net in nets.items()}
    plans = [torch.optim.lr_scheduler.OneCycleLR(opt, float(cfg["lr"]), total_steps=steps, pct_start=float(cfg["rise"])) for opt in opts.values()]
    rows, tile, tiles, by_rows, many = (int(cfg[k]) for k in ("rows", "tile", "tiles", "row_steps", "row_views"))
    rng, gen, vary = np.random.default_rng([103, seed]), torch.Generator("cuda").manual_seed(seed), np.random.default_rng([104, seed]) if cfg["vary"] else None
    phases = {True: (int(cfg["row_visit"]), int(cfg["row_held"])), False: (int(cfg["visit"]), int(cfg["held"]))}                   # (steps between two new scenes, scenes on the card)
    coming = Coming(plys, rng, sum(-(-n // phases[p][0]) + 9 * phases[p][1] for p, n in ((True, by_rows), (False, steps - by_rows))))           # (every coming back takes a card full of them)
    held, seen, turns, solved, fetching, waiting, t0, behind = [], [], [], 0, 0.0, 0.0, time.time(), 0
    if (out / "state.pt").exists():
        behind, turns, before = come_back(out / "state.pt", nets, means, opts, plans, rng, gen, coming)
        t0 -= before
        print(f"[restorer] goes on after step {behind} ({before:.0f} s of training)", flush=True)
    print(f"[restorer] {len(plys)} training scenes under {cfg['most_million']} M Gaussians, {', '.join(f'{k} {sum(p.numel() for p in net.parameters())}' for k, net in nets.items())} numbers, "
          f"the feq path's steps {[round(v, 4) for v in units['step'].tolist()]}", flush=True)

    def log(record: dict, told: bool = True):
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        if told:
            print(f"[train] {json.dumps(record)}; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)

    def keep():
        state = {"nets": {k: {n: v.cpu() for n, v in net.state_dict().items()} for k, net in means.items()}, "axes": {k: net.axes.cpu() for k, net in plain.items()}, "rates": rates, "width": width,
                 "seed": seed, "cfg": cfg}
        torch.save(state, out / "checkpoint.tmp")
        os.replace(out / "checkpoint.tmp", out / "checkpoint.pt")

    def curve(plys_: list[Path], step: int) -> dict:
        got = on_dev(means, models, run, plys_, int(cfg["curve_views"]))
        log({"iteration": step, **{f"test_{what}_{k}_{lam}": mean_of(got[r], k)[i] for k in kinds for r, lam in enumerate(rates) for i, what in enumerate(("error", "psnr_gain"))}, "seconds": round(time.time() - t0)})
        return got

    kept = (out / "metrics.jsonl").read_text().splitlines() if behind else []
    (out / "metrics.jsonl").write_text("".join(f"{line}\n" for line in kept if json.loads(line)["iteration"] <= behind))
    for k in range(behind, steps):
        visit, hold = phases[k < by_rows]
        if k == by_rows:                                                # (what the rows' phase holds of its scenes draws no picture)
            seen.clear()
            held.clear()
        if k in (behind, by_rows):                                      # (where the scenes' changes stand beside the networks' own last layers, these follow them: `follow`)
            for net in nets.values():
                for m in (net.last[-1], net.form):
                    m.requires_grad_(not (cfg["row_fit"] if k < by_rows else fit))
        t1 = time.time()
        while len(held) < hold or (k % visit == 0 and k and not held[-1]["came"] == k):                    # (a new scene in the place of the oldest)
            if len(held) >= hold:
                if k < by_rows and cfg["row_fit"]:                      # (the networks' own last layers follow what the scenes on the card ask for)
                    for name, net in nets.items():
                        there = [h["scene"] for h in held if name in h["scene"].fits]
                        asked = [d / net.sizes(s_.rate)[:, None] for d, s_ in zip(changes([s_.fits[name] for s_ in there]), there)]
                        follow(net, name, there, float(cfg["row_follow"]) * torch.stack(asked).mean(0))
                held.pop(0)
            torch.cuda.empty_cache()
            turns = turns or list(rng.permutation(len(rates)))          # (every rate as often as the others)
            rate, t2 = int(turns.pop()), time.time()
            name, xyz, fea, vs = coming.take()
            waiting += time.time() - t2
            if vary is not None:
                xyz, fea, vs = varied(xyz, fea, vs, vary)
            new = Decoded(models[rate], run, rate, xyz, fea, sets)
            if k < by_rows:
                new.count(spread(vs, many, float(rng.random())), gen)
                new = new.excerpt(int(cfg["row_draws"]))
            held.append({"scene": new, "views": vs, "came": k, "base": None if k < by_rows else decoder_error(new, spread(vs, 6))})
            if fit and k >= by_rows:
                new.change = sent(new, nets, along_the_way(vs, fit, int(rng.integers(1 << 31))), fit, float(cfg["fit_lr"]), held[-1]["base"] + FLOOR, float(cfg["fit_noise"]), gen)
                solved += 1
                for name, net in nets.items():
                    follow(net, name, [h["scene"] for h in held], max(float(cfg["follow"]), 1 / (solved + 5)) * new.change[name] / net.sizes(rate)[:, None])
            del xyz, fea, new
        fetching += time.time() - t1
        for opt in opts.values():
            opt.zero_grad(set_to_none=True)
        if k < by_rows:
            seen.append(row_step(nets, [held[j]["scene"] for j in rng.permutation(hold)[: int(cfg["row_mixed"])]], rows, bool(cfg["row_fit"])))
        for _ in range(0 if k < by_rows else tiles):
            h = held[int(rng.integers(hold))]
            v = h["views"][int(rng.integers(len(h["views"])))]
            y, x = (int(rng.integers(max(1, side - tile + 1))) for side in (v.height, v.width))
            got = picture_step(nets, h["scene"], v, rows // tiles, h["base"], (slice(y, y + tile), slice(x, x + tile)), float(cfg["share"]), measure=k % 4 == 0)
            del h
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
        if (k + 1) % 100 == 0 and seen:
            last = {n: torch.stack([torch.as_tensor(g[n], dtype=torch.float32, device="cuda") for g in seen]).mean().item() for n in seen[0]}
            seen.clear()
            log({"iteration": k + 1, **{f"error_{n}": 100 * (last[n] / last["decoded"] - 1) for n in kinds}, **{n: last[n] for n in ("rows", "lit") if n in last}, "seconds": round(time.time() - t0),
                 "seconds_for_scenes": round(fetching), "seconds_for_the_disk": round(waiting)}, told=False)
        if (k + 1) % int(cfg["curve_every"]) == 0 and k + 1 < steps:
            keep()
            curve(dev[: int(cfg["curve_scenes"])], k + 1)
        if (k + 1) % int(cfg["save_every"]) == 0:
            leave(out / "state.pt", k + 1, nets, means, opts, plans, rng, gen, coming, turns, time.time() - t0)
    coming.close()
    held.clear()
    torch.cuda.empty_cache()
    if skip == "after":
        means = {k: with_skip(net, units) for k, net in means.items()}
    keep()
    measured_axes({**means, **plain}, models, run, plys[: int(cfg["unit_scenes"])])
    keep()
    took = round(time.time() - t0)
    got = curve(smaller(dev, float(cfg["dev_million"])), steps)
    return {**{f"{k}_{lam}": dict(zip(("error", "psnr_gain"), mean_of(got[r], k))) for k in kinds for r, lam in enumerate(rates)}, "scenes": {str(lam): got[r] for r, lam in enumerate(rates)},
            "training_seconds": took}


def quality(cfg: dict) -> dict:
    """The test views of a set of scenes (`official/4`: every fourth) at one rate, `fcgs` (as decoded) and per arm: `arms` {name: {"net": a checkpoint, "kind": which of its networks, "layer": true: the
    encoder solves the scene's own last layer and sends it, "bare": true: `<name>_bare` as well, the same network with nothing sent}}; `layer`: how it is solved (gsclab.fcgs_sent_layer: `steps`, `lr` and
    `own` of Layer.solve, on all training views; as many boxes as leave so many rows for `each` row of their matrices; the means of the integers' steps that Layer.sent chooses from, `at`, on so many `views`, for a scene whose file
    has `a_gaussian` bytes a Gaussian, by the networks' rates); `whole`: the arms of which SSIM and LPIPS are taken too (beside `fcgs`); `scene`: only the scenes whose names begin so (a comma between two);
    `times`: the search for the neighbours is timed by itself too; `layers`: the folder of another run whose sent layers are read in the place of solving them (what a decoder does)."""
    from . import main_memory
    from .fcgs_combined_train import plys_of
    from .fcgs_rapid_near import program
    from .fcgs_rate_quality import views_of
    from .scene_store import SceneStore

    out, lam, arms, how = Path(cfg["data.model_path"]), float(cfg["lam"]), dict(cfg["arms"]), dict(cfg["layer"])
    out.mkdir(parents=True, exist_ok=True)
    model, run = fb.codec(lam), program("cuda")
    of, _, every = str(cfg["scene_set"]).partition("/")
    plys, whole = plys_of(of)[:: int(every or 1)], ("fcgs", *(a for a in str(cfg.get("whole") or "").split(",") if a))
    if cfg.get("scene"):
        plys = [p for p in plys if scene_id(p).startswith(tuple(str(cfg["scene"]).split(",")))]
    plys = sorted(plys, key=lambda p: p.stat().st_size)                 # (a run stopped for want of room by the largest scenes goes on with more of it: the others are done by then)
    assert plys and set(whole) <= {"fcgs", *arms}, (len(plys), whole)
    files = sorted({str(a["net"]) for a in arms.values()})
    states = {f: torch.load(f, map_location="cpu", weights_only=False) for f in files}
    rate, = {s["rates"].index(lam) for s in states.values()}
    nets = {name: made(states[str(a["net"])], str(a["kind"])) for name, a in arms.items()}
    store, sets = SceneStore(out, cfg, plys, [fb.FCGS_ROOT / "checkpoints" / f"checkpoint_{lam}.pkl", *files]), max(n.sets for n in nets.values())
    sending = Path(cfg.get("layers") or out / "layers")
    sending.mkdir(parents=True, exist_ok=True)
    for k, ply in enumerate(plys, 1):
        if store.has(ply):
            continue
        main_memory.wait_for(1.0 + 1.0 * ply.stat().st_size / 248e6, f"the restored pictures of {scene_id(ply)[:12]}")
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        s = Decoded(model, run, rate, *fb.read_gaussians_cpu(ply), sets)
        rec = {"gaussians": len(s.pos), "fea": int(s.fea.sum()), "seconds": {"decoding and neighbours": round(time.time() - t0, 2)}}
        if cfg.get("times"):                                            # (the search alone, once more: what a decoder adds is this and the network's own seconds)
            torch.cuda.synchronize()
            t1 = time.time()
            s.search(run, sets)
            torch.cuda.synchronize()
            rec["seconds"]["neighbours"] = round(time.time() - t1, 2)

        layers, near = {}, None if s.near is None else s.near.cpu()

        def features_of(name: str) -> Layer:
            if name not in layers:
                layers[name], s.near = Layer(s, nets[name], many_for(len(s.pos), nets[name].last[-1].in_features + 1, float(how["each"]))), None         # (nobody reads the neighbours while a layer is solved: they wait in the main memory)
            return layers[name]

        def corrected(name: str, bare: bool) -> tuple:
            t1 = time.time()
            if s.near is None and near is not None and name not in layers:
                s.near = near.cuda()
            if not arms[name].get("layer"):
                got = s.better(nets[name])
            else:
                layer = features_of(name)
                if bare:
                    d = layer.corrections(layer.none())
                else:
                    file = sending / f"{scene_id(ply)}_{name}.bin"
                    if not cfg.get("layers"):
                        views = training_views(ply)
                        z = layer.solve(views, int(how["steps"]), float(how["lr"]), decoder_error(s, spread(views, 8)) + FLOOR, own=float(how["own"]))
                        size = len(s.pos) * float(str(how["a_gaussian"]).split(",")[rate])
                        codes, tried = layer.sent(z, spread(views, int(how["views"])), size, tuple(map(float, str(how["at"]).split(","))))
                        file.write_bytes(codes)
                        rec.setdefault("tried", {})[name] = tried
                        del z
                        torch.cuda.synchronize()
                        rec["seconds"][f"{name}, solving"], t1 = round(time.time() - t1, 2), time.time()
                    codes = file.read_bytes()
                    rec.setdefault("bytes", {})[name], rec.setdefault("digests", {})[name] = len(codes), hashlib.sha256(codes).hexdigest()
                    d = layer.corrections(read(codes, layer.turn.shape[1]))
                    del layers[name], layer
                got = s.dec.float() + d[:, :48], s.geo + d[:, 48:]
            torch.cuda.synchronize()
            rec["seconds"][name + "_bare" * bare] = round(time.time() - t1, 2)
            return got

        made_by = {a + "_bare" * bare: (lambda a=a, bare=bare: corrected(a, bare)) for a, words in arms.items() for bare in ((True, False) if words.get("bare") else (False,))}
        got = judged(s, {"fcgs": lambda: s.dec.float(), **made_by}, views_of(ply), whole, bool(cfg.get("lpips", True)))
        rec |= {"arms": got, "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), "wall_seconds": round(time.time() - t0, 1)}
        store.keep(ply, rec)
        del s
        torch.cuda.empty_cache()
        print(f"[restored] {scene_id(ply)[:12]}: {rec['gaussians']} Gaussians, PSNR {got['fcgs']['psnr']:.3f}, " + ", ".join(
            f"{a} {got[a]['psnr'] - got['fcgs']['psnr']:+.4f} ({100 * (left(got[a]['errors'], got['fcgs']['errors']) - 1):+.1f} %)" + (f", {rec['bytes'][a]} bytes" if a in rec.get("bytes", {}) else "") for a in made_by) + f", {rec['wall_seconds']} s, peak {rec['peak_gib']} GiB", flush=True)
        with (out / "metrics.jsonl").open("a") as f:
            f.write(json.dumps({"iteration": k, **{f"test_psnr_gain_{a}": got[a]["psnr"] - got["fcgs"]["psnr"] for a in made_by}}) + "\n")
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
