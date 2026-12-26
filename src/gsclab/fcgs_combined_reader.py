"""The reader of E091 (gsclab.fcgs_error_memory.Reader) that also infers the source of a copy from the row's own symbols decoded
before (E086's idea, gsclab.fcgs_posterior). E091's hand probe 1: the two gains add up, the weights updated by the row's symbols
should choose the errors that are read as well as the copies, and the evidence is better taken under the corrected mixture than
under M's own. So the head is passed twice.

A row's live channels are coded in blocks (`Order`: every channel group in turn, inside it E086's blocks, feq 4 channels, geo 2;
fea one block per group, which asks nothing new of the decoder).

    first pass   E091's mixture (it reads no symbol of the row). For every candidate k and channel c it gives the likelihood the
                 decoded symbol x_c has if the row copies k:

                     L_kc = log((1 - A'_c) FM'_c(x_c) + A'_c N(x_c; centre_kc, h'_c)),

                 A', FM', centre and h' as the pass corrects them.
    second pass  the coded mixture of block b. Every range r of the reader (M's 16 copies, the 16 and the 64 nearest, the
                 attentions) weighs its candidates by

                     u_rk(b)  prop. to  u_rk exp(sum_{c decoded before b} T_rbc L_kc),

                 T learnt per range, block and channel from E086's temperature 0.5 on. Four numbers of the row so far join the
                 inputs (`OWN`; zeros in the first pass): what the first pass saved against FM on the decoded symbols, the entropy
                 and the largest of the 16 updated weights, and FM's errors on the decoded symbols.

`past` adds the plain way of using the same symbols, a channel-wise autoregression: FM's errors z = (x - mu) / sig of the row's
channels decoded before (z cut at 3, and log z^2) shift FM's means, scales and the memory's share by weights learnt per pair of
channels, and the network reads PAST numbers made of them. It needs no candidate: beside `post` it tells what the inferred source
is worth on top of what the row's symbols say by themselves.

`colour` (geo only) reads the row's and its candidates' decoded colours (gsclab.fcgs_colours): the candidates' likeness to the row
joins the evidence of `post` before the first block on, with weights learnt per range, block and degree of the harmonics (0 at the start); HUE
numbers made of the row's own colour join the network's inputs in both passes.

`around` reads the lie of the decoded positions (gsclab.fcgs_sites): how the row lies against each candidate joins the evidence of `post`
as the likeness of the colours does (weights per range, block and term, 0 at the start) and what the attentions ask of a candidate; LAY
numbers made of the row's own surroundings join the network's inputs; and geo's candidates are carried to the row's spacing: their
symbols move by a linear function of the six differences in length (per channel, 0 at the start).

`local` reads the candidates' errors as samples of how the row's channels go together (gsclab.fcgs_local): from the row's own errors decoded before, a regression made of
them gives every channel a place and a width, for each of its neighbourhoods. They are inputs of the network (zeros in the first pass), move FM's components and correct the widths
by weights learnt per channel, and stand in the coded mixture as Gaussians of their own beside the averaged kernels.

Without either there is one pass: E091's mixture (up to rounding). `blind` hides the memory (`covered`): the strongest head that
reads no other row. `copies` False keeps the memory as a context only: its candidates move FM's means, scales and nothing else (the
copies and the averaged kernels have no share in the coded mixture; the evidence still asks which candidate was copied). A row that has no candidates is covered too: the head trained with such rows (`bare` in the features) also codes
them. The memory below may be M (candidates of the row's part, gaps
3), E085's S (of the scene's earlier parts too, gaps 4: one more value of the gap and of the stage) or E087's W (of the row's own
stage too, gaps 5).

What a block reads is decoded before it: `before` multiplies the rest by zero, so the training and the measurements compute all
blocks at once from the whole row (`forward`), and the codec goes block by block (`begin`, `group`, `block`, `decoded`).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .fcgs_error_memory import FAR, FLOOR, KERNEL_START, LIVE, NEARS, TOP, Reader, bin_mass, mixture_bits, moments
from .fcgs_local import CUT, Relations
from .fcgs_memory import NEAR, as_slice
from .fcgs_sites import LENGTHS, NUMBERS, PAIRS

BLOCK = {"fea": None, "feq": 4, "geo": 2}     # live channels per block inside a channel group (None: the whole group)
TAU = 0.5
OWN = 4                                        # the row's own numbers per block
PAST = 32                                      # what the network reads of the errors decoded before
HUE = 32                                       # what it reads of the row's decoded colour
LAY = 32                                       # what it reads of the row's surroundings
MOVE = 10.0                                    # steps per unit of length, for a weight of 1
HIDDEN = -15.0                                 # the logit of a covered memory's share (3e-7)


class Order:
    """The order of a stream's live channels in units: its channel groups (`blocks` False) or its blocks, of `size` live channels
    (None: BLOCK's). `here`: per unit a slice
    of the live channels; `of` [C]: each channel's unit, `member` [C, U] the same as ones and zeros; `group` [U]: each unit's
    channel group; `before` [U, C]: ones at the channels of the units before; `mine` [U, w]: each unit's channels, C where it has
    fewer than the largest one; `place` [C]: a channel's place in its unit; `stride`: s where the units, all of one size, list the
    channels 0, s, 2 s, ..., 1, s + 1, ... (None: otherwise)."""

    def __init__(self, stream: str, groups: torch.Tensor, blocks: bool, size: int | None = None):
        device, size = groups.device, (size or BLOCK[stream]) if blocks else None
        self.here, of, unit, group = [], [], [0] * len(LIVE[stream]), groups.tolist()
        for j in range(max(group) + 1):
            mine = [c for c, g in enumerate(group) if g == j]
            step = size or len(mine)
            for i in range(0, len(mine), step):
                for c in mine[i: i + step]:
                    unit[c] = len(self.here)
                self.here.append(as_slice(mine[i: i + step]))
                of.append(j)
        self.of = torch.tensor(unit, device=device)
        self.group = torch.tensor(of, device=device)
        units = torch.arange(len(of), device=device)
        self.member = (self.of[:, None] == units).float()
        self.before = (self.of[None] < units[:, None]).float()
        mine = [[c for c, u in enumerate(unit) if u == b] for b in range(len(of))]
        width = max(len(m) for m in mine)
        self.mine = torch.tensor([m + [len(unit)] * (width - len(m)) for m in mine], device=device)
        self.place = torch.tensor([mine[u].index(c) for c, u in enumerate(unit)], device=device)
        flat, C = [c for m in mine for c in m], len(unit)
        self.stride = next((s for s in (1, max(group) + 1) if width * len(of) == C and C % s == 0
                            and flat == [c for j in range(s) for c in range(j, C, s)]), None)

    def split(self, t: torch.Tensor) -> torch.Tensor:
        """A field of all live channels [n, k, C] as [n U, k, w]: each unit with its own channels, zeros where it has fewer."""
        n, k, C = t.shape
        if self.stride is None:
            t = nn.functional.pad(t, (0, 1))[:, :, self.mine]                                      # [n, k, U, w]
        else:                                                                                      # (the same without an index's gradient)
            t = t.reshape(n, k, C // self.stride, self.stride).transpose(2, 3).reshape(n, k, len(self.here), -1)
        return t.permute(0, 2, 1, 3).reshape(n * len(self.here), k, -1)

    def joined(self, t: torch.Tensor) -> torch.Tensor:
        """The way back: the units' channels [..., U, w] in the order of the live channels [..., C]."""
        if self.stride is None:
            return t[..., self.of, self.place]
        return t.reshape(*t.shape[:-2], self.stride, -1).transpose(-1, -2).reshape(*t.shape[:-2], -1)


def covered(f: dict, who: torch.Tensor | None = None) -> dict:
    """The features with the memory of the rows `who` ([n], None: of all) hidden: every candidate shows FM's mean for the row itself
    and no error, all at the same distance and weight; the statistics keep the row's stage (nothing for stage 0)."""
    mu, lp = moments(f["m"], f["ls"], f["lw"])
    stats = f["stats"].clone()
    for k in range(stats.shape[-1]):
        if k < 3 or k > 5:
            stats[..., k] = 0
    neutral = {"v": mu[:, None], "e": 0, "lk": lp[:, None], "A": HIDDEN, "logw": -math.log(TOP), "lw_all": -math.log(NEAR),
               "top": torch.arange(TOP, device=mu.device), "logd": 0, "offsets": 0, "gap": 0, "stats": stats, **{k: 0 for k in ("like", "apart") if k in f}}
    out = dict(f)
    for k, value in neutral.items():
        value = value.to(f[k].dtype) if torch.is_tensor(value) else torch.full((), value, dtype=f[k].dtype, device=mu.device)
        value = value.expand_as(f[k])                                                              # (nothing comes from the CPU: gsclab.graphed)
        out[k] = value if who is None else torch.where(who.view(-1, *[1] * (f[k].dim() - 1)), value, f[k])
    return out


def by_distance(f: dict) -> dict:
    """The features without what the memory's own head says (E084's: weights, width and share): the 16 nearest candidates, all 64
    weighed by 1 / d^2, a width of half FM's own, an even share; the statistics keep the distance to the nearest and the stage."""
    _, lp = moments(f["m"], f["ls"], f["lw"])
    n, G = f["top"].shape[:2]
    far = torch.log_softmax(-f["logd"], -1)                                                        # (logd: log d^2 over the nearest's)
    stats = f["stats"].clone()
    stats[..., 0], stats[..., 1] = -(far.exp() * far).sum(-1, keepdim=True), far.amax(-1, keepdim=True).exp()
    return {**f, "top": torch.arange(TOP, device=lp.device).expand(n, G, TOP), "logw": torch.log_softmax(far[:, None, :TOP], -1).expand(n, G, TOP),
            "lw_all": far[:, None].expand(n, G, NEAR), "h": 0.5 * torch.exp(lp).clamp_min(0.5), "A": torch.zeros_like(f["A"]), "stats": stats}


def widened(layer: nn.Linear, extra: int) -> nn.Linear:
    """The layer with `extra` more inputs at the end, whose weights start at 0."""
    out = nn.Linear(layer.in_features + extra, layer.out_features)
    with torch.no_grad():
        out.weight.zero_()
        out.weight[:, : layer.in_features] = layer.weight
        out.bias.copy_(layer.bias)
    return out


class CombinedReader(Reader):
    """E091's reader (`own`: arm E, else its control V), with the update by the row's symbols if `post`, with the errors decoded
    before as a context if `past`, without the memory if `blind`, with the memory as a context only if not `copies`, without what the
    memory's own head says of the candidates if `alone`, with the decoded colours if `colour`, with the lie of the positions if `around`, with the local regression if `local`; the
    coded mixture copies the 16 likeliest of the 64 candidates after the update if `pick`, else the memory's own 16. `bare`: it was trained on rows without candidates too."""

    def __init__(self, stream: str, form: str, own: bool, post: bool, gaps: int = 3, seed: int = 0, hidden: int = 128, rep: int = 48,
                 emb: int = 16, heads: int = 4, key_dim: int = 16, past: bool = False, blind: bool = False, copies: bool = True,
                 block: int | None = None, alone: bool = False, colour: bool = False, pick: bool = False, around: bool = False, local: bool = False):
        super().__init__(stream, form, own, seed, hidden, rep, emb, heads, key_dim)
        assert stream == "geo" or not colour, stream                                       # the colours are fea's and feq's own symbols
        assert not local or ((post or past) and not blind), "the regression reads the row's symbols and the memory"
        self.local = local
        self.size, self.copies, self.alone, self.colour, self.pick, self.around = block, copies, alone, colour, pick, around
        self.post, self.past, self.blind, self.gaps, self.bare = post, past, blind, gaps, False
        self.updates = post or past                                                        # coded block by block
        self.relations = Relations(self.C, gaps, around, colour) if local else None
        more = int(gaps > 3) + (OWN if post else 0) + (PAST if past else 0) + (HUE if colour else 0) + (LAY if around else 0)         # the statistics' fourth stage, ...
        more += 2 * self.relations.H if local else 0
        if form != "const" and more:
            self.net[0] = widened(self.net[0], more)
        if form == "att" and (gaps > 3 or around):
            self.key[0] = widened(self.key[0], gaps - 3 + (PAIRS if around else 0))
        self._orders()
        if post:
            self.lin_own = nn.Parameter(torch.zeros(self.C, 3, OWN))                      # (b, c, a) from the row's own numbers
            self.temper = nn.Parameter(torch.full((self.R, len(self.by_block.here), self.C), TAU))
        if past:
            self.lin_past = nn.Parameter(torch.zeros(self.C, 3, 2 * self.C))              # (FM's shift, b, a) from z and log z^2
            if form != "const":
                self.read_past = nn.Linear(2 * self.C, PAST, bias=False)
        if colour:
            if post:
                self.lin_like = nn.Parameter(torch.zeros(self.R, len(self.by_block.here), 8))
            if form != "const":
                self.read_hue = nn.Linear(3 * 16, HUE, bias=False)
        if around:
            if post:
                self.lin_apart = nn.Parameter(torch.zeros(self.R, len(self.by_block.here), 2 * LENGTHS + PAIRS - LENGTHS))
            if form != "const":
                self.read_lay = nn.Linear(NUMBERS, LAY, bias=False)
            if stream == "geo":
                self.lin_move = nn.Parameter(torch.zeros(self.C, LENGTHS))

        if local:
            H = self.relations.H
            self.lin_local = nn.Parameter(torch.zeros(self.C, 3, 2 * H))                  # (b, c, a) from log at^2 and the log widths
            self.lin_at = nn.Parameter(torch.zeros(self.C, H))                            # FM's shift from the places
            self.bias_local = nn.Parameter(torch.tensor([0.0, KERNEL_START]).repeat_interleave(H).repeat(self.C, 1))                       # the components' log widths and logits
            if form != "const":
                self.net_local = nn.Linear(self.net[-1].in_features, 2 * H, bias=False)
                nn.init.zeros_(self.net_local.weight)

    def _orders(self) -> None:
        self.by_group, self.by_block = (Order(self.stream, self.col.group, b, self.size) for b in (False, True))
        if self.local:
            self.turns = self.relations.turns_of(self.by_block.of, self.by_block.before)

    @property
    def blocked(self) -> bool:
        """Its symbols are coded in smaller blocks than FCGS's channel groups (else a coder call takes a whole group, the channels
        that never move among them)."""
        return self.updates and len(self.by_block.here) > len(self.by_group.here)

    def shown(self, f: dict) -> dict:
        """The features this head reads: all of them, or without the memory of every row (`blind`) or of those that have none."""
        if self.blind:
            return covered(f)
        if self.alone:
            f = by_distance(f)
        if self.around and self.stream == "geo":
            f = {**f, "v": f["v"] + MOVE * (f["apart"][..., :LENGTHS] @ self.lin_move.T)}
        return covered(f, f["bare"] > 0.5) if "bare" in f else f

    def constants(self) -> list:
        return [*super().constants(), *([self.lin_own, self.temper] if self.post else []), *([self.lin_like] if self.colour and self.post else []),
                *([self.lin_apart] if self.around and self.post else []), *([self.lin_move] if self.around and self.stream == "geo" else []),
                *([*self.relations.parameters(), self.lin_local, self.lin_at, self.bias_local] if self.local else [])]

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        self._orders()
        return self

    # ------------------------------------------------------------ one pass

    def mixture(self, f: dict, s: dict, order: Order, unit: int | None = None, update: dict | None = None, wide: bool = False) -> dict:
        """The mixtures of a unit's live channels (None: of every one), as Reader.forward's: {"means", "scales", "probs"} [n, c, K]
        in steps. `update`: what the symbols decoded before say (`so_far`); `wide`: also what `evidence` reads of these channels."""
        cols, us = (slice(None), slice(None)) if unit is None else (order.here[unit], slice(unit, unit + 1))
        at, member = order.of[cols] - (0 if unit is None else unit), order.member[cols][:, us]     # [c] each channel's unit here
        gu = order.group[us]                                                                       # [U] the units' channel groups
        n = f["A"].shape[0]
        mu, lp, h, A = s["mu"][:, cols], s["lp"][:, cols], f["h"][:, cols], f["A"][:, cols]
        c, U, top, logw = mu.shape[1], len(gu), f["top"][:, gu], f["logw"][:, gu]                  # [n, U, 16]
        by_group = self.seen(s, slice(None))                                                       # [n, 64, G]
        zz_all, yy_all = (v[:, :, gu] for v in by_group)                                           # [n, 64, U]
        near = logw.new_zeros(len(NEARS), NEAR)
        for r, k in enumerate(NEARS):
            near[r, :k] = 1.0 / k
        near, own = near.expand(n, U, -1, -1), None
        if update is not None and self.post:                                                       # S [n, U, R, 64]
            S = update["S"]
            if self.pick:
                logw, top = torch.topk(f["lw_all"][:, gu] + S[:, :, 0], TOP, -1)
                logw = torch.log_softmax(logw, -1)
            else:
                logw = torch.log_softmax(logw + torch.gather(S[:, :, 0], -1, top), -1)
            near = torch.stack([nn.functional.pad(torch.softmax(S[:, :, 1 + r, :k], -1), (0, NEAR - k)) for r, k in enumerate(NEARS)], 2)
        w = logw.exp()
        if update is not None and self.post:
            own = torch.stack([update["gain"], -(w * logw).sum(-1), w.amax(-1), update["off"]], -1)                  # [n, U, OWN]
        # the ranges as weights of the 64 candidates [n, U, R, 64]: M's, the nearest, the attentions
        weights = [w.new_zeros(n, U, 1, NEAR).scatter(-1, top[:, :, None], w[:, :, None]), near]
        if self.form != "const":
            y = self.rep(f["y"])                                                                   # [n, G, rep]
        if self.form == "att":
            # the attentions' logits are a channel group's (computed once for each group g among the units), the update a unit's
            g = torch.arange(y.shape[1], device=gu.device) if unit is None else gu
            to, V = (gu[:, None] == g).to(y.dtype), len(g)                                         # [U, V]
            shared = torch.cat([f["logd"][..., None], f["offsets"].clamp(-10, 10), nn.functional.one_hot(f["gap"].clamp(max=2), 3).float()], -1)
            k = [shared[:, None].expand(n, V, NEAR, 7), f["lw_all"][:, g, :, None].clamp_min(-20) / 5,
                 *(torch.log(v[:, :, g] + 0.05).transpose(1, 2)[..., None] for v in by_group)]
            k += [(f["gap"] == v).float()[:, None, :, None].expand(n, V, NEAR, 1) for v in range(3, self.gaps)]
            k += [f["apart"][:, None].expand(n, V, NEAR, PAIRS)] if self.around else []
            k = self.key(torch.cat(k, -1)).view(n, V, NEAR, self.H, self.key_dim)
            query = nn.functional.one_hot(g, y.shape[1]).to(y.dtype) @ self.query(y)
            a = (query.view(n, V, 1, self.H, self.key_dim) * k).sum(-1) / math.sqrt(self.key_dim) \
                - self.beta * f["logd"][:, None, :, None]
            a = (to @ a.view(n, V, -1)).view(n, U, NEAR, self.H)                                   # [n, U, 64, H]
            if update is not None and self.post:
                a = a + S[:, :, self.base:].transpose(2, 3)
            u = torch.softmax(a, 2).transpose(2, 3)                                                # [n, U, H, 64]
            weights.append(u)
        weights = torch.cat(weights, 2)
        # the fields' means over the ranges, each unit's over its own channels
        split, joined = (order.split, order.joined) if unit is None else (lambda t: t, lambda t: t[..., 0, :])

        def averages(w_: torch.Tensor, fields: list) -> torch.Tensor:
            """The fields [n, 64, c] averaged by the units' weights w_ [n, U, r, 64]: [fields, n, c, r]."""
            got = torch.bmm(w_.reshape(n * U, -1, NEAR), torch.cat([split(t) for t in fields], -1)).view(n, U, w_.shape[2], len(fields), -1)
            return joined(got.permute(0, 2, 3, 1, 4)).permute(2, 0, 3, 1)

        D, Y, zz, yy = averages(weights, [s[key][:, :, cols] for key in ("z", "y", "zz", "yy")])
        l, m2 = torch.log((zz + 0.05) / 1.05), torch.log((yy + 0.05) / 1.05)
        rows = torch.stack([torch.log((v[:, :TOP].mean(1) + 0.05) / 1.05) for v in (zz_all, yy_all)], -1)[:, at]        # [n, c, 2]
        o = self.bias[cols].expand(n, c, self.O)
        lin = torch.einsum("cof,ncf->nco", self.lin[cols], torch.cat([l[..., :self.base], m2[..., :self.base], rows], -1))
        # (what the channels of a unit share and what has a gradient reaches them by a product: indexing's gradient would add up in
        # a varying order on the GPU)
        if own is not None:
            own = member @ own                                                                     # [n, c, OWN]
            lin = lin + torch.einsum("cof,ncf->nco", self.lin_own[cols], own)
        moved = 0.0
        if update is not None and self.past:
            past = update["past"]                                                                  # [n, U, 2C]
            auto = torch.einsum("cof,ncf->nco", self.lin_past[cols], member @ past)
            moved = torch.exp(lp) * auto[..., 0]
            lin = lin + torch.cat([auto[..., 1:2], torch.zeros_like(auto[..., :1]), auto[..., 2:]], -1)                  # b, c, a
        told = None
        if update is not None and self.local:
            told = update["local"]                                                                 # (at, ls) [n, c, H]
            near_by = told[0].clamp(-6, 6), told[1].clamp(-6, 3)
            lin = lin + torch.einsum("cof,ncf->nco", self.lin_local[cols], torch.cat([torch.log((near_by[0] ** 2 + 0.05) / 1.05), near_by[1]], -1))
            moved = moved + torch.exp(lp) * (near_by[0] * self.lin_at[cols]).sum(-1)
        # M's 16 candidates of each channel's unit: symbols, errors, widths, weights [n, c, 16]
        pick, lwc, wc = top[:, at], member @ logw, member @ w
        v, e, lk = (torch.gather(t[:, :, cols].transpose(1, 2), 2, pick) for t in (f["v"], s["e"], s["lk"]))
        if self.form != "const":
            avg = (wc * v).sum(-1)
            var = (wc * (v - avg[..., None]) ** 2).sum(-1)
            isig = torch.exp(-lp)
            per_channel = torch.stack([lp.clamp(max=6), A.clamp(-15, 15) / 5, torch.log(h), ((avg - mu) * isig).clamp(-6, 6),
                                       ((v[..., 0] - mu) * isig).clamp(-6, 6), (0.5 * torch.log(var + 0.05) - lp).clamp(-6, 6)], -1)
            x = [self.col.member[cols] @ y, self.emb[cols].expand(n, c, -1), per_channel, D, Y, l, m2, rows, f["stats"][:, self.col.group[cols]]]
            if self.post:
                x.append(own if own is not None else D.new_zeros(n, c, OWN))
            if self.past:
                x.append(member @ self.read_past(past) if update is not None else D.new_zeros(n, c, PAST))
            if self.colour:
                x.append(self.read_hue(f["hue"])[:, None].expand(n, c, HUE))
            if self.around:
                x.append(self.read_lay(f["lay"])[:, None].expand(n, c, LAY))
            if self.local:
                x.append(torch.cat(near_by, -1) if told is not None else D.new_zeros(n, c, 2 * self.relations.H))
            deep = self.net[:-1](torch.cat(x, -1))
            o = o + self.net[-1](deep)
        p = dict(zip(self.names, o[..., :len(self.names)].unbind(-1)))
        b, cc, aa = p["b"] + lin[..., 0], p["c"] + lin[..., 1], p["a"] + lin[..., 2]
        shift, share = o[..., len(self.names): self.O - self.U], o[..., self.O - self.U:]
        # FM's components
        fm_m = f["m"][:, cols] + (torch.exp(lp) * (shift * torch.cat([D, Y], -1)).sum(-1) + moved)[..., None]
        fm_s = torch.exp(f["ls"][:, cols] + b.clamp(-4, 4)[..., None])
        A2 = A + aa
        given = A2 if self.copies else torch.full_like(A2, HIDDEN)                                 # the memory's share in the mixture
        log_fm = nn.functional.logsigmoid(-given)[..., None] + f["lw"][:, cols]
        # the memory's
        log_mem = nn.functional.logsigmoid(given)[..., None]
        hh = h * torch.exp(cc.clamp(-4, 4))
        rho, kap, tau = 1 + p["rho"], p["kap"], p["tau"]

        def centres(e_, lk_, v_):
            """As Reader.forward's."""
            back = kap[..., None] * (v_ - e_ - mu[..., None]).clamp(-FAR, FAR)
            return v_ + back + (rho[..., None] * torch.exp((tau[..., None] * (lp[..., None] - lk_)).clamp(-4, 4)) - 1) * e_

        copies = centres(e, lk, v)                                                                 # [n, c, 16]
        k_m = (wc * copies).sum(-1, keepdim=True)                                                  # M's averaged kernel, [n, c, 1]
        k_v = (wc * (copies - k_m) ** 2).sum(-1, keepdim=True)
        out = {}
        if self.form == "att" or wide:
            every = centres(*(t[:, :, cols].transpose(1, 2) for t in (s["e"], s["lk"], f["v"])))   # [n, c, 64]
        if wide:
            out.update(fm=(fm_m, fm_s, f["lw"][:, cols]), centres=every, h=hh, A=A2)
        if self.form == "att":
            origin = k_m.detach()                                                                  # near them: their squares stay small
            around = (every - origin).transpose(1, 2)
            first, second = averages(u, [around, around ** 2])                                     # [n, c, H]
            k_m = torch.cat([k_m, origin + first], -1)
            k_v = torch.cat([k_v, (second - first ** 2).clamp_min(0)], -1)
        base = (hh * torch.exp(p["d"].clamp(-6, 4))) ** 2 + 1e-4                                   # at least 0.01 steps wide
        k_s = torch.sqrt(base[..., None] + torch.exp(p["ks"].clamp(-6, 4))[..., None] * k_v)
        if told is not None:                                                                       # the regressions' components beside the averaged kernels
            own_ = self.bias_local[cols].expand(n, c, -1)
            own_ = own_ + self.net_local(deep) if self.form != "const" else own_
            k_m = torch.cat([k_m, mu[..., None] + torch.exp(lp)[..., None] * told[0]], -1)
            k_s = torch.cat([k_s, torch.sqrt(torch.exp(2 * (lp[..., None] + told[1] + own_[..., :told[1].shape[-1]].clamp(-4, 4))) + 1e-4)], -1)
            share = torch.cat([share, own_[..., told[1].shape[-1]:]], -1)
        inside = torch.log_softmax(torch.cat([torch.zeros_like(share[..., :1]), share], -1), -1)
        logs = torch.cat([log_fm, log_mem + inside[..., :1] + lwc, log_mem + inside[..., 1:]], -1)
        return {**out, "means": torch.cat([fm_m, copies, k_m], -1), "scales": torch.cat([fm_s, hh[..., None].expand(n, c, TOP), k_s], -1),
                "probs": logs.exp()}

    # ------------------------------------------------------------ the evidence of the row's symbols

    def evidence(self, f: dict, s: dict, one: dict | None, x: torch.Tensor, cols, own=slice(None)) -> dict:
        """What the symbols x [n, c] of the live channels `cols` say: "z", "z2" [n, c] FM's error in its own widths and its square;
        with `post` also "L" [n, 64, c] under each candidate and "gain" [n, c] what the first pass saved against FM (nats). `one`:
        the first pass of channels among which `cols` are the columns `own`."""
        z = (x - s["mu"][:, cols]) * torch.exp(-s["lp"][:, cols])
        out = {"z": z.clamp(-3, 3), "z2": (z ** 2).clamp(max=36), **({"t": z.clamp(-CUT, CUT)} if self.local else {})}
        if not self.post:
            return out
        m, sc, lw = (t[:, own] for t in one["fm"])
        share = torch.sigmoid(one["A"][:, own])[..., None]
        p_fm = (lw.exp() * bin_mass(x[..., None], m, sc)).sum(-1, keepdim=True)
        L = torch.log(((1 - share) * p_fm + share * bin_mass(x[..., None], one["centres"][:, own], one["h"][:, own, None])).clamp_min(FLOOR))
        raw = (f["lw"][:, cols].exp() * bin_mass(x[..., None], f["m"][:, cols], f["ls"][:, cols].exp())).sum(-1)
        got = (one["probs"][:, own] * bin_mass(x[..., None], one["means"][:, own], one["scales"][:, own])).sum(-1)
        return {**out, "L": L.transpose(1, 2), "gain": (torch.log(got.clamp_min(FLOOR)) - torch.log(raw.clamp_min(FLOOR))).clamp(-6, 6)}

    def so_far(self, ev: dict, unit: int | None = None, f: dict | None = None) -> dict:
        """The evidence before each block (or before block `unit`): "S" [n, U, R, 64], what it adds to the logarithms of the
        ranges' weights (f: the features, for the colours' and the positions' part of it), and two of the row's own numbers [n, U]; with `past` the errors
        themselves, "past" [n, U, 2C]; with `local` what the regression says of the blocks' channels, "local" ([n, c, H], [n, c, H])."""
        us = slice(None) if unit is None else slice(unit, unit + 1)
        before, out = self.by_block.before[us], {}                                                 # [U, C]
        if self.past:                                                                              # (0: not decoded, or an error of 1)
            out["past"] = torch.cat([ev["z"], torch.log((ev["z2"] + 0.05) / 1.05)], -1)[:, None] * before.repeat(1, 2)
        if self.local:
            cols = slice(None) if unit is None else self.by_block.here[unit]
            out["local"] = tuple(v[:, cols] for v in self.relations.predict(f["_local"], ev["t"], self.turns))
        if not self.post:
            return out
        n, U = ev["L"].shape[0], before.shape[0]
        S = (ev["L"] @ (self.temper[:, us] * before).reshape(-1, self.C).T).view(n, NEAR, self.R, U).permute(0, 3, 2, 1)
        if self.colour:
            like = torch.cat([-0.5 * f["like"], -torch.log(f["like"] + 0.05)], -1)                 # [n, 64, 8]
            S = S + (like @ self.lin_like[:, us].reshape(-1, 8).T).view(n, NEAR, self.R, U).permute(0, 3, 2, 1)
        if self.around:
            d, rest = f["apart"][..., :LENGTHS], f["apart"][..., LENGTHS:]
            how = torch.cat([-0.5 * d ** 2, -d.abs(), rest], -1)                                   # [n, 64, 16]
            S = S + (how @ self.lin_apart[:, us].reshape(-1, how.shape[-1]).T).view(n, NEAR, self.R, U).permute(0, 3, 2, 1)
        off = torch.log((ev["z2"] @ before.T + 0.05) / (before.sum(-1) + 0.05))                    # 0 where nothing is decoded
        return {**out, "S": S, "gain": (ev["gain"] @ before.T).clamp(-12, 12) / 4, "off": off}

    def read(self, f: dict) -> tuple:
        """The features this head reads (`shown`) and the stream's numbers made of them (`candidates`); with `local` the regressions of the rows' neighbourhoods join the features."""
        f = self.shown(f)
        s = self.candidates(f)
        return {**f, "_local": self.relations.learnt(f, s["e"], s["lk"], self.turns)} if self.local else f, s

    # ------------------------------------------------------------ whole rows (training, measurements)

    def forward(self, f: dict, x: torch.Tensor | None = None) -> tuple:
        """(means, scales, probabilities) [n, C, K] of every live channel; x [n, C] the rows' symbols (read by the updates only)."""
        f, s = self.read(f)
        got = self.mixture(f, s, self.by_group, wide=self.post) if self.post or not self.past else None
        if self.updates:
            got = self.mixture(f, s, self.by_block, update=self.so_far(self.evidence(f, s, got, x, slice(None)), f=f))
        return got["means"], got["scales"], got["probs"]

    def bits(self, f: dict, x: torch.Tensor) -> torch.Tensor:
        """[n, C] bits of the rows' live symbols x (steps)."""
        return mixture_bits(x, *self(f, x))

    # ------------------------------------------------------------ block by block (the codec)

    def begin(self, n: int, device) -> dict:
        """The evidence of n rows of which nothing is decoded yet."""
        return {"L": torch.zeros(n, NEAR, self.C, device=device), **{k: torch.zeros(n, self.C, device=device) for k in ("gain", "z", "z2", *(("t",) if self.local else ()))}}

    def group(self, f: dict, j: int) -> dict:
        """What the blocks of channel group j need, once the groups before are decoded (f: the features made from them)."""
        f, s = self.read(f)
        return {"f": f, "s": s, "j": j, "one": self.mixture(f, s, self.by_group, j, wide=self.post) if self.post or not self.past else None}

    def block(self, g: dict, ev: dict, b: int) -> tuple:
        """(means, scales, probabilities) of block b, one of the blocks of the group `g`, given the evidence so far."""
        if self.updates:
            got = self.mixture(g["f"], g["s"], self.by_block, b, update=self.so_far(ev, b, g["f"]))
            return got["means"], got["scales"], got["probs"]
        inside = self._inside(g["j"], b)
        return tuple(g["one"][k][:, inside] for k in ("means", "scales", "probs"))

    def decoded(self, g: dict, ev: dict, b: int, x: torch.Tensor) -> None:
        """Block b's symbols x [n, c] join the evidence."""
        if self.updates:
            cols = self.by_block.here[b]
            for k, v in self.evidence(g["f"], g["s"], g["one"], x, cols, self._inside(g["j"], b)).items():
                ev[k][..., cols] = v

    def _inside(self, j: int, b: int) -> slice:
        """Block b's place among the live channels of its channel group j."""
        places = list(range(self.C))
        mine = places[self.by_group.here[j]]
        return as_slice([mine.index(c) for c in places[self.by_block.here[b]]])
