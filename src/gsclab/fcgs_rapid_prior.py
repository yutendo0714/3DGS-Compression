"""FM's mixture and its representation of a file's rows on the channels that move (gsclab.fcgs_memory_train.base_components and fcgs_error_memory.in_steps), group by group, each thing worked out
once: the networks' last layers are cut to these channels, what does not change with the channel group is computed for a file, and the symbols of the groups before enter by a matrix whose columns
for the groups to come are zero.

The channels of fea that hardly ever move (240 of 256) are taken for zeros wherever a network reads fea's symbols: in the grids, in the channel context and in FM's query. The plain codecs show them
as they are; the file says in either case what they are, and the decoded Gaussians are the same."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nnf

from .fcgs_dict import channel_groups
from .fcgs_error_memory import Columns
from .fcgs_lean import LeanGrids, grid
from .fcgs_memory import content_value

ANALYSER = {"fea": "context_analyzer_fea", "feq": "context_analyzer_feq", "geo": "context_analyzer_geo"}
HYPER = {"fea": "Decoder_fea_hyp", "feq": "Decoder_feq_hyp", "geo": "Decoder_geo_hyp"}
CHANNEL = {"fea": "fea_channel_ctx", "feq": "feq_channel_ctx"}


def _layers(net: nn.Module) -> list:
    return [(m.weight.detach(), m.bias.detach()) for m in net if isinstance(m, nn.Linear)]


def _cut(net: nn.Module, out: torch.Tensor) -> list:
    """The layers of linear maps with leaky rectifiers between them, the last one's outputs `out` only."""
    *first, (w, b) = _layers(net)
    return [*first, (w[out], b[out])]


def _through(x: torch.Tensor, layers: list) -> torch.Tensor:
    for w, b in layers[:-1]:
        x = nnf.leaky_relu(nnf.linear(x, w, b))
    return nnf.linear(x, *layers[-1])


class Prior:
    """`model`: FCGS's networks (FM's), `extra`: its fourth component (gsclab.fcgs_dict.Extra; None: FCGS's own mixture has none), `q` [channels]: the stream's steps."""

    def __init__(self, model, extra, stream: str, q: torch.Tensor):
        device = q.device
        col = Columns(stream, device)
        self.stream, self.col, self.q = stream, col, q[col.live].float()
        C, channels, self.groups, members_of = len(col.live), len(q), len(col.here), channel_groups(stream)
        three = torch.cat([col.live + i * channels for i in range(3)])
        self.spatial, self.hyper = _cut(getattr(model, ANALYSER[stream]), three), _cut(getattr(model, HYPER[stream]), three)
        # the channel context: constants for the first group, a network of the groups before for each later one
        self.channel, group = [], col.group
        places = {}                                                     # a live channel's place in the networks' input: the groups before, one after the other
        for j, members in enumerate(members_of):
            places.update({ch: sum(len(g) for g in members_of[:j]) + i for i, ch in enumerate(members)})
        place = torch.tensor([places[int(ch)] for ch in col.live], device=device)
        for j in range(self.groups if stream in CHANNEL else 0):
            net = getattr(model, CHANNEL[stream])
            if j == 0:
                self.channel.append(torch.stack([v.detach()[0, col.own[0]] for v in (net.mean_d0, net.scale_d0, net.prob_d0)]))
                continue
            width = len(members_of[j])
            (w, b), *rest = _cut(getattr(net, f"MLP_d{j - 1}"), torch.cat([col.own[j] + i * width for i in range(3)]))
            into = torch.zeros(len(w), C, device=device)
            into[:, group < j] = w[:, place[group < j]] * self.q[group < j]
            self.channel.append([(into, b), *rest])
        self.extra, self.learnt, self.frozen = extra is not None, None, None
        if not self.extra:
            return
        # FM's component: its first layer and its way past the blocks in one matrix
        both, bias = torch.cat([extra.inp.weight, extra.skip.weight]).detach(), torch.cat([extra.inp.bias, extra.skip.bias]).detach()
        marks = len(members_of)
        prefix = channels if marks > 1 else 0
        known = both.shape[1] - prefix - marks
        self.still, self.before = (both[:, :known], bias), []
        for j in range(self.groups):
            into = torch.zeros(len(both), C, device=device)
            if j:
                into[:, group < j] = both[:, known + col.live[group < j]] * self.q[group < j]
            self.before.append((into, both[:, known + prefix + j]))
        self.blocks = [(b.norm, _layers(b.net)) for b in (extra.pre, extra.read, extra.post)]
        self.out = self._out(extra.heads_out)

    def _out(self, nets) -> tuple:
        """The output networks of FM's component side by side: their first layers in one, and per channel group their second ones [3, width, channels], [3, 1, channels]."""
        heads = [_layers(nets[k]) for k in ("mean", "scale", "logit")]
        return tuple(torch.cat([h[0][i] for h in heads]) for i in range(2)), [(torch.stack([h[1][0][own].T for h in heads]), torch.stack([h[1][1][own] for h in heads])[:, None]) for own in self.col.own]

    def learns(self) -> None:
        """The output networks go on learning: `group` then moves FM's component by what they have learnt (gsclab.fcgs_head_learning's `corrected`) and keeps what it was before (`frozen`)."""
        wide, heads = self.out
        self.learnt = tuple(v.clone() for v in wide), [tuple(v.clone() for v in pair) for pair in heads]

    @torch.no_grad()
    def refresh(self, nets) -> None:
        """The output networks as they are now, in the same places."""
        (wide, heads), (new, news) = self.learnt, self._out(nets)
        for old, now in zip((wide, *heads), (new, *news)):
            for a, b in zip(old, now):
                a.copy_(b)

    def _fourth(self, y: torch.Tensor, j: int, wide: tuple, heads: list) -> torch.Tensor:
        """FM's own component on group j's channels [n, 3, channels]."""
        w, b = heads[j]
        mean, scale, logit = torch.baddbmm(b, nnf.gelu(nnf.linear(y, *wide)).view(len(y), 3, -1).transpose(0, 1), w)
        return torch.stack([mean, nnf.softplus(scale) + 1e-6, logit], 1)

    def _in_steps(self, comps: list, j: int) -> tuple:
        m, s, lg = torch.stack(comps, -1).unbind(1)
        ql = self.q[self.col.here[j]][:, None]
        return m / ql, torch.log(s.clamp_min(1e-9) / ql), torch.log_softmax(lg, -1)

    def _corrected(self, said: tuple, y: torch.Tensor, j: int) -> tuple:
        """`said` with the last component moved by the difference between the output networks as they are and as they were, both asked with the representation that the head is shown."""
        (mean, scale, logit), (mean0, scale0, logit0) = (self._fourth(y, j, *nets).unbind(1) for nets in (self.learnt, self.out))
        moves = (mean - mean0) / self.q[self.col.here[j]], torch.log(scale / scale0), logit - logit0
        m, ls, lw = (torch.cat([v[..., :-1], (v[..., -1] + by)[..., None]], -1) for v, by in zip(said, moves))
        return m, ls, torch.log_softmax(lw, -1)

    def start(self, ctx: torch.Tensor, hyper: torch.Tensor) -> None:
        """What the rows' spatial contexts and hyperpriors [n, .] say, whatever the group."""
        n, C = len(ctx), len(self.q)
        self.said = [_through(x, net).view(n, 3, C) for x, net in ((ctx, self.spatial), (hyper, self.hyper))]
        if self.extra:
            self.known = nnf.linear(torch.cat([ctx, hyper], 1), *self.still)

    def group(self, j: int, x: torch.Tensor) -> tuple:
        """FM's components on group j's channels (means, log scales, log weights [n, channels, components], in steps) and its representation [n, 512] (None without its own component); `x` [n, C]:
        the rows' symbols so far (those of the groups to come are not looked at)."""
        n, here = len(x), self.col.here[j]
        comps = [s[:, :, here] for s in self.said]
        if self.channel:
            comps.append(self.channel[j].expand(n, -1, -1) if j == 0 else _through(x, self.channel[j]).view(n, 3, -1))
        if not self.extra:
            return *self._in_steps(comps, j), None
        h = self.known + nnf.linear(x, *self.before[j])
        skip, h = h[:, h.shape[1] // 2:], h[:, : h.shape[1] // 2]
        for norm, ((w1, b1), (w2, b2)) in self.blocks:
            h = h + nnf.linear(nnf.gelu(nnf.linear(norm(h), w1, b1)), w2, b2)
        y = torch.cat([skip, h], 1)
        said, shown = self._in_steps([*comps, self._fourth(y, j, *self.out)], j), content_value(y).float()
        if self.learnt is not None:
            self.frozen, said = said, self._corrected(said, shown, j)
        return *said, shown


class LiveGrids(LeanGrids):
    """FCGS's spatial context of a stream, its grids made of what the channels that move say: fea's `symbols` [rows, 16] (int16), the decoded colours (`p["fe_final"]`), the geometry
    (`p["geo_q"]`)."""

    def __init__(self, model, p: dict, stream: str, symbols: torch.Tensor):
        super().__init__(model, p, stream)
        self.symbols = symbols

    @torch.no_grad()
    def build(self, g: int) -> tuple:
        if self.stream != "fea":
            return super().build(g)
        sp, n, live = self.model.feq_spatial_ctx, self.cum[g], Columns("fea", self.xyz.device).live
        (w, b), = _layers(self.model.latdim_2_griddim_fea)
        xyz, values = self.xyz[:n], torch.cat([nnf.linear(s.float(), w[:, live], b) for s in self.symbols[:n].split(1 << 18)]) if n else self.xyz.new_zeros(0, self.width)
        return (grid(xyz, values, sp.reso_3D, sp.off_3D), *(grid(xyz[:, at], values, sp.reso_2D, sp.off_2D) for at in (slice(0, 2), slice(0, None, 2), slice(1, 3))))
