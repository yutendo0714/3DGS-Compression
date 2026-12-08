"""The dictionary theme on FCGS (docs/RESEARCH_PLAN.md §7, 2026-12-08): one more mixture component per stream from
a DCAE-style dictionary block, against the same block with an MLP in place of the attention and with the table
frozen at random; FCGS's transform, quantisation and hyperprior encoders stay as released, so every arm codes the
same symbols and decodes the same scene, and only the bits differ.

Rows. With the grid projection (latdim_2_griddim_fea) and the grids frozen, each coded row's spatial context is a
fixed input (`rows_of` computes it once per part, as compress() does), and everything trained reads one row at a
time: the context analysers, the hyperprior decoders, the channel contexts and the extra block. So training draws
rows from many scenes' parts; `row_bits` summed over a part equals `fcgs_entropy.main_bits` (checked in the tests
and the trial).

The block (per stream; DCAE's dictionary-reading block, models/dcae.py, without its 2-D convolutions: FCGS's grid
context already aggregates the neighbours):
  query q = [spatial context, hyperprior symbols, decoded earlier channel groups (zeros after), group one-hot]
  x = Linear(q); x = x + FFN(LN(x))
  attention over the table D (entries x width; LN(D) as V, K = Linear(LN(D)), Q = Linear(LN(x)), heads with a
  learnt scale each from 1, softmax over entries, no 1/sqrt(d)); x = x + Out(A V); x = x + FFN(LN(x))
  y = [Linear(q), Linear(x)] -> separate heads for mean, scale (softplus) and the mixture logit (bias -8 at the
  start, so the arm starts at FCGS's mixture).
Forms: "dict" (table learnt, shared, not sent), "dict_frozen" (table frozen at N(0, 1)), "mlp" (the attention
replaced by an FFN with as many parameters as the attention and the table together).
"""
import math

import torch
from torch import nn

from .fcgs_entropy import mixture_bits, spatial_context

STREAMS = ("fea", "feq", "geo")
LOGIT_START = -8.0


def channel_groups(stream: str) -> list[list[int]]:
    """The channel groups of compress()'s channel context: fea 4 x 64 channels; feq the 3 colours (columns c::3 of
    the 16 x 3 layout); geo one group (no channel context)."""
    if stream == "fea":
        return [list(range(64 * j, 64 * j + 64)) for j in range(4)]
    if stream == "feq":
        return [list(range(c, 48, 3)) for c in range(3)]
    return [list(range(8))]


SIZES = {"fea": (603, 64, 256), "feq": (603, 24, 48), "geo": (123, 16, 8)}    # spatial context, hyperprior, symbols


@torch.no_grad()
def rows_of(model, p: dict) -> dict:
    """Per stream, the coded rows of one prepared part: spatial context, hyperprior symbols, symbols, steps."""
    return {
        "fea": {"ctx": spatial_context(model, p, "fea"), "hyper": p["lat_hyp_q"], "x": p["lat_q"],
                "q": torch.ones_like(p["lat_q"])},
        "feq": {"ctx": spatial_context(model, p, "feq"), "hyper": p["fe_hyp_q"], "x": p["fe_q"], "q": p["q_fe"]},
        "geo": {"ctx": spatial_context(model, p, "geo"), "hyper": p["geo_hyp_q"], "x": p["geo_q"], "q": p["q_geo"]},
    }


def fcgs_components(model, stream: str, r: dict):
    """FCGS's own components for rows r: [(mean, scale, logit)] (spatial, hyperprior[, channel])."""
    width = SIZES[stream][2]
    analyser = {"fea": model.context_analyzer_fea, "feq": model.context_analyzer_feq,
                "geo": model.context_analyzer_geo}[stream]
    hyper = {"fea": model.Decoder_fea_hyp, "feq": model.Decoder_feq_hyp, "geo": model.Decoder_geo_hyp}[stream]
    out = [torch.split(analyser(r["ctx"]), [width] * 3, -1), torch.split(hyper(r["hyper"]), [width] * 3, -1)]
    if stream == "fea":
        out.append(model.fea_channel_ctx.forward(r["x"]))
    elif stream == "feq":
        out.append(model.feq_channel_ctx.forward(r["x"]))
    return out


def row_bits(model, stream: str, r: dict, extra: nn.Module | None = None) -> torch.Tensor:
    """Bits of each row (summed over its symbols) under FCGS's mixture, plus the extra component if given."""
    comps = fcgs_components(model, stream, r)
    if extra is not None:
        comps.append(extra(r))
    means, scales, logits = ([c[i] for c in comps] for i in range(3))
    return mixture_bits(r["x"], means, scales, logits, r["q"]).sum(-1)


class FFN(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.net = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width))

    def forward(self, x):
        return x + self.net(self.norm(x))


class Attention(nn.Module):
    """DCAE's reading of the dictionary: multi-head, LN(D) as V, a learnt scale per head (from 1)."""

    def __init__(self, width: int, entries: int, heads: int, frozen: bool, seed: int):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.table = nn.Parameter(torch.randn(entries, width, generator=generator), requires_grad=not frozen)
        self.norm_x, self.norm_d = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.k, self.out = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.scale = nn.Parameter(torch.ones(heads))
        self.heads = heads
        self.last_weights = None

    def forward(self, x):
        n, w = x.shape
        h, d = self.heads, w // self.heads
        v = self.norm_d(self.table)                                   # [E, w]
        k = self.k(v).view(-1, h, d).transpose(0, 1)                  # [h, E, d]
        q = self.q(self.norm_x(x)).view(n, h, d).transpose(0, 1)      # [h, n, d]
        a = torch.softmax(q @ k.transpose(1, 2) * self.scale[:, None, None], -1)   # [h, n, E]
        self.last_weights = a.detach()
        y = (a @ v.view(-1, h, d).transpose(0, 1)).transpose(0, 1).reshape(n, w)
        return x + self.out(y)


class Extra(nn.Module):
    """The extra mixture component of one stream: (mean, scale, logit) for every symbol of a row."""

    def __init__(self, stream: str, form: str, width: int = 256, entries: int = 128, heads: int = 8, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        ctx_dim, hyper_dim, channels = SIZES[stream]
        self.groups = channel_groups(stream)
        prefix = channels if len(self.groups) > 1 else 0
        in_dim = ctx_dim + hyper_dim + prefix + len(self.groups)
        self.form = form
        self.inp = nn.Linear(in_dim, width)
        self.pre = FFN(width, 2 * width)
        if form in ("dict", "dict_frozen"):
            self.read = Attention(width, entries, heads, frozen=form == "dict_frozen", seed=seed + 1)
        elif form == "mlp":                              # as many parameters as the attention and its table
            attention = 3 * (width * width + width) + 4 * width + heads + entries * width     # Q, K, out, 2 LN
            hidden = max(1, round((attention - width - 2 * width) / (2 * width + 1)))
            self.read = FFN(width, hidden)
        else:
            raise ValueError(form)
        self.post = FFN(width, 2 * width)
        self.skip = nn.Linear(in_dim, width)
        group_width = max(len(g) for g in self.groups)
        self.heads_out = nn.ModuleDict({name: nn.Sequential(nn.Linear(2 * width, width), nn.GELU(),
                                                            nn.Linear(width, group_width))
                                        for name in ("mean", "scale", "logit")})
        nn.init.constant_(self.heads_out["logit"][-1].bias, LOGIT_START)
        nn.init.zeros_(self.heads_out["logit"][-1].weight)

    def query(self, r: dict, j: int) -> torch.Tensor:
        n = r["x"].shape[0]
        parts = [r["ctx"], r["hyper"]]
        if len(self.groups) > 1:
            prefix = torch.zeros_like(r["x"])
            for g in self.groups[:j]:
                prefix[:, g] = r["x"][:, g]
            parts.append(prefix)
        onehot = r["x"].new_zeros(n, len(self.groups))
        onehot[:, j] = 1
        parts.append(onehot)
        return torch.cat(parts, -1)

    def forward(self, r: dict):
        mean, scale, logit = (torch.empty_like(r["x"]) for _ in range(3))
        for j, cols in enumerate(self.groups):
            q = self.query(r, j)
            x = self.post(self.read(self.pre(self.inp(q))))
            y = torch.cat([self.skip(q), x], -1)
            k = len(cols)
            mean[:, cols] = self.heads_out["mean"](y)[:, :k]
            scale[:, cols] = nn.functional.softplus(self.heads_out["scale"](y)[:, :k]) + 1e-6
            logit[:, cols] = self.heads_out["logit"](y)[:, :k]
        return mean, scale, logit


def parameter_counts(extra: nn.Module) -> dict:
    learnt = sum(p.numel() for p in extra.parameters() if p.requires_grad)
    fixed = sum(p.numel() for p in extra.parameters() if not p.requires_grad)
    return {"learnt": learnt, "fixed": fixed}


def effective_entries(weights: torch.Tensor) -> float:
    """exp(entropy) of the mean attention over rows and heads (a diagnostic, not a criterion)."""
    p = weights.mean((0, 1))
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))
