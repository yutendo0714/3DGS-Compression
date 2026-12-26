"""What could come after E092's head (gsclab.fcgs_combined_reader): more ways to use the symbols of the row that are decoded already. All start as E092's head (the new weights
at 0) and need nothing of the encoder. The letters after a `+` in the name of an arm (`EPADKGL.att+JAT`):

    A   the errors decoded before are read a second time, against the first pass's mixture: what the memory predicted before any symbol of the row was known. FM's own errors
        (all that E092's head reads) hold what the memory has explained already.
    J   a judge: a small network per candidate and block, over what the evidence says of the candidate so far, its distance, its place and its own errors, adds to the logarithms
        of the ranges' weights. E092's head adds up the channels' likelihoods with temperatures that are the same for every row and candidate.
    T   a third stage on the coded mixture: the symbol's place in the mixture that was to code it, as a normal score, at the channels decoded before, shifts and stretches the
        next channel's mixture (PAQ's final probability refinement, with the row's own earlier channels as its context, learnt with the head).
    W   a wider head: every width twice E092's, eight attentions.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .fcgs_combined_reader import CombinedReader, Order, widened
from .fcgs_error_memory import FLOOR, bin_mass
from .fcgs_memory import NEAR
from .fcgs_sites import PAIRS

LETTERS = "AJTW"
JUDGE, THIRD = 16, 32                                                  # widths of the two small networks
EDGE = 6.5                                                             # normal scores of a bin's edges are cut here
KEEP = 1e-3                                                            # the coded mixture's own share after the third stage


def score(x: torch.Tensor, means: torch.Tensor, scales: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """The normal score of the point x [n, c] of a mixture [n, c, K], taken from the nearer tail."""
    t = (x[..., None] - means) / (scales * math.sqrt(2.0))
    below, above = (0.5 * (probs * torch.erfc(s * t)).sum(-1) for s in (-1, 1))
    z = torch.special.ndtri(torch.minimum(below, above).clamp(1e-12, 0.5))
    return torch.where(below < above, z, -z).clamp(-EDGE, EDGE)


def between(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The mass of N(0, 1) between a <= b, from the nearer tail."""
    flip = a + b > 0
    a, b = torch.where(flip, -b, a), torch.where(flip, -a, b)
    return 0.5 * (torch.erfc(-b / math.sqrt(2.0)) - torch.erfc(-a / math.sqrt(2.0)))


class RefinedReader(CombinedReader):
    def __init__(self, stream: str, form: str, own: bool, post: bool, letters: str = "", **kw):
        assert set(letters) <= set(LETTERS) and post and kw.get("past"), letters
        if "W" in letters:
            kw.update(hidden=2 * kw.get("hidden", 128), rep=2 * kw.get("rep", 48), emb=2 * kw.get("emb", 16), heads=8, key_dim=2 * kw.get("key_dim", 16))
        self.letters = letters
        super().__init__(stream, form, own, post, **kw)
        C = self.C
        assert len(self.by_block.here) == C, "blocks of one channel"
        if "A" in letters:                                               # (FM's shift, b, a) from w and log w^2, beside z's
            self.lin_past = nn.Parameter(torch.zeros(C, 3, 4 * C))
            if form != "const":
                self.read_past = widened_plain(self.read_past, 2 * C)
        if "J" in letters:
            reads = self.R + 3 + 1 + 5 + 1 + 3 + (4 if self.colour else 0) + (PAIRS if self.around else 0)
            self.judge = nn.Sequential(nn.Linear(reads, JUDGE), nn.GELU(), nn.Linear(JUDGE, self.R))
            nn.init.zeros_(self.judge[-1].weight)
            nn.init.zeros_(self.judge[-1].bias)
        if "T" in letters:
            self.lin_third = nn.Parameter(torch.zeros(C, 2, 2 * C))      # (shift, log stretch) from r and r^2 - 1
            self.read_third = nn.Linear(2 * C, THIRD, bias=False)
            self.emb_third = nn.Parameter(0.1 * torch.randn(C, 16))
            self.third = nn.Sequential(nn.Linear(THIRD + 16, 64), nn.GELU(), nn.Linear(64, 2))
            nn.init.zeros_(self.third[-1].weight)
            nn.init.zeros_(self.third[-1].bias)

    def constants(self) -> list:
        return [*super().constants(), *([self.lin_third] if "T" in self.letters else [])]

    def _orders(self) -> None:
        super()._orders()
        U = len(self.by_block.here)
        turn = self.by_block.before.sum(-1)                              # [U] how many channels are decoded before a block
        self.last = torch.stack([(turn[self.by_block.of] == t - 1).float() for t in turn.tolist()]) if U else None                    # [U, C] the channel decoded just before
        self.earlier = self.by_block.before[self.by_block.of]            # [C, C] the channels decoded before each channel

    # ------------------------------------------------------------ the evidence

    def evidence(self, f: dict, s: dict, one: dict | None, x: torch.Tensor, cols, own=slice(None)) -> dict:
        out = super().evidence(f, s, one, x, cols, own)
        if "A" in self.letters:
            m, sc, p = (one[k][:, own] for k in ("means", "scales", "probs"))
            mean = (p * m).sum(-1, keepdim=True)
            var = (p * (sc ** 2 + (m - mean) ** 2)).sum(-1)
            w = (x - mean[..., 0]) * torch.rsqrt(var + 1e-6)
            out.update(w=w.clamp(-3, 3), w2=(w ** 2).clamp(max=36))
        return out

    def so_far(self, ev: dict, unit: int | None = None, f: dict | None = None) -> dict:
        out, us = super().so_far(ev, unit, f), slice(None) if unit is None else slice(unit, unit + 1)
        before = self.by_block.before[us]                                # [U, C]
        if "A" in self.letters:
            again = torch.cat([ev["w"], torch.log((ev["w2"] + 0.05) / 1.05)], -1)[:, None] * before.repeat(1, 2)
            out["past"] = torch.cat([out["past"], again], -1)
        if "J" in self.letters:
            S, L = out["S"], ev["L"]                                     # [n, U, R, 64], [n, 64, C]
            n, U = S.shape[:2]
            total = (L @ before.T).transpose(1, 2)                       # [n, U, 64]
            count = before.sum(-1)
            own = ((f["e"] * torch.exp(-f["lk"])) ** 2).clamp(max=36).mean(-1)
            per = [(torch.log_softmax(S, -1).clamp_min(-20) / 5).transpose(2, 3), (torch.log_softmax(total, -1).clamp_min(-20) / 5)[..., None],
                   (total / count.clamp_min(1)[:, None]).clamp(-10, 0)[..., None] / 5, (L @ self.last[us].T).transpose(1, 2).clamp(-10, 0)[..., None] / 5]
            still = [f["logd"][..., None].clamp(max=8) / 4, torch.stack([(f["gap"] == v).float() for v in range(5)], -1), torch.log(own + 0.05)[..., None]]
            still += [-torch.log(f["like"] + 0.05)] if self.colour else []
            still += [f["apart"]] if self.around else []
            row = torch.stack([out["gain"], out["off"], (count / self.C).expand(n, U)], -1)
            x = torch.cat([*per, torch.cat(still, -1)[:, None].expand(n, U, NEAR, -1), row[:, :, None].expand(n, U, NEAR, 3)], -1)
            out["S"] = S + self.judge(x).transpose(2, 3)
        return out

    def begin(self, n: int, device) -> dict:
        out = super().begin(n, device)
        return {**out, **({k: torch.zeros(n, self.C, device=device) for k in ("w", "w2")} if "A" in self.letters else {})}

    # ------------------------------------------------------------ the third stage

    def moved(self, r: torch.Tensor) -> tuple:
        """(shift, stretch) [n, C] of every channel's mixture from the normal scores r [n, C] of the row's symbols decoded before it."""
        n = r.shape[0]
        seen, mask = torch.cat([r, r ** 2 - 1], -1), self.earlier.repeat(1, 2)                      # [n, 2C], [C, 2C]
        lin = torch.einsum("cof,nf->nco", self.lin_third * mask[:, None], seen)
        read = self.read_third(seen[:, None] * mask)                                               # [n, C, THIRD]
        out = lin + self.third(torch.cat([read, self.emb_third.expand(n, -1, -1)], -1))
        return out[..., 0].clamp(-3, 3), torch.exp(out[..., 1].clamp(-2, 2))

    def bits(self, f: dict, x: torch.Tensor) -> torch.Tensor:
        if "T" not in self.letters:
            return super().bits(f, x)
        means, scales, probs = self(f, x)
        low, high = (score(x + d, means, scales, probs) for d in (-0.5, 0.5))
        shift, stretch = self.moved((0.5 * (low + high)).clamp(-4, 4))
        mass = (probs * bin_mass(x[..., None], means, scales)).sum(-1)
        now = between((low - shift) / stretch, (high - shift) / stretch)
        return -torch.log2(((1 - KEEP) * now + KEEP * mass).clamp_min(FLOOR))


def widened_plain(layer: nn.Linear, extra: int) -> nn.Linear:
    """fcgs_combined_reader.widened for a layer without a bias."""
    out = nn.Linear(layer.in_features + extra, layer.out_features, bias=False)
    with torch.no_grad():
        out.weight.zero_()
        out.weight[:, : layer.in_features] = layer.weight
    return out


__all__ = ["RefinedReader", "Order", "widened"]
