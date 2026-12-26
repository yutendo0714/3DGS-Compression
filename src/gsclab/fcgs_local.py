"""How a row's channels go together where the row lies, read off its decoded neighbours (the letter L of gsclab.fcgs_combined_train's arms).

The 64 rows of the memory are decoded with all their channels. FM's errors at them in FM's own widths, t_k = (x_k - mu_k) / sig_k [C], are therefore samples of the errors'
joint distribution near the row, and the decoder can estimate from them how the next channel's error follows from those of the row it has decoded already: a regression whose
coefficients belong to the place, while every other use of the row's symbols (the evidence for the copies, `past`) has one set of weights for all scenes. It is what video coders
do between luma and chroma (VVC's cross-component linear model) and lossless image coders between pixels (least-squares adaptive prediction), with a prior learnt over scenes:

    the row's errors y ~ N(m, S),   (m, S) ~ normal-inverse-Wishart(m0, kappa; Psi, nu),   data: the neighbours t_k with the weights
    w_k = exp(a - r_k / l - p log r_k + ...), r_k the distance over the 16th neighbour's.

    mean = (sum w t + kappa m0) / (sum w + kappa)
    P    = nu Psi + sum w (t - mean)(t - mean)^T + kappa (m0 - mean)(m0 - mean)^T + RIDGE (nu + sum w) I = L L^T

One factor L in the coding order gives every channel's regression on all channels before it: with q = L^-1 (y - mean)

    at_c    = mean_c + sum_{b before c} L_cb q_b
    width_c = L_cc sqrt((1 + sum_{b before c} q_b^2) / (nu + sum w + #before)) sqrt(1 + 1 / (sum w + kappa)) exp(b_c)

(the predictive Student-t's place and scale). In front of the errors stand columns that the decoder knows for the row as for the neighbours before the first symbol: where the
neighbour lies (`offsets`, over the 16th's distance) and how much longer the lengths of its surroundings are (gsclab.fcgs_sites, logarithms); the row's own are 0. So the errors may
slope along the place and with the spacing too. m0, Psi, kappa, nu, the weights' numbers and b are learnt with the head, for WEIGHTINGS neighbourhoods of different reach side by side.
A row without neighbours has the weights 0: the prior alone, the same slopes for every scene.
"""
from __future__ import annotations

import torch
from torch import nn

from .fcgs_memory import NEAR
from .fcgs_sites import LENGTHS, PAIRS

WEIGHTINGS = 2                                                         # neighbourhoods of different reach
CUT = 5.0                                                              # errors beyond so many widths count as that many
RIDGE = 1e-3                                                           # what every row's error, the prior's rows too, has of its own (a variance)
MOST = 3.0                                                             # a candidate weighs at most e^3
TINY = 1e-6                                                            # the least pivot


def steps_of(P: torch.Tensor) -> tuple:
    """(L, L^-1) of positive definite matrices P [n, D, D] = L L^T, by elimination column after column (kernels only: nothing waits for the CPU, so CUDA graphs can hold it)."""
    n, D = P.shape[0], P.shape[-1]
    left, right = P.clone(), torch.diag_embed(torch.ones_like(P[..., 0]))
    L, inverse = torch.zeros_like(P), torch.zeros_like(P)
    for j in range(D):
        d = torch.rsqrt(left[:, j, j].clamp_min(TINY))[:, None]
        column, row = left[:, j:, j] * d, right[:, j, : j + 1] * d
        L[:, j:, j] = column
        inverse[:, j, : j + 1] = row
        if j + 1 < D:
            low = column[:, 1:, None]
            left[:, j + 1:, j + 1:].addcmul_(low, column[:, None, 1:], value=-1)
            right[:, j + 1:, : j + 1].addcmul_(low, row[:, None], value=-1)
    return L, inverse


class Factor(torch.autograd.Function):
    """`steps_of` with its gradient in closed form (I. Murray, Differentiation of the Cholesky decomposition, 2016), so that the steps leave nothing behind for it."""

    @staticmethod
    def forward(ctx, P):
        L, inverse = steps_of(P)
        ctx.save_for_backward(L, inverse)
        return L, inverse

    @staticmethod
    def backward(ctx, by_L, by_inverse):
        L, inverse = ctx.saved_tensors
        up = inverse.transpose(-1, -2)
        g = torch.tril(by_L - up @ torch.tril(by_inverse) @ up)         # d(L^-1) = -L^-1 dL L^-1
        phi = torch.tril(L.transpose(-1, -2) @ g)
        phi = phi - 0.5 * torch.diag_embed(phi.diagonal(dim1=-2, dim2=-1))
        g = up @ phi @ inverse
        return 0.5 * (g + g.transpose(-1, -2))


class Relations(nn.Module):
    """One stream's prior and weights. `turns` in the calls: the coding order as matrices (Relations.turns_of)."""

    def __init__(self, channels: int, gaps: int, around: bool, colour: bool, weightings: int = WEIGHTINGS):
        super().__init__()
        H, self.gaps, self.front = weightings, gaps, 3 + (LENGTHS if around else 0)
        self.H, self.D = H, self.front + channels
        self.at0 = nn.Parameter(torch.zeros(H, self.D))
        self.tri = nn.Parameter(torch.eye(self.D).repeat(H, 1, 1))
        self.log_nu, self.log_kappa = nn.Parameter(torch.full((H,), 1.5)), nn.Parameter(torch.zeros(H))
        self.log_length = nn.Parameter(torch.tensor([3.0 ** h for h in range(H)]).log())
        self.power, self.log_weight = nn.Parameter(torch.full((H,), 0.5)), nn.Parameter(torch.zeros(H))
        self.lin_gap = nn.Parameter(torch.zeros(H, gaps))
        self.lin_apart = nn.Parameter(torch.zeros(H, LENGTHS + PAIRS)) if around else None
        self.lin_like = nn.Parameter(torch.zeros(H, 8)) if colour else None
        self.log_width = nn.Parameter(torch.zeros(H, channels))

    def turns_of(self, of: torch.Tensor, before: torch.Tensor) -> dict:
        """The coding order as matrices. `of` [C]: each live channel's block, `before` [blocks, C]: ones at the channels decoded before a block. "to" [C, C] takes a field of the live
        channels into the order of the turns, "before" [C, D] in that order: ones at the columns known before a channel's block, those in front first."""
        to = nn.functional.one_hot(torch.sort(of, stable=True).indices, len(of)).float().T         # the live channel (row) at each turn (column)
        return {"to": to, "before": nn.functional.pad(to.T @ before[of] @ to, (self.front, 0), value=1.0)}

    def columns(self, f: dict) -> torch.Tensor:
        """What stands in front of the candidates' errors [n, 64, front]."""
        out = [(f["offsets"] * torch.exp(-0.5 * f["logd"][:, 15:16, None])).clamp(-6, 6)]
        return torch.cat([*out, -f["apart"][..., :LENGTHS]] if self.lin_apart is not None else out, -1)

    def weights(self, f: dict) -> torch.Tensor:
        """log w [n, H, 64] of the candidates."""
        r = 0.5 * (f["logd"] - f["logd"][:, 15:16])                                                # log of the distance over the 16th's
        logw = self.log_weight - torch.exp(r)[..., None] / self.log_length.exp() - self.power * r[..., None].clamp_min(-2.3)       # [n, 64, H]
        logw = logw + torch.stack([(f["gap"] == v).to(logw.dtype) for v in range(self.gaps)], -1) @ self.lin_gap.T
        if self.lin_apart is not None:
            d, rest = f["apart"][..., :LENGTHS], f["apart"][..., LENGTHS:]
            logw = logw + torch.cat([-0.5 * d ** 2, -d.abs(), rest], -1) @ self.lin_apart.T
        if self.lin_like is not None:
            logw = logw + torch.cat([-0.5 * f["like"], -torch.log(f["like"] + 0.05)], -1) @ self.lin_like.T
        return logw.clamp(-20, MOST).transpose(1, 2)

    def learnt(self, f: dict, e: torch.Tensor, lk: torch.Tensor, turns: dict) -> dict:
        """What the candidates' errors e, log widths lk [n, 64, C] say about the place: the mean, the factor and its inverse in the coding order, and the weight behind them."""
        n, D = e.shape[0], self.D
        t = torch.cat([self.columns(f), (e * torch.exp(-lk)).clamp(-CUT, CUT) @ turns["to"]], -1)  # [n, 64, D]
        logw = self.weights(f)
        if "bare" in f:                                                                            # rows without candidates: the prior alone
            logw = logw - 40.0 * (f["bare"] > 0.5).to(logw.dtype)[:, None, None]
        w, kappa, nu = logw.exp(), self.log_kappa.exp(), self.log_nu.exp()
        total = w.sum(-1)                                                                          # [n, H]
        mean = (w @ t + kappa[:, None] * self.at0) / (total + kappa)[..., None]                    # [n, H, D]
        apart = (t[:, None] - mean[:, :, None]) * torch.exp(0.5 * logw)[..., None]                 # [n, H, 64, D]
        off = (self.at0 - mean) * torch.exp(0.5 * self.log_kappa)[:, None]
        tri = torch.tril(self.tri)
        own = (RIDGE * (nu + total))[..., None].expand(-1, -1, D)                                  # (so the least pivot stands out from the sums' rounding)
        P = nu[:, None, None] * (tri @ tri.transpose(-1, -2)) + apart.transpose(-1, -2) @ apart + off[..., None] * off[..., None, :] + torch.diag_embed(own)
        L, inverse = Factor.apply(P.reshape(n * self.H, D, D))
        return {"mean": mean, "L": L.view(n, self.H, D, D), "inverse": inverse.view(n, self.H, D, D), "total": total}

    def predict(self, known: dict, y: torch.Tensor, turns: dict) -> tuple:
        """(place, log width) [n, C, H] of every live channel's error in FM's widths, from the row's own errors y [n, C] (cut at CUT) in the channels decoded before it; what y
        holds in the others does not count."""
        before, F = turns["before"], self.front
        y = nn.functional.pad(y @ turns["to"], (F, 0))                                             # (the row's own columns in front are 0)
        q = (known["inverse"] @ (y[:, None] - known["mean"])[..., None])[..., 0]                   # [n, H, D]: q_c of the columns up to c only
        at = known["mean"][..., F:] + ((known["L"][..., F:, :] * before) @ q[..., None])[..., 0]
        own = (known["L"][..., F:, :] ** 2 * (1 - before)).sum(-1)                                 # (of a block of several channels: also the ones beside it)
        df = known["total"][..., None] + self.log_nu.exp()[:, None] + before.sum(-1)
        wide = torch.log1p(1 / (known["total"] + self.log_kappa.exp()))[..., None]
        ls = 0.5 * (torch.log(own) + torch.log1p((q ** 2) @ before.T) - torch.log(df) + wide) + self.log_width
        return (at @ turns["to"].T).transpose(1, 2), (ls @ turns["to"].T).transpose(1, 2)


__all__ = ["CUT", "NEAR", "WEIGHTINGS", "Factor", "Relations", "steps_of"]
