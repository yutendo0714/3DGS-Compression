"""E077 (docs/experiments/E077_fcgs_part_token.md): per-part tokens for E069's extra component (the review's H-B,
Scene Token; the auto-decoder form). Pieces shared by the training run and the evaluations:

  TokenExtra   E069's Extra with one more input: a token z (token_dim numbers) of the part, through a learnt
               projection added to the first layer's output (where E075's adjustment T added one vector).
  FixedToken   a TokenExtra with one part's (dequantised) token fixed: the interface of E069's extras (extra(r)), so
               fcgs_dict.stream_bits, coded_rows and decode_check code a part with its token unchanged.
  fit_token    the encoder's search for a part's token: Adam on z alone (the networks frozen) over rows drawn from the
               part, from zero.
  quantise     the token as sent: its largest magnitude as float16 and 8 bits a number (-127..127 of it); the
               decoder's values are the same arithmetic on the same integers.
"""
import torch
from torch import nn

from .fcgs_dict import STREAMS, Extra, _rows, fcgs_components
from .fcgs_entropy import Grids, mixture_bits

HALF = 127
BITS_PER_NUMBER = 8
SCALE_BITS = 16
FIT_ROWS = 32768
FIT_STEPS = 300
FIT_LR = 1e-2
CHUNK = 8192


class TokenExtra(Extra):
    """E069's extra component; z (rows x token_dim, one part's token on each of its rows) enters through a learnt
    projection added to the first layer's output. The projection's weight starts as nn.Linear's (not zero: with the
    tokens at zero at the start, the tokens then get a gradient), its bias at zero."""

    def __init__(self, stream: str, form: str, width: int = 256, entries: int = 128, heads: int = 8, seed: int = 0,
                 token_dim: int = 32):
        super().__init__(stream, form, width, entries, heads, seed)    # the same start as E069's arm of this seed
        self.token_dim = token_dim
        self.token_in = nn.Linear(token_dim, width)
        nn.init.zeros_(self.token_in.bias)          # at the start (tokens zero) the same function as E069's arm

    def forward(self, r: dict):
        shift = self.token_in(r["token"])
        mean, scale, logit = (torch.empty_like(r["x"]) for _ in range(3))
        for j, cols in enumerate(self.groups):
            q = self.query(r, j)
            x = self.post(self.read(self.pre(self.inp(q) + shift)))
            y = torch.cat([self.skip(q), x], -1)
            k = len(cols)
            mean[:, cols] = self.heads_out["mean"](y)[:, :k]
            scale[:, cols] = nn.functional.softplus(self.heads_out["scale"](y)[:, :k]) + 1e-6
            logit[:, cols] = self.heads_out["logit"](y)[:, :k]
        return mean, scale, logit


class FixedToken(nn.Module):
    """A TokenExtra with one token for every row (E069's extra interface: extra(r) -> (mean, scale, logit))."""

    def __init__(self, extra: TokenExtra, token: torch.Tensor):
        super().__init__()
        self.extra = extra
        self.register_buffer("token", token.detach().reshape(1, -1))

    def forward(self, r: dict):
        return self.extra(dict(r, token=self.token.expand(r["x"].shape[0], -1)))


def quantise(z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The token as sent: a scale (the largest magnitude, as float16: SCALE_BITS) and 8 bits a number (integers
    -127..127 of the scale, sent as 0..254). Returns (the integers sent, the values both sides use)."""
    scale = z.abs().max().to(torch.float16).to(z.dtype).clamp_min(1e-8)
    ints = torch.round(z / scale * HALF).clamp(-HALF, HALF).to(torch.int64)
    return ints + HALF, ints.to(z.dtype) / HALF * scale


def token_bits(token_dim: int) -> int:
    return token_dim * BITS_PER_NUMBER + SCALE_BITS


@torch.no_grad()
def fit_rows(model, p: dict, stream: str, generator: torch.Generator, rows: int = FIT_ROWS) -> dict:
    """Random rows of a stream (at most `rows`; the generator draws on the CPU) with their spatial context."""
    grids = Grids(model, p, stream)
    idx = torch.randperm(grids.n, generator=generator)[: min(rows, grids.n)].to(grids.xyz.device)
    r = _rows(p, stream, grids, idx, grids.context(idx))
    del grids
    return r


def fit_token(model, stream: str, extra: TokenExtra, r: dict, steps: int = FIT_STEPS, lr: float = FIT_LR,
              start: torch.Tensor | None = None) -> tuple[torch.Tensor, list[float]]:
    """Adam on the token alone (from zero, or `start`), the gradient of the rows' mean bits accumulated over chunks
    (FCGS's components computed once: they do not depend on the token). Returns the token (not quantised) and the
    curve of the mean bits per row every 50 steps."""
    with torch.no_grad():
        comps = [tuple(t.detach() for t in c) for c in fcgs_components(model, stream, r)]
    z = (torch.zeros(extra.token_dim, device=r["x"].device) if start is None else start.clone()).requires_grad_(True)
    optimiser = torch.optim.Adam([z], lr=lr)
    n = r["x"].shape[0]
    curve = []
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        total = 0.0
        for i in range(0, n, CHUNK):
            sl = slice(i, i + CHUNK)
            rr = {k: v[sl] for k, v in r.items()}
            cc = [tuple(t[sl] for t in c) for c in comps]
            m, s, lg = extra(dict(rr, token=z.expand(rr["x"].shape[0], -1)))
            means, scales, logits = ([c[k] for c in cc] + [e] for k, e in enumerate((m, s, lg)))
            loss = mixture_bits(rr["x"], means, scales, logits, rr["q"]).sum() / n
            loss.backward()
            total += loss.item()
        optimiser.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total, 5))
    return z.detach(), curve


def part_tokens(model, p: dict, extras: dict, generator: torch.Generator, steps: int = FIT_STEPS,
                rows: int = FIT_ROWS) -> dict:
    """Per stream: the part's token as sent (integers), the values, the fitting curve and the largest magnitude."""
    out = {}
    for s in STREAMS:
        r = fit_rows(model, p, s, generator, rows)
        z, curve = fit_token(model, s, extras[s], r, steps)
        ints, values = quantise(z)
        out[s] = {"ints": ints.cpu().tolist(), "values": values, "curve": curve,
                  "scale": float(z.abs().max())}
        del r
    return out
