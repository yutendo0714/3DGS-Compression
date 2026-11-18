"""The rANS coder's real cost of COSA's Gaussian-coded symbols, element by element.

COSA's rate in training, and gsclab.probes.step_oracle.element_bits, use the exact discretised Gaussian
(-log2 p, with the density form below p = 1e-8). The encoder (scaffold_codec.entropy.IndexedGaussianCoder) codes
every symbol with the 16-bit table of its scale level: the pmf over -1024..1024 quantised to frequencies (at
least 1 in 2^16; leading and trailing symbols with no mass cut off) plus an escape symbol. A symbol outside the
kept range costs the escape, a sign bit and exp-Golomb(gamma - 1), gamma being its distance past the range.

The two agree except in the far tails. On counter (E023, Orbit-T, lambda 0.002), the 355 offsets beyond 6 sigma
cost 266 bits each on average in the Gaussian and 19 in the coder, which put the Gaussian 1.75 % above the
offset stream's real bytes (E029's reproduction check). This cost is within 0.02 % of each of the three streams'
real bytes on counter and on room (E013, Orbit-T, lambda 0.002).

coder_element_bits(e, log_step) is step_oracle.element_bits with this cost: the same symbols and scale indices
(ReCo-S's coding at steps 1/(s e^l), the scale index shifted by l / Delta), the bits from the encoder's own
tables. Left out: the block headers (4 + 4 bytes per block) and the rANS flush (4 bytes per block), tens of bytes
per stream. The official coder stores symbols as int16; the cost here is that of the true integer.
"""
from functools import lru_cache

import numpy as np
import torch

from .step_oracle import index_step

PRECISION = 16


@lru_cache(maxsize=None)
def cost_tables(device: str):
    """(bits of every kept symbol (levels, width; NaN past a level's range), escape bits, kept count, first
    symbol) per scale level, from the tables the encoder builds."""
    from scaffold_codec.entropy import build_gaussian_tables

    tables = build_gaussian_tables()
    cdfs = [np.asarray(cdf, dtype=np.int64) for cdf in tables.cdfs]
    cost = np.full((len(cdfs), max(len(c) for c in cdfs)), np.nan)
    escape = np.zeros(len(cdfs))
    for level, cdf in enumerate(cdfs):
        cost[level, :len(cdf)] = PRECISION - np.log2(np.diff(cdf, prepend=0))
        escape[level] = PRECISION - np.log2((1 << PRECISION) - cdf[-1])
    length = np.array([len(c) for c in cdfs], dtype=np.int64)
    first = np.array(list(tables.offsets), dtype=np.int64)
    return tuple(torch.from_numpy(a).to(device) for a in (cost, escape, length, first))


def symbol_bits(symbols: torch.Tensor, level: torch.Tensor) -> torch.Tensor:
    """Bits the encoder spends on each integer symbol coded with the table of its scale level (in [0, 127])."""
    cost, escape, length, first = cost_tables(str(symbols.device))
    level = level.long()
    value = symbols.long() - first[level]
    kept = length[level]
    inside = (value >= 0) & (value < kept)
    gamma = torch.where(value < 0, -value, value - kept + 1).clamp_min(1)
    _, digits = torch.frexp(gamma.double())                      # bit length of gamma, exactly
    escaped = escape[level] + 1.0 + (2.0 * digits.double() - 1.0)   # escape, sign, exp-Golomb(gamma - 1)
    return torch.where(inside, cost[level, value.clamp(0, cost.shape[1] - 1)], escaped)


def coder_element_bits(e, log_step) -> torch.Tensor:
    """step_oracle.element_bits with the encoder's real cost instead of the exact Gaussian."""
    from scaffold_codec.entropy import GAUSSIAN_SCALE_LEVELS

    symbols = ((e["x"] - e["mean"]) * e["scale"] * log_step.exp()).round()
    level = (e["index"] + log_step / index_step()).round().clamp(0, GAUSSIAN_SCALE_LEVELS - 1)
    return symbol_bits(symbols, level)
