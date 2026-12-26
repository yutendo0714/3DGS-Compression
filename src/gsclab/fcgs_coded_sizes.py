"""The sizes of the files FCGS's arithmetic coder writes, to the bit, without its tables.

fcgs_dict.encode_mixed_chunks (FCGS's encoder_gaussian_mixed_chunk byte for byte) builds, for every component of the
mixture, the CDF at every level of a file (up to 100,000 symbols x its span of levels) and waits for the GPU after each:
about 200 waits for a piece of 2,048 rows of fea, most of the time of a whole-scene measurement (E091's profile of
2026-12-26). But the coder reads two numbers of each symbol's row, the CDF at its lower and at its upper edge
(encode_arithmetic_kernel in FCGS's arithmetic_kernel.cu):

    c_low  = round(CDF[sym] (2^16 - (levels - 1))) + sym
    c_high = 2^16 for the file's last level, else round(CDF[sym + 1] (2^16 - (levels - 1))) + sym + 1

`intervals` computes these two integers per symbol with the kernel's own operations in single precision (the edge
(level - 0.5) q in double precision, erfc, the products with the weights summed in the components' order, the clamp, the
rounding to even), and `Sizes` gives them to the same coder as a table of two columns: its symbol 0 at a span of 3 levels
has c_low = round(65534 T0) and c_high = round(65534 T1) + 1, so T0 = c_low / 65534 and T1 = (c_high - 1) / 65534 (integers
up to 2^16 come back exactly). FCGS's runs of 10,000 symbols are coded apart, so the runs of several files, channel groups,
mixtures and pieces of rows go through the coder together; a run's end is filled with symbols of the full interval (0 to
2^16), which change neither the coder's state nor its bytes. tests/test_gsclab.py compares the sizes with encode_mixed_chunks'.
"""
from __future__ import annotations

import torch

RUN = 10_000                           # FCGS's chunk_size_cuda: symbols the coder codes apart
FULL = 2 ** 16                         # its precision
SQRT2 = 2.0 ** 0.5


@torch.no_grad()
def spans(x: torch.Tensor, q: torch.Tensor, chunk: int) -> tuple:
    """(levels v, their file's lowest and highest level) [n] of the symbols x (steps q), files of `chunk` symbols."""
    v = torch.round(x / q)
    n, files = v.shape[0], -(-v.shape[0] // chunk)
    whole = torch.cat([v, v[-1:].expand(files * chunk - n)]).view(files, chunk)
    lo, hi = whole.aminmax(dim=1)
    of = torch.arange(n, device=v.device) // chunk
    return v, lo[of], hi[of]


@torch.no_grad()
def at_edges(v: torch.Tensor, q: torch.Tensor, means: torch.Tensor, scales: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """[2, ...] the CDF of mixtures [..., components] in the symbols' units at the lower and the upper edge of the levels v."""
    d = q.double()
    edges = torch.stack([((v.double() - 0.5) * d).float(), ((v.double() + 0.5) * d).float()])                  # [2, n]
    cdf = 0.5 * torch.erfc(-(edges[..., None] - means) / (scales.clamp_min(1e-9) * SQRT2)) * probs             # [2, n, K]
    total = cdf[..., 0].clone()
    for k in range(1, cdf.shape[-1]):
        total += cdf[..., k]
    return total.clamp_(0.0, 1.0)


@torch.no_grad()
def intervals(v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, q: torch.Tensor, means: torch.Tensor, scales: torch.Tensor,
              probs: torch.Tensor) -> tuple:
    """(c_low, c_high) [n], as floats holding integers, of symbols at levels v under mixtures [n, components] in the symbols' units."""
    return bounds(at_edges(v, q, means, scales, probs), v, lo, hi)


@torch.no_grad()
def bounds(total: torch.Tensor, v: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> tuple:
    """`intervals` from the CDF at the edges, for files whose lowest and highest levels are lo and hi."""
    sym = v - lo
    top = FULL - (hi - lo + 1)                                                                                 # 2^16 - (levels - 1)
    low = torch.round(total[0] * top) + sym
    return low, torch.where(v == hi, torch.full_like(low, FULL), torch.round(total[1] * top) + sym + 1)


class Sizes:
    """Counts the coded bits per name: `add` a sequence of files' symbols, then read `bits` after `flush`."""

    def __init__(self, chunk: int, runs: int = 600):
        assert chunk % RUN == 0, chunk
        self.chunk, self.limit, self.bits, self.held, self.names = chunk, runs, {}, [], []

    @torch.no_grad()
    def add(self, name, low: torch.Tensor, high: torch.Tensor) -> None:
        """One group's symbols [n] in order, their files of `chunk` symbols one after another; [m, n]: m groups of n symbols, each in files of
        its own. A list of names: the same bytes are counted for each of them."""
        low, high = (t.reshape(-1, t.shape[-1]) for t in (low, high))
        (m, n), names = low.shape, tuple(name) if isinstance(name, list) else (name,)
        runs = -(-n // RUN)
        table = torch.stack([low, high - 1], -1)
        pad = table.new_zeros(m, runs * RUN - n, 2)
        pad[..., 1] = FULL - 1
        self.held.append((torch.cat([table, pad], 1) / (FULL - 2)).view(-1, 2))
        self.names += [names] * (m * runs)
        # the files' heads: 3 words (lowest and highest level, length of the counts), and a 4-byte count per run
        for one in names:
            self.bits[one] = self.bits.get(one, 0) + m * (32 * runs + 96 * -(-n // self.chunk))
        if len(self.names) >= self.limit:
            self.flush()

    @torch.no_grad()
    def flush(self) -> dict:
        import arithmetic

        if self.held:
            table = torch.cat(self.held)
            sym = torch.zeros(table.shape[0], dtype=torch.int16, device=table.device)
            _, count = arithmetic.arithmetic_encode(sym, table, RUN, table.shape[0], 3)
            for names, c in zip(self.names, count.tolist()):
                for name in names:
                    self.bits[name] += 8 * c
            self.held, self.names = [], []
        return self.bits
