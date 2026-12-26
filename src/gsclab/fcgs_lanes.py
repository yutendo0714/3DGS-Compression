"""An entropy coder whose decoder is a few tensor operations a round, so that it can stand inside a captured CUDA graph
(gsclab.fcgs_quick_codec): rANS with 64-bit states and 32-bit words (Duda 2013; the layout of ryg_rans' rans64), `lanes` states that
share one stream of words.

A block of symbols is coded in rounds of `lanes` symbols: symbol i of a block belongs to lane i % lanes, round i // lanes. In a round every lane decodes
its symbol from its state alone; the lanes whose state fell under LOW then take the next words of the stream, in the lanes' order. The
file holds the lanes' last states (8 bytes each) and the words. Nothing is flushed between blocks: FCGS's coder
(arithmetic_encode) decodes runs of 10,000 symbols one after another, 4 bytes and a wait for the card each.

    table       the cumulative probabilities of Gaussian mixtures at the symbols' edges, as whole numbers of 2^-16, every level at least one;
    Decoder     `block(table, counted)`: the next symbols, one for each row of the table;
    Encoder     `block(start, freq)` in the decoder's order, `bytes()` at the end (rANS codes backwards, so it waits for the last block).
"""
from __future__ import annotations

import math

import numpy as np
import torch

BITS = 16                                            # a symbol's probability is a whole number of 2^-16
LOW = 2 ** 31                                        # a state between two symbols is in [2^31, 2^63)
WORD = 2 ** 32
ROOM = 2 ** 24                                       # numbers of a table computed at once


def table(means: torch.Tensor, scales: torch.Tensor, probs: torch.Tensor, lo: torch.Tensor, levels: torch.Tensor, size: int, warp=None) -> torch.Tensor:
    """[n, size + 1] int64: the cumulative probabilities of the mixtures [n, K] (in steps: a symbol v has the bin v -/+ 1/2) at the lower edges
    of the symbols lo, lo + 1, ... (`lo`, `levels`: tensors of one whole number; the graphs keep them). 0 at the first, 2^16 from the edge `levels`
    on (what lies beyond the levels goes to the outermost two), at least 1 between two edges before. `warp`: what is done to the mixtures' cumulative
    probabilities [n, size + 1] first (it keeps their order)."""
    i, K = torch.arange(size + 1, device=means.device), means.shape[1]
    edge, total, part = lo + i - 0.5, 0.0, max(1, ROOM // (len(means) * (size + 1)))
    for a in range(0, K, part):
        m, s, p = (t[:, a: a + part, None] for t in (means, scales, probs))
        total = total + (p * 0.5 * torch.erfc((m - edge) / (s * math.sqrt(2.0)))).sum(1)
    total = total if warp is None else warp(total.clamp(0, 1))
    left = 2 ** BITS - levels
    t = torch.where((i > 0) & (i < levels), torch.floor(total.clamp(0, 1) * left).long(), torch.where(i > 0, left, 0))
    return torch.cummax(t, 1).values + torch.minimum(i, levels)      # (a sum of rounded parts may fall by a hair)


class Decoder:
    """Files of at most `most` bytes (Encoder.bytes()), one after another (`load`). The states (`x` [lanes]), the place of the next word (`at` [])
    and the words lie in tensors that never move."""

    def __init__(self, most: int, lanes: int, device):
        self.lanes, self.most, self.size = lanes, most // 4, 0
        self.x = torch.zeros(lanes, dtype=torch.int64, device=device)
        self.words = torch.zeros(self.most + 1, dtype=torch.int64, device=device)                 # (one more: read where nothing is needed)
        self.at = torch.zeros((), dtype=torch.int64, device=device)

    def load(self, data: bytes) -> None:
        words = np.frombuffer(data, "<u4", offset=8 * self.lanes).astype(np.int64)
        self.size = len(words)
        assert self.size <= self.most, (self.size, self.most)
        self.x.copy_(torch.from_numpy(np.frombuffer(data, "<u8", self.lanes).astype(np.int64)))
        self.words[: self.size] = torch.from_numpy(words).to(self.words.device)
        self.at.zero_()

    def block(self, table: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
        """The symbols (levels) [n] under the rows of `table` [n, size + 1]; `counted` [n] bool: the rows that are in the file (the
        others give 0 and touch nothing). n is a multiple of the number of lanes."""
        n, out = len(table), []
        assert n % self.lanes == 0, (n, self.lanes)
        for i in range(0, n, self.lanes):
            t, real = table[i: i + self.lanes], counted[i: i + self.lanes]
            slot = self.x & (2 ** BITS - 1)
            s = torch.searchsorted(t, slot[:, None], right=True) - 1
            start, end = torch.gather(t, 1, s)[:, 0], torch.gather(t, 1, s + 1)[:, 0]
            x = (end - start) * (self.x >> BITS) + slot - start
            need = (x < LOW) & real
            place = self.at + torch.cumsum(need, 0) - 1
            x = torch.where(need, (x << 32) | self.words[torch.where(need, place, self.most)], x)
            self.x.copy_(torch.where(real, x, self.x))
            self.at += need.sum()
            out.append(torch.where(real, s[:, 0], 0))
        return torch.cat(out)

    def done(self) -> None:
        """The file is read to its end, and every state is back where the encoder began."""
        assert int(self.at) == self.size and bool((self.x == LOW).all()), (int(self.at), self.size)


class Encoder:
    def __init__(self, lanes: int):
        self.lanes, self.starts, self.freqs = lanes, [], []

    def block(self, start: np.ndarray, freq: np.ndarray) -> None:
        """The next block's symbols, in the decoder's order: where each one's probability begins and its width [n], in 2^-16."""
        self.starts.append(np.asarray(start, dtype=np.uint16))
        self.freqs.append(np.asarray(freq, dtype=np.uint16))          # (2^16 itself, a table of one level, needs no coding)

    def bytes(self) -> bytes:
        lanes, x, words = self.lanes, np.full(self.lanes, LOW, dtype=np.uint64), []
        for start, freq in zip(reversed(self.starts), reversed(self.freqs)):
            for i in range((len(start) - 1) // lanes * lanes, -1, -lanes):
                c, f = start[i: i + lanes].astype(np.uint64), freq[i: i + lanes].astype(np.uint64)
                s = x[: len(f)]
                full = s >= (np.uint64((LOW >> BITS) << 32) * f)
                if full.any():
                    words.append((s[full] & np.uint64(WORD - 1)).astype("<u4"))
                    s = np.where(full, s >> np.uint64(32), s)
                d, r = np.divmod(s, f)
                x[: len(f)] = (d << np.uint64(BITS)) + r + c
        return x.astype("<u8").tobytes() + b"".join(w.tobytes() for w in reversed(words))
