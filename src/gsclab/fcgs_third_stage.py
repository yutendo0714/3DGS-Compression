"""The third stage of gsclab.fcgs_refined_reader's heads (the letter T) where whole scenes are measured and coded.

The head trains on the mass that the stage gives a symbol's bin: the normal scores z of the bin's two edges in the mixture, shifted and stretched by what the row's symbols decoded before say
(`moved`), N(0, 1)'s mass between them, and a share KEEP of the mixture's own. A coder needs the same as cumulative probabilities at the edges of all levels (`warped`), a channel at a time
(`moved_one`), and the score of each decoded symbol in its own mixture (`middle`), which later channels read.

    answer          gsclab.fcgs_passes.answer for heads with the stage, also inside a reader that goes on learning.
"""
from __future__ import annotations

import math

import torch

from . import fcgs_passes
from .fcgs_coded_sizes import at_edges
from .fcgs_error_memory import FLOOR, bin_mass
from .fcgs_head_learning import LearningReader
from .fcgs_refined_reader import KEEP, between, score

TINY = 1e-7                                                              # cumulative probabilities are cut here before their normal score is taken
_plain = fcgs_passes.answer


def inner(reader):
    """The head itself, out of a reader that goes on learning."""
    return reader.reader if isinstance(reader, LearningReader) else reader


def has_third(reader) -> bool:
    return "T" in getattr(inner(reader), "letters", "")


def warped(total: torch.Tensor, shift: torch.Tensor, stretch: torch.Tensor) -> torch.Tensor:
    """The mixtures' cumulative probabilities `total` after the stage."""
    z = torch.special.ndtri(total.clamp(TINY, 1 - TINY))
    return (1 - KEEP) * 0.5 * torch.erfc((shift - z) / (stretch * math.sqrt(2.0))) + KEEP * total


def edges_of(x: torch.Tensor, means: torch.Tensor, scales: torch.Tensor, probs: torch.Tensor) -> tuple:
    return tuple(score(x + d, means, scales, probs) for d in (-0.5, 0.5))


def middle(low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """What later channels read of a decoded symbol."""
    return (0.5 * (low + high)).clamp(-4, 4)


def moved_one(head, r: torch.Tensor, c: int) -> tuple:
    """RefinedReader.moved for the channel c alone: (shift, stretch) [n]; what `r` holds of the channels not decoded yet is not read."""
    seen = torch.cat([r, r ** 2 - 1], -1) * head.earlier[c].repeat(2)
    out = seen @ head.lin_third[c].T + head.third(torch.cat([head.read_third(seen), head.emb_third[c].expand(len(r), -1)], -1))
    return out[:, 0].clamp(-3, 3), torch.exp(out[:, 1].clamp(-2, 2))


def answer(reader, f: dict, x: torch.Tensor, q: torch.Tensor) -> tuple:
    """(bits [n, C], the CDF [2, n, C] at the symbols' edges), both after the third stage if the head has one."""
    if not has_third(reader):
        return _plain(reader, f, x, q)
    head = inner(reader)
    means, scales, probs = reader(f, x)
    low, high = edges_of(x, means, scales, probs)
    shift, stretch = head.moved(middle(low, high))
    mass = (probs * bin_mass(x[..., None], means, scales)).sum(-1)
    now = between((low - shift) / stretch, (high - shift) / stretch)
    bits = -torch.log2(((1 - KEEP) * now + KEEP * mass).clamp_min(FLOOR))
    return bits, warped(at_edges(x, q, means * q[:, None], scales * q[:, None], probs), shift, stretch)
