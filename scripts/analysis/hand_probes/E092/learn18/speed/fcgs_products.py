"""The heads' averages over their candidates, as products of many small matrices laid out as cuBLAS likes them.

A head whose blocks are single channels (gsclab.fcgs_combined_reader) averages 2 or 4 fields [rows x blocks, 64, fields] with 4 or 7 sets of weights [rows x blocks, sets, 64]: a call of
torch.bmm with 12,288 products of small matrices for 256 rows of feq, 98,304 for 2,048. How the factors lie in memory decides which kernel cuBLAS takes, and the times are up to 60 times
apart (2026-12-27, milliseconds, the shortest of 40 runs on the shared card; scripts/analysis/hand_probes/E092/e092_products_bench.py):

    products of [4, 64] and [64, 2]      12,288    98,304        products of [7, 64] and [64, 4]      12,288    98,304
    weights stored as [64, 4]             4.605     9.871                                              5.763     9.315
    both as they are written              0.151     1.577                                              0.361    13.210
    here                                  0.060     0.214                                              0.090     0.362
    the gradient by the weights: before   2.858     8.790                                              5.375    14.682
                                 here     0.081     0.370                                              0.223     3.899

They were 44 % of the card's time in a learner's pass over 256 rows of feq. The sums are the same but for the order of their terms: the last bits differ, so both sides of a codec have to go
this way, and a head is asked or trained this way from its first row to its last."""
from __future__ import annotations

import torch

from . import fcgs_combined_reader


class Averages(torch.autograd.Function):
    """torch.bmm(w [B, sets, K], t [B, K, fields]): both factors, and the gradient's, row by row in memory with the K candidates last."""

    @staticmethod
    def forward(ctx, w: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        w, t = w.contiguous(), t.transpose(1, 2).contiguous()
        ctx.save_for_backward(w, t)
        return torch.bmm(t, w.transpose(1, 2)).transpose(1, 2)

    @staticmethod
    def backward(ctx, by: torch.Tensor) -> tuple:
        w, t = ctx.saved_tensors
        return (torch.bmm(by.contiguous(), t) if ctx.needs_input_grad[0] else None,
                torch.bmm(by.transpose(1, 2).contiguous(), w).transpose(1, 2) if ctx.needs_input_grad[1] else None)


class Torch:
    """torch as gsclab.fcgs_combined_reader sees it after `install`: its products of small matrices are `Averages`, all else is torch's own."""

    bmm = staticmethod(Averages.apply)

    def __getattr__(self, name: str):
        return getattr(torch, name)


def install() -> None:
    """The heads of this process average this way. (fcgs_combined_reader itself stays as it is while trainings that began with it last: their saved states hold its digest.)"""
    fcgs_combined_reader.torch = Torch()


__all__ = ["Averages", "install"]
