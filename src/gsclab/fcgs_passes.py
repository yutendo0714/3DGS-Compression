"""The training step of the readers' arms (gsclab.fcgs_error_train.fit), a part of the batch's rows at a time and as captured CUDA
graphs.

With blocks of one channel a step of one arm and stream is about 1,050 small kernels (1,380 with the attentions), and handing them to
the card one by one takes the CPU two to twenty times as long as the card computes (E091's note, 2026-12-26 04:48). Every step is the
same kernels on other numbers, so each piece of the work is captured once (torch.cuda.graph) and handed over as a whole from then on:
the same kernels in the same order, hence the same bits as without.

    open     the gradients and the losses' sums to zero;
    unpack   a pass's rows (`pass_rows` of the batch) in single precision, per stream;
    pass     the loss's share of these rows and its gradient, per arm and stream;
    close    every reader's gradient clipped (the optimiser's step stays outside: its rate changes).

What a captured piece reads and writes keeps its address: the rows are copied into the same tensors, the gradients are never set to
None. All pieces share one pool of memory, as they always run in the order of their capture; the unpacked rows of a stream stay
allocated until its last arm is captured.
"""
from __future__ import annotations

import torch

from .fcgs_error_memory import STREAMS, unpack


class Passes:
    """`readers`: {arm: {stream: reader}}; `rows`: the batch's rows, `pass_rows` of them at a time. Called with a batch
    (RowBuffer.next) it leaves the clipped gradients in place and gives the mean bits a row of every arm and stream, in the order
    [(arm, stream) for stream for arm]."""

    def __init__(self, readers: dict, rows: int, pass_rows: int, clip: float, device: str, graphs: bool):
        assert rows % pass_rows == 0, (rows, pass_rows)
        self.readers, self.rows, self.part, self.clip, self.device = readers, rows, pass_rows, clip, device
        self.graphs = graphs and device == "cuda"
        self.once = {s: {} for s in STREAMS}     # every stream's readers (arms may share one) and the place of their sums
        for i, per in enumerate(readers.values()):
            for s, r in per.items():
                self.once[s].setdefault(r, i)
        self.params = [p for per in self.once.values() for r in per for p in r.parameters()]
        for p in self.params:
            p.grad = torch.zeros_like(p)
        self.sums = torch.zeros(len(STREAMS), len(readers), device=device)
        self.of = torch.tensor([[self.once[s][per[s]] for per in readers.values()] for s in STREAMS], device=device)
        self.inputs, self.shown, self.kept, self.ready = {}, {}, {}, False
        self.pool = torch.cuda.graph_pool_handle() if self.graphs else None

    def __call__(self, batch: dict) -> torch.Tensor:
        if self.graphs and not self.ready:      # once without: what CUDA's libraries set up at their first call cannot be captured
            self._run(batch)
            self.ready = True
        self._run(batch)
        return torch.gather(self.sums, 1, self.of).flatten()

    def _run(self, batch: dict) -> None:
        self._do("open", self._open)
        for j, s in enumerate(STREAMS):
            assert batch[s]["x"].shape[0] == self.rows, (s, batch[s]["x"].shape)
            for at in range(0, self.rows, self.part):
                self._copy(s, {k: v[at: at + self.part] for k, v in batch[s].items()})
                self._do(("unpack", s), lambda: self._unpack(s))
                for r, i in self.once[s].items():
                    self._do((s, i), lambda: self._pass(r, s, self.sums[j, i]))
            self.shown.pop(s, None)             # (its memory is free for the next stream's captures)
        self._do("close", self._close)

    def _do(self, key, work) -> None:
        if not self.ready:
            return work()
        if key not in self.kept:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                work()
            self.kept[key] = graph
        self.kept[key].replay()

    def _copy(self, s: str, part: dict) -> None:
        if s not in self.inputs:
            self.inputs[s] = {k: v.to(self.device, copy=True) for k, v in part.items()}
            return
        for k, v in part.items():
            self.inputs[s][k].copy_(v, non_blocking=True)

    def _open(self) -> None:
        torch._foreach_zero_([p.grad for p in self.params])
        self.sums.zero_()

    def _unpack(self, s: str) -> None:
        f = {k: v for k, v in self.inputs[s].items() if k != "x"}
        self.shown[s] = unpack(f, self.device), self.inputs[s]["x"].float()

    def _pass(self, reader, s: str, into: torch.Tensor) -> None:
        loss = reader.bits(*self.shown[s]).sum() / self.rows
        loss.backward()
        into += loss.detach()

    def _close(self) -> None:
        for per in self.once.values():
            for r in per:
                torch.nn.utils.clip_grad_norm_(r.parameters(), self.clip)
