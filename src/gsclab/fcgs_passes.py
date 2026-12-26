"""The training step of the readers' arms (gsclab.fcgs_error_train.fit), a part of the batch's rows at a time and as captured CUDA
graphs (Passes); and the readers' answers in a whole-scene measurement (gsclab.fcgs_scene_errors.stream_bits), captured too (Answers).

With blocks of one channel a step of one arm and stream is about 1,050 small kernels (1,380 with the attentions), and handing them to
the card one by one takes the CPU two to twenty times as long as the card computes (E091's note, 2026-12-26 04:48). Every step is the
same kernels on other numbers, so each piece of the work is captured once (torch.cuda.graph) and handed over as a whole from then on:
the same kernels in the same order, hence the same bits as without.

    open     the gradients and the losses' sums to zero;
    unpack   a pass's rows (`pass_rows` of the batch) in single precision, per stream;
    pass     the loss's share of these rows and its gradient, per arm and stream;
    close    every reader's gradient clipped (the optimiser's step stays outside: its rate changes).

A loss or a gradient that is not finite is counted (`lost`, a reader and stream) and counts as 0: that reader learns nothing from the step, the others go on.

What a captured piece reads and writes keeps its address: the rows are copied into the same tensors, the gradients are never set to
None. All pieces share one pool of memory, as they always run in the order of their capture; the unpacked rows of a stream stay
allocated until its last arm is captured.
"""
from __future__ import annotations

import torch

from . import fcgs_error_train as ET
from .fcgs_coded_sizes import at_edges
from .fcgs_error_memory import STREAMS, mixture_bits, unpack


def captured(work, pool):
    """`work` as a CUDA graph with the memory of `pool`. Nobody pins memory meanwhile: a thread that asks the driver for new pinned memory while another captures is
    refused, and the capture is lost (torch's capture mode "global"; a training's first graphs met the row buffer's first batches on 2026-12-26)."""
    graph = torch.cuda.CUDAGraph()
    with ET.ALONE, torch.cuda.graph(graph, pool=pool):
        work()
    return graph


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
        self.sums, self.lost = (torch.zeros(len(STREAMS), len(readers), device=device) for _ in range(2))
        self.of = torch.tensor([[self.once[s][per[s]] for per in readers.values()] for s in STREAMS], device=device)
        self.inputs, self.shown, self.kept, self.ready = {}, {}, {}, False
        self.pool = torch.cuda.graph_pool_handle() if self.graphs else None

    def __call__(self, batch: dict) -> torch.Tensor:
        if self.graphs and not self.ready:      # once without: what CUDA's libraries set up at their first call cannot be captured
            self._run(batch)
            self.ready = True
        self._run(batch)
        return torch.gather(self.sums, 1, self.of).flatten()

    def lost_of(self) -> list:
        """The passes and steps so far that were not finite, in the order of a call's answer."""
        return [int(v) for v in torch.gather(self.lost, 1, self.of).flatten().tolist()]

    def _run(self, batch: dict) -> None:
        self._do("open", self._open)
        for j, s in enumerate(STREAMS):
            assert batch[s]["x"].shape[0] == self.rows, (s, batch[s]["x"].shape)
            for at in range(0, self.rows, self.part):
                self._copy(s, {k: v[at: at + self.part] for k, v in batch[s].items()})
                self._do(("unpack", s), lambda: self._unpack(s))
                for r, i in self.once[s].items():
                    self._do((s, i), lambda: self._pass(r, s, self.sums[j, i], self.lost[j, i]))
            self.shown.pop(s, None)             # (its memory is free for the next stream's captures)
        self._do("close", self._close)

    def _do(self, key, work) -> None:
        if not self.ready:
            return work()
        if key not in self.kept:
            self.kept[key] = captured(work, self.pool)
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

    def _pass(self, reader, s: str, into: torch.Tensor, lost: torch.Tensor) -> None:
        loss = reader.bits(*self.shown[s]).sum() / self.rows
        loss.backward()
        loss = loss.detach()
        into += torch.nan_to_num(loss, 0.0, 0.0, 0.0)
        lost += (~torch.isfinite(loss)).float()

    def _close(self) -> None:
        for j, per in enumerate(self.once.values()):
            for r, i in per.items():
                norm = torch.nn.utils.clip_grad_norm_(r.parameters(), self.clip)
                self.lost[j, i] += (~torch.isfinite(norm)).float()
                for p in r.parameters():
                    p.grad.nan_to_num_(0.0, 0.0, 0.0)


def answer(reader, f: dict, x: torch.Tensor, q: torch.Tensor) -> tuple:
    """(bits [n, C] of the rows' symbols x (steps) under the reader's mixtures, the mixtures' CDF [2, n, C] at the symbols' edges in the symbols'
    units: q [C] the live channels' steps)."""
    means, scales, probs = reader(f, x)
    return mixture_bits(x, means, scales, probs), at_edges(x, q, means * q[:, None], scales * q[:, None], probs)


class Answers:
    """What readers say of the rows of a measurement (`answer`, no gradients), a part of the rows at a time where a reader computes
    many blocks at once (`rows_of`). With `graphs` every reader's work on a part is captured at its first call and replayed from then
    on, on the same tensors (the reader's weights among them: it may learn in between): a shorter part leaves their other rows as they
    were, and the answers there aside. The answers are copied out before the next replay, so the graphs, which share one pool, may be
    replayed in any order; `pool`: that of a training's Passes, between whose steps the measurement comes. `units`: fcgs_error_train.in_parts'."""

    def __init__(self, graphs: bool, units: int = 12, pool=None):
        self.graphs, self.units = graphs and torch.cuda.is_available(), units
        self.shown, self.kept = {}, {}
        self.pool = pool if pool is not None or not self.graphs else torch.cuda.graph_pool_handle()

    def rows_of(self, reader) -> int:
        parts = -(-len(reader.by_block.here) // self.units) if getattr(reader, "updates", False) else 1
        return -(-ET.PIECE // parts)

    @torch.no_grad()
    def __call__(self, asked: dict, f: dict, x: torch.Tensor, q: torch.Tensor) -> dict:
        """{name: `answer`} of the readers `asked` ({name: reader}, all of one stream) for at most a piece of rows with the features f."""
        got, sizes = {a: [] for a in asked}, {}
        for a, r in asked.items():
            sizes.setdefault(self.rows_of(r), {})[a] = r
        for rows, readers in sizes.items():
            for i in range(0, len(x), rows):
                part, xs = {k: v[i: i + rows] for k, v in f.items()}, x[i: i + rows]
                if self.graphs:
                    shown = self._show(next(iter(readers.values())).stream, rows, part, xs, q, any(getattr(r, "bare", False) for r in readers.values()))
                for a, r in readers.items():
                    if self.graphs:
                        self._replay(r, shown)
                        got[a].append((shown["_bits"][: len(xs)].clone(), shown["_edges"][:, : len(xs)].clone()))
                    else:
                        got[a].append(answer(r, part, xs, q))
        return {a: v[0] if len(v) == 1 else (torch.cat([t[0] for t in v]), torch.cat([t[1] for t in v], 1)) for a, v in got.items()}

    def _show(self, stream: str, rows: int, f: dict, x: torch.Tensor, q: torch.Tensor, bare: bool) -> dict:
        """The tensors that the graphs of a stream's readers for `rows` rows read, with this part in them. The rows that have candidates may leave "bare" out."""
        if (stream, rows) not in self.shown:
            new = {k: v.new_zeros(rows, *v.shape[1:]) for k, v in {**({"bare": x.new_zeros(1)} if bare else {}), **f, "_x": x}.items()}
            self.shown[stream, rows] = {**new, "_q": q.clone(), "_bits": x.new_zeros(rows, x.shape[1]), "_edges": x.new_zeros(2, rows, x.shape[1])}
        shown = self.shown[stream, rows]
        rest = {k for k in shown if k[0] != "_"} - set(f)
        assert not set(f) - set(shown) and rest <= {"bare"}, (stream, set(f) ^ {k for k in shown if k[0] != "_"})
        for k, v in {**f, "_x": x}.items():
            shown[k][: len(x)].copy_(v)
        for k in rest:
            shown[k].zero_()
        shown["_q"].copy_(q)
        return shown

    def _replay(self, reader, shown: dict) -> None:
        key = reader, id(shown)
        if key not in self.kept:
            self._work(reader, shown)           # once without: what CUDA's libraries set up at their first call cannot be captured
            self.kept[key] = captured(lambda: self._work(reader, shown), self.pool)
        self.kept[key].replay()

    def _work(self, reader, shown: dict) -> None:
        bits, edges = answer(reader, {k: v for k, v in shown.items() if k[0] != "_"}, shown["_x"], shown["_q"])
        shown["_bits"].copy_(bits)
        shown["_edges"].copy_(edges)
