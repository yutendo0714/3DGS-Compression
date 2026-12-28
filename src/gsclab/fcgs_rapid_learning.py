"""A head that goes on learning while a scene is decoded (gsclab.fcgs_replay), behind the kernels of the rapid codec (gsclab.fcgs_rapid).

The answers are the kernels'; the steps are the ones that a measurement takes with fused kernels (gsclab.fcgs_fused): one for every 1,024 decoded rows, fewer after `thin` rows. What a step needs of
its rows is what the kernels have in other shapes already (`Learner.shown`), and only the rows that a step is taken on are brought into the head's shapes. After a file's steps the head's running
mean, and that of FM's output networks if they learn, go back into the numbers that the kernels read, in place, so that the captured pass goes on reading them.

Learners that draw decoded rows again (`replay`, `apart`) or teach the last stage alone (`last`) are not known here."""
from __future__ import annotations

import torch

from . import fcgs_fused_kernels as K  # (first: it says where the fused kernels are kept)
from . import fcgs_replay
from .fcgs_combined_reader import HIDDEN
from .fcgs_error_memory import TOP, moments
from .fcgs_head_learning import LearningReader
from .fcgs_passes import captured


def fused() -> None:
    """The steps in their fused form, for the learners that are made after this (gsclab.fcgs_fused.fuse without the answers, which are the kernels')."""
    from . import fcgs_fused

    K.install()
    fcgs_replay.ReplayingReader._pass, fcgs_replay.words_of = fcgs_fused.learnt, fcgs_fused.words_of


class Rows:
    """A field of a file's `n` rows that is made when some of them are asked for (its numbers one after the other: the fused kernels are made for tensors laid out so, and a capture that met others
    would have to make them anew, which it cannot)."""

    def __init__(self, n: int, make):
        self.n, self.make = n, make

    def __getitem__(self, rows: slice) -> torch.Tensor:
        return self.make(slice(rows.start or 0, min(rows.stop, self.n))).contiguous()


class Learner:
    """`reader`: the stream's learning reader; `asked`, `prior`: the kernels' side of it; `q`: the steps of its live channels."""

    def __init__(self, reader, asked, prior, q: torch.Tensor, graphs: bool, pool):
        assert isinstance(reader, LearningReader) and not any(getattr(reader, k, 0) for k in ("replay", "apart", "lastly")), getattr(reader, "way", reader)
        self.reader, self.asked, self.prior, self.q, self.graphs, self.pool, self.graph, self.warm = reader, asked, prior, q, graphs, pool, None, False
        n, C, self.G = asked.rows, asked.p.C, len(asked.p.groups)
        zeros = lambda *shape: torch.zeros(shape, device=q.device)                                                             # noqa: E731
        self.y, self.fm = zeros(n, self.G, 512), zeros(n, C, 3 * asked.F)                                                      # FM's representation, and its components as they were trained

    def begin(self, part: int) -> None:
        """The stream of a part of the scene begins."""
        self.reader.begin_stream(part, self.q)
        if part == 0:
            self.refresh()

    def keep(self, j: int, y: torch.Tensor, frozen: tuple) -> None:
        """What the pass knows of its rows at group j, for the steps after it."""
        c0, dc, count, _, _ = self.asked.p.groups[j]
        self.y[:, j].copy_(y)
        self.fm[:, c0: c0 + dc * count: dc].copy_(torch.cat(frozen, -1))

    def shown(self, n: int, ids: torch.Tensor | None, symbols: torch.Tensor, lay: torch.Tensor, hue: torch.Tensor | None) -> dict:
        """The file's n rows as the head takes them. `ids` [n, 64]: their candidates in the table of `symbols` (None: they have none, and each of the 64 shows FM's mean for the row itself, as
        gsclab.fcgs_combined_reader.covered has it)."""
        a, C, F, G = self.asked, self.asked.p.C, self.asked.F, self.G
        rows = lambda make: Rows(n, make)                                                                                      # noqa: E731
        fixed = lambda v, *shape, dtype=torch.float32: rows(lambda s: torch.full((), v, dtype=dtype, device=lay.device).expand(s.stop - s.start, *shape))       # noqa: E731
        turned = lambda t: rows(lambda s: t[s].float().transpose(1, 2))                                                                # noqa: E731
        out = {k: rows(lambda s, i=i: self.fm[s].view(-1, C, 3, F)[:, :, i]) for i, k in enumerate(("m", "ls", "lw"))}
        out |= {"y": rows(lambda s: self.y[s]), "logd": rows(lambda s: a.logd[s]), "offsets": turned(a.off), "gap": rows(lambda s: a.gap[s].long()), "apart": turned(a.apart),
                "stats": rows(lambda s: a.stats[s][:, None].expand(-1, G, -1)), "lay": rows(lambda s: lay[s]), "bare": fixed(float(ids is None)),
                "v": rows(lambda s: symbols[ids[s].long()].float() if ids is not None else moments(*self.fm[s].view(-1, C, 3, F).unbind(2))[0][:, None].expand(-1, 64, -1)),
                # (what a head without the memory's own weights, which reads symbols only, asks for by name and does not use)
                "A": fixed(HIDDEN, C), "h": fixed(1.0, C), "e": fixed(0.0, 64, C), "lk": fixed(0.0, 64, C), "lw_all": fixed(0.0, G, 64), "logw": fixed(0.0, G, TOP),
                "top": fixed(0, G, TOP, dtype=torch.int64), "stage": fixed(0, dtype=torch.int64)}
        return {**out, **({"like": turned(a.like), "hue": rows(lambda s: hue[s])} if hue is not None else {})}

    def file(self, n: int, *known) -> None:
        """The file's n rows are decoded: the steps on them, then the kernels' numbers from the head as it is now."""
        before = self.reader.steps
        with torch.enable_grad():
            self.reader._file(self.shown(n, *known), self.asked.X[:n])
        if self.reader.steps != before:
            self.refresh()

    def refresh(self) -> None:
        if self.graphs and self.warm and self.graph is None:
            self.graph = captured(self._refresh, self.pool)
        if self.graph is not None:
            return self.graph.replay()
        self.warm = True
        self._refresh()

    @torch.no_grad()
    def _refresh(self) -> None:
        self.asked.p.refresh(self.reader)
        if self.reader.fm is not None:
            self.prior.refresh(self.reader.fm)
