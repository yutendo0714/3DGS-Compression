"""A head that goes on learning while a scene is decoded (gsclab.fcgs_replay), behind the kernels of the rapid codec (gsclab.fcgs_rapid).

The answers are the kernels'; the steps are the ones that a measurement takes with fused kernels (gsclab.fcgs_fused): one for every 1,024 decoded rows, fewer after `thin` rows. What a step needs of
its rows is what the kernels have in other shapes already (`Learner.shown`), and only the rows that a step is taken on are brought into the head's shapes. After a file's steps the head's running
mean, and that of FM's output networks if they learn, go back into the numbers that the kernels read, in place, so that the captured pass goes on reading them.

A learner that draws decoded rows again (`replay`) finds them on the card (`Kept`). One with a learner of its own for the first stages (`apart`) or that teaches the last stage alone (`last`) is not
known here."""
from __future__ import annotations

import torch

from . import fcgs_fused_kernels as K  # (first: it says where the fused kernels are kept)
from . import fcgs_replay
from .fcgs_combined_reader import HIDDEN
from .fcgs_error_memory import TOP, moments
from .fcgs_error_train import KEEP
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


class Kept:
    """The last `most` decoded rows of a stream, as gsclab.fcgs_replay.Decoded keeps them for further steps, but on the card and as the kernels know them: a row's candidates are places in the stream's
    table, and the head's shapes are made of the rows that a step draws. The same draws by the same generator."""

    def __init__(self, learner, most: int, seed: int):
        self.learner, self.most, self.seed, self.rows = learner, most, seed, None
        self.clear()

    def clear(self) -> None:
        self.at, self.n, self.gen = 0, 0, torch.Generator().manual_seed(self.seed)

    def add(self, f: dict, x: torch.Tensor) -> None:
        """The file that the learner is at (`f`, its rows in the head's shapes, stays unmade)."""
        rows, n = {**self.learner.now, "x": x}, len(x)
        rows |= {"bare": x.new_full((n,), float(rows["ids"] is None)), "ids": torch.zeros(n, 64, dtype=torch.int32, device=x.device) if rows["ids"] is None else rows["ids"]}
        assert n <= self.most, (n, self.most)
        if self.rows is None:
            self.types = {k: v.dtype for k, v in rows.items()}
            self.rows = {k: torch.empty((self.most, *v.shape[1:]), dtype=KEEP.get(k, v.dtype), device=v.device) for k, v in rows.items()}
        first = min(n, self.most - self.at)
        for k, t in self.rows.items():
            t[self.at: self.at + first].copy_(rows[k][:first])
            t[: n - first].copy_(rows[k][first: n])
        self.at, self.n = (self.at + n) % self.most, min(self.n + n, self.most)

    def draw(self, n: int, device) -> tuple[dict, torch.Tensor]:
        i = torch.randint(self.n, (n,), generator=self.gen).to(device)
        of = {k: t[i].to(self.types[k]) for k, t in self.rows.items()}
        return {k: v[:n] for k, v in self.learner.shown(n, of).items()}, of["x"]


class Learner:
    """`reader`: the stream's learning reader; `asked`, `prior`: the kernels' side of it; `q`: the steps of its live channels."""

    def __init__(self, reader, asked, prior, q: torch.Tensor, graphs: bool, pool):
        assert isinstance(reader, LearningReader) and not any(getattr(reader, k, 0) for k in ("apart", "lastly")), getattr(reader, "way", reader)
        self.reader, self.asked, self.prior, self.q, self.graphs, self.pool, self.graph, self.warm = reader, asked, prior, q, graphs, pool, None, False
        n, C, self.G = asked.rows, asked.p.C, len(asked.p.groups)
        zeros = lambda *shape: torch.zeros(shape, device=q.device)                                                             # noqa: E731
        self.y, self.fm = zeros(n, self.G, 512), zeros(n, C, 3 * asked.F)                                                      # FM's representation, and its components as they were trained
        self.now = self.table = None                                    # what the pass knows of the file's rows, and the symbols of the stream's rows
        if getattr(reader, "replay", 0):
            reader.stores = [Kept(self, reader.known.most, reader.known.seed)]
            reader.known = reader.stores[0]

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

    def known(self, n: int, ids: torch.Tensor | None, lay: torch.Tensor, hue: torch.Tensor | None) -> dict:
        """What the pass knows of the file's n rows, in the kernels' shapes. `ids` [n, 64]: their candidates in the stream's table (None: they have none)."""
        a = self.asked
        out = {"fm": self.fm, "y": self.y, "logd": a.logd, "off": a.off, "gap": a.gap, "apart": a.apart, "stats": a.stats, "lay": lay, **({"like": a.like, "hue": hue} if hue is not None else {})}
        return {**{k: v[:n] for k, v in out.items()}, "ids": ids}

    def shown(self, n: int, of: dict) -> dict:
        """n rows as the head takes them, from what the pass knew of them (`known`). Without candidates each of the 64 shows FM's mean for the row itself, as gsclab.fcgs_combined_reader.covered has
        it; where rows of both kinds are drawn, "bare" (1: a row without) makes the head do that itself, whatever its candidates' places say."""
        C, F, G, ids, table, fm, like = self.asked.p.C, self.asked.F, self.G, of["ids"], self.table, of["fm"], "hue" in of
        rows = lambda make: Rows(n, make)                                                                                      # noqa: E731
        fixed = lambda v, *shape, dtype=torch.float32: rows(lambda s: torch.full((), v, dtype=dtype, device=fm.device).expand(s.stop - s.start, *shape))       # noqa: E731
        turned = lambda k: rows(lambda s: of[k][s].float().transpose(1, 2))                                                            # noqa: E731
        mean = lambda s: moments(*fm[s].view(-1, C, 3, F).unbind(2))[0][:, None].expand(-1, 64, -1)                                    # noqa: E731
        shown = lambda s: table[ids[s].long()].float()                                                                                 # noqa: E731
        out = {k: rows(lambda s, i=i: fm[s].view(-1, C, 3, F)[:, :, i]) for i, k in enumerate(("m", "ls", "lw"))}
        out |= {"y": rows(lambda s: of["y"][s]), "logd": rows(lambda s: of["logd"][s]), "offsets": turned("off"), "gap": rows(lambda s: of["gap"][s].long()), "apart": turned("apart"),
                "stats": rows(lambda s: of["stats"][s][:, None].expand(-1, G, -1)), "lay": rows(lambda s: of["lay"][s]),
                "bare": rows(lambda s: of["bare"][s]) if "bare" in of else fixed(float(ids is None)), "v": rows(mean if ids is None else shown),
                # (what a head without the memory's own weights, which reads symbols only, asks for by name and does not use)
                "A": fixed(HIDDEN, C), "h": fixed(1.0, C), "e": fixed(0.0, 64, C), "lk": fixed(0.0, 64, C), "lw_all": fixed(0.0, G, 64), "logw": fixed(0.0, G, TOP),
                "top": fixed(0, G, TOP, dtype=torch.int64), "stage": fixed(0, dtype=torch.int64)}
        return {**out, **({"like": turned("like"), "hue": rows(lambda s: of["hue"][s])} if like else {})}

    def file(self, n: int, ids: torch.Tensor | None, symbols: torch.Tensor, lay: torch.Tensor, hue: torch.Tensor | None) -> None:
        """The file's n rows are decoded: the steps on them, then the kernels' numbers from the head as it is now. `ids`, `lay`, `hue`: `known`; `symbols`: the stream's table."""
        before, self.table, self.now = self.reader.steps, symbols, self.known(n, ids, lay, hue)
        with torch.enable_grad():
            self.reader._file(self.shown(n, self.now), self.asked.X[:n])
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
