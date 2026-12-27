"""A trained reader that goes on learning on a scene's rows while they are decoded (gsclab.fcgs_head_learning), more than one step on each row.

A scene's rows come in a random order (FCGS permutes them), so the rows decoded so far are a fair sample of the ones to come, and the two sides have the same. After the step on
1,024 new rows, `replay` more steps follow, each on 1,024 rows drawn at random from the last `kept` decoded ones (NNCP trains on its decoded text again in the same way; the draws come
from a generator with a fixed seed, so nothing is sent). The rows wait in main memory as the head was given them. What `learn` may hold beside fcgs_head_learning's rates:

    replay r    r more steps for each step on new rows;
    mean        the rows are coded with the running mean of the learning weights (the last hundred steps weigh most of it; the first steps leave the start behind quickly);
    fresh       the scene begins with a head as it was before any training (its first weights), not with the trained one: what the shared knowledge is worth;
    apart       the first stage of every part has a learner of its own (weights, Adam, decoded rows). FM predicts it without the context that the later stages have, and what was
                learnt there costs bits at the start of the second stage (2026-12-27, dev's first scene: the gain of 2 points fell to -0.5 there and came back within its first half).
"""
from __future__ import annotations

import copy

import torch

from . import fcgs_head_learning as HL
from .fcgs_error_train import KEEP

OWN = ("replay", "mean", "fresh", "apart")                    # what fcgs_head_learning does not know
KEPT = 131072


class Decoded:
    """The last `most` decoded rows of a stream in main memory, in half precision where the head's features are rounded to it already."""

    def __init__(self, most: int = KEPT, seed: int = 0):
        self.most, self.seed, self.rows = most, seed, None
        self.clear()

    def clear(self) -> None:
        self.at, self.n, self.gen = 0, 0, torch.Generator().manual_seed(self.seed)

    def add(self, f: dict, x: torch.Tensor) -> None:
        rows, n = {**f, "_x": x}, len(x)
        if self.rows is None:
            self.types = {k: v.dtype for k, v in rows.items()}
            self.rows = {k: torch.empty((self.most, *v.shape[1:]), dtype=KEEP.get(k, v.dtype)) for k, v in rows.items()}
        for i in range(0, n, self.most):                                 # (a file longer than the memory leaves its last rows)
            m = min(self.most, n - i)
            for k, t in self.rows.items():
                v, first = rows[k][i: i + m].to(t.dtype).cpu(), min(m, self.most - self.at)
                t[self.at: self.at + first] = v[:first]
                t[: m - first] = v[first:]
            self.at, self.n = (self.at + m) % self.most, min(self.n + m, self.most)

    def draw(self, n: int, device, gen: torch.Generator | None = None) -> tuple[dict, torch.Tensor]:
        i = torch.randint(self.n, (n,), generator=gen or self.gen)
        out = {k: t[i].to(device).to(self.types[k]) for k, t in self.rows.items()}
        return out, out.pop("_x")


class Shared:
    """One learner's way to a `Decoded` that several use (the arms of a measurement see the same files): whoever comes first puts a file in, each has draws of its own."""

    def __init__(self, of: Decoded):
        self.of, self.files = of, 0
        self.clear()

    def clear(self) -> None:
        if self.files:                                                  # (all begin a stream before any of them is shown its first file)
            self.of.clear()
            self.of.files = 0
        self.files, self.gen = 0, torch.Generator().manual_seed(self.of.seed)

    def add(self, f: dict, x: torch.Tensor) -> None:
        if self.files == getattr(self.of, "files", 0):
            self.of.add(f, x)
            self.of.files = self.files + 1
        self.files += 1

    def draw(self, n: int, device) -> tuple[dict, torch.Tensor]:
        return self.of.draw(n, device, self.gen)


def stores() -> list:
    """What the arms of a run may share of a stream's decoded rows: those of the first stages, of the later ones, of all (a store takes memory once rows come)."""
    return [Decoded() for _ in range(3)]


def learning(readers: dict, learn: dict, extras: dict, cfg: dict, file_rows: int, fresh=None, known: dict | None = None) -> dict:
    """fcgs_head_learning.learning for names that may hold the words above. `fresh` (stream -> an untrained reader of the arm): asked if `learn` says fresh. `known`: {stream: `stores`()}
    that the arms of a run share (some GB of main memory each)."""
    pool = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None
    if not learn.keys() & set(OWN):
        return HL.learning(readers, learn, extras, cfg, file_rows)
    return {s: ReplayingReader(fresh(s) if learn.get("fresh") else r, learn, file_rows, float(cfg["constants_lr"]), float(cfg["clip"]), pool=pool,
                               heads_out=extras[s].heads_out if learn.get("fm") else None,
                               known=[Shared(d) for d in (known[s][:2] if learn.get("apart") else known[s][2:])] if known else None) for s, r in readers.items()}


class ReplayingReader(HL.LearningReader):
    """`kept`: how many decoded rows wait for further steps (`known`: where, a store for each learner). With `mean` the reader that is asked (`reader`, `fm`) has the running mean of the
    weights and a copy of it learns (`fast`, `fast_fm`); without, they are one. With `apart` the learners of the first and of the later stages take turns in the same tensors, which the
    captured steps read (`_turn`)."""

    def __init__(self, reader, learn: dict, file_rows: int, *args, kept: int = KEPT, known: list | None = None, **kw):
        super().__init__(reader, {k: v for k, v in learn.items() if k not in OWN}, file_rows, *args, **kw)
        self.replay, self.apart, self.taken = int(learn.get("replay", 0)), bool(learn.get("apart")), 0
        self.stores = known or [Decoded(kept) for _ in range(1 + self.apart)]
        assert len(self.stores) == 1 + self.apart
        self.known, self.turned, self.waiting = self.stores[0], 0, {}     # the store in use, whose turn it is, what the other learner left
        most = self.known.of.most if known else kept
        self.way = f"replay {self.replay} of {most}, mean {bool(learn.get('mean'))}, fresh {bool(learn.get('fresh'))}, apart {self.apart}"                 # (for the codec's identity)
        self.share = torch.zeros((), device=self.device)                 # of the learning weights in the mean's next value
        if learn.get("mean"):
            self.fast, self.fast_fm = self.reader, self.fm
            self.reader = copy.deepcopy(self.fast).requires_grad_(False)
            if self.fm is not None:
                self.fm = copy.deepcopy(self.fast_fm).requires_grad_(False)
            pairs = [(self.reader, self.fast), *([(self.fm, self.fast_fm)] if self.fm is not None else [])]
            self.pairs = [list(ps) for ps in zip(*((a, b) for slow, fast in pairs for a, b in zip(slow.parameters(), fast.parameters())))]
        else:
            self.pairs = None
        self.start = {k: v.detach().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def begin_scene(self, q: torch.Tensor | None = None) -> None:
        super().begin_scene(q)
        for store in self.stores:
            store.clear()
        self.known, self.turned, self.waiting, self.taken = self.stores[0], 0, {}, 0

    # ------------------------------------------------------------ two learners in one

    def begin_stream(self, part: int, q: torch.Tensor | None = None) -> None:
        if part:
            self._turn(0)
        super().begin_stream(part, q)

    def follow(self, f: dict | None, x: torch.Tensor, at: int, stage_rows: int) -> None:
        super().follow(f, x, at, stage_rows)
        if at + len(x) == stage_rows:                                   # the next rows that are asked for are a later stage's
            self._turn(1)

    @torch.no_grad()
    def _turn(self, to: int) -> None:
        if not self.apart or to == self.turned:
            return
        assert not self.held, "a stage ended inside a file"
        moving = lambda: [*self.state_dict().values(), *(t for state in self.opt.state.values() for t in state.values())]  # noqa: E731
        self.waiting[self.turned] = [t.clone() for t in moving()], self.steps, self.taken
        if to in self.waiting:
            left, self.steps, self.taken = self.waiting.pop(to)
            for t, v in zip(moving(), left):
                t.copy_(v)
        else:                                                           # its first turn in the scene: the weights and the Adam the scene begins with
            super().begin_scene()
            self.taken = 0
        self.known, self.turned = self.stores[to], to

    # ------------------------------------------------------------ the steps

    def _steps(self, f: dict, x: torch.Tensor) -> None:
        """The steps on a file's rows, `replay` more after each on rows drawn from the decoded ones (this file's among them)."""
        many = self.replay if self.warmed else 0                          # (the first steps only wake CUDA's libraries)
        if many:
            self.known.add(f, x)
        for i in range(0, len(x), self.step):
            super()._steps({k: v[i: i + self.step] for k, v in f.items()}, x[i: i + self.step])
            for _ in range(many):
                super()._steps(*self.known.draw(self.step, self.device))

    def _do(self, key: str, work) -> None:
        if key == "step":                                               # (before the captured step: its number is the CPU's)
            self.taken += 1
            self.share.fill_(1 - min(0.99, (1 + self.taken) / (10 + self.taken)))
        super()._do(key, work)

    def _pass(self) -> None:
        if self.pairs is None:
            return super()._pass()
        asked = self.reader, self.fm
        self.reader, self.fm = self.fast, self.fast_fm
        try:
            super()._pass()
        finally:
            self.reader, self.fm = asked

    def _step(self) -> None:
        super()._step()
        if self.pairs is not None:
            with torch.no_grad():
                slow, fast = self.pairs
                far = torch._foreach_sub(fast, slow)
                torch._foreach_mul_(far, self.share)
                torch._foreach_add_(slow, far)
