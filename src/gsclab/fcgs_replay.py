"""A trained reader that goes on learning on a scene's rows while they are decoded (gsclab.fcgs_head_learning), more than one step on each row.

A scene's rows come in a random order (FCGS permutes them), so the rows decoded so far are a fair sample of the ones to come, and the two sides have the same. After the step on
1,024 new rows, `replay` more steps follow, each on 1,024 rows drawn at random from the last `kept` decoded ones (NNCP trains on its decoded text again in the same way; the draws come
from a generator with a fixed seed, so nothing is sent). The rows wait in main memory as the head was given them. What `learn` may hold beside fcgs_head_learning's rates:

    replay r    r more steps for each step on new rows;
    thin n      a step for every 1,024 new rows only up to a learner's first n rows; after them as many steps for every e-fold of its rows as those took, on the first rows of the files that
                are due: what the learning costs hardly grows with the scene;
    mean        the rows are coded with the running mean of the learning weights (the last hundred steps weigh most of it; the first steps leave the start behind quickly);
    fresh       the scene begins with a head as it was before any training (its first weights), not with the trained one: what the shared knowledge is worth;
    apart       the first stage of every part has a learner of its own (weights, Adam, decoded rows). FM predicts it without the context that the later stages have, and what was
                learnt there costs bits at the start of the second stage (2026-12-27, dev's first scene: the gain of 2 points fell to -0.5 there and came back within its first half);
    white       a linear layer's numbers move in coordinates in which the training scenes' inputs of the layer are white (`coordinates`; with the slopes at its outputs white too, if the
                file has them): Adam's step then is as long for the directions the inputs hardly use as for the others, and one step does what several do in the plain ones;
    const       how many times faster than the network the numbers per channel learn (else as in the head's training: they are in no white coordinates, so a higher rate of the head is not
                meant for them);
    last        only the head's last stage learns (gsclab.fcgs_late_head), and FM's output networks if they have a rate: what the head reads of the candidates stays as it was trained;
    fuse        the steps' passes run as torch.compile's fused kernels (nearly twice as fast; the gradients differ in their last bits, so it is a way of its own). The kernels' files are kept
                in TORCHINDUCTOR_CACHE_DIR and TRITON_CACHE_DIR: making them takes minutes.

A word with a stream before it is that stream's alone, in the place of the word for all (0: not at all): `...+white=1+geo:white=0+geo:head=1e-3`.
"""
from __future__ import annotations

import copy
import hashlib
import math

import torch
from torch import nn

from . import fcgs_head_learning as HL
from .fcgs_error_memory import STREAMS
from .fcgs_error_train import KEEP
from .fcgs_late_head import CORRECTED, LateHead

OWN = ("replay", "thin", "mean", "fresh", "apart", "white", "const", "last", "fuse")   # what fcgs_head_learning does not know
KEPT = 131072
# How many of a step's 1,024 rows go through the head at once. A pass is some 3,000 kernels however many rows it has, and with 256 rows of fea or geo most of them take the card 1 to 3 microseconds:
# more rows at once cost it little more. Milliseconds a step with 256, 512 and 1,024 rows at once, on the card that the other jobs share (2026-12-27): geo 160, 128, 91; fea 261, 198, 170, but 1,024
# rows of it need a GiB. feq's kernels are large enough with 256 (512 at once saved nothing). The gradients are the same sums in another order: both sides of a codec need the same numbers here.
ROWS = {"fea": 512, "feq": 256, "geo": 1024}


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


# ---------------------------------------------------------------- the coordinates the layers learn in

def linears(module) -> list:
    return [(n, m) for n, m in module.named_modules() if isinstance(m, nn.Linear)]


def roots(M: torch.Tensor, damping: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(T, its inverse), T the inverse root of a second moment M with `damping` of its mean eigenvalue added, of the size that keeps the energy of what M is the moment of."""
    mean = M.diagonal().mean()
    if not mean > 0:                                                    # (nothing comes through: as it is)
        return torch.eye(len(M), dtype=torch.double, device=M.device), torch.eye(len(M), dtype=torch.double, device=M.device)
    val, vec = torch.linalg.eigh(M.double() / mean)
    val = val.clamp_min(0) + damping
    T, back = (vec * val ** -0.5) @ vec.T, (vec * val ** 0.5) @ vec.T
    size = ((T @ (M.double() / mean) @ T).diagonal().sum() / len(M)) ** -0.5
    return T * size, back / size


def moments_of(learner, files, slopes: bool = True, rows: int = 256) -> dict:
    """{layer: (second moment of its inputs, with a constant 1 beside them if it has a bias; that of the loss's slopes at its outputs or None)} of the linear layers that `learner` (at the
    trained weights) teaches, over `files`, an iterator of (features, symbols) of training rows."""
    sums, seen, hooks = {}, [], []
    learner.begin_scene()
    head, fm = learner.taught()
    for prefix, module in (("reader.", head), ("fm.", fm)):
        for n, m in linears(module) if module is not None else ():
            hooks.append(m.register_forward_hook(lambda m, a, out, n=prefix + n: seen.append((n, m.bias is not None, a[0].detach(), out))))

    def add(key: tuple, v: torch.Tensor) -> None:
        v = v.reshape(-1, v.shape[-1]).double()
        old = sums.get(key, (0, 0))
        sums[key] = old[0] + v.T @ v, old[1] + len(v)

    for f, x in files:
        for k in range(0, len(x), rows):
            seen.clear()
            with torch.enable_grad():
                loss = learner.taught_bits({a: v[k: k + rows] for a, v in f.items()}, x[k: k + rows].float()).sum()
                grads = torch.autograd.grad(loss, [out for *_, out in seen], allow_unused=True) if slopes else [None] * len(seen)
            for (n, bias, a, _), g in zip(seen, grads):
                add((n, 0), torch.cat([a, torch.ones_like(a[..., :1])], -1) if bias else a)
                if g is not None:
                    add((n, 1), g)
    for h in hooks:
        h.remove()
    mean = {k: v / n for k, (v, n) in sums.items()}
    return {n: (mean[n, 0], mean.get((n, 1))) for n, i in mean if i == 0}


def coordinates(moments: dict, damping: float = 0.03) -> dict:
    """{layer: (T, its inverse, U or None, its inverse)} for weight = U W T of the layers' `moments` (single precision, on the CPU: to be kept beside the checkpoint, so that both sides have
    the same bits)."""
    return {n: tuple(None if v is None else v.float().cpu() for v in (*roots(a, damping), *(roots(g, damping) if g is not None else (None, None)))) for n, (a, g) in moments.items()}


def words_of(learn: dict, stream: str) -> dict:
    """What `learn` says for one stream."""
    words = {k: v for k, v in learn.items() if ":" not in k}
    for k, v in learn.items():
        of, _, word = k.partition(":")
        assert not word or of in STREAMS, k
        if word and of == stream:
            words[word] = v
    return {k: v for k, v in words.items() if v}


def in_white(learn: dict) -> bool:
    """Whether a stream learns in the coordinates that come from training rows."""
    return any(words_of(learn, s).get("white") for s in STREAMS)


def learning(readers: dict, learn: dict, extras: dict, cfg: dict, file_rows: int, fresh=None, known: dict | None = None, white: dict | None = None) -> dict:
    """fcgs_head_learning.learning for names that may hold the words above. `fresh` (stream -> an untrained reader of the arm): asked if `learn` says fresh. `known`: {stream: `stores`()}
    that the arms of a run share (some GB of main memory each). `white`: {stream: `coordinates`(...)}, asked if `learn` says white."""
    pool, out = torch.cuda.graph_pool_handle() if torch.cuda.is_available() else None, {}
    for s, r in readers.items():
        own = words_of(learn, s)
        rest = dict(pool=pool, heads_out=extras[s].heads_out if own.get("fm") else None)
        if not own.keys() & set(OWN):
            out[s] = HL.LearningReader(r, own, file_rows, float(cfg["constants_lr"]), float(cfg["clip"]), **rest)
            continue
        out[s] = ReplayingReader(fresh(s) if own.get("fresh") else r, own, file_rows, float(own.get("const") or cfg["constants_lr"]), float(cfg["clip"]), rows=ROWS[s],
                                 known=[Shared(d) for d in (known[s][:2] if own.get("apart") else known[s][2:])] if known else None, white=white[s] if own.get("white") else None, **rest)
    return out


class ReplayingReader(HL.LearningReader):
    """`kept`: how many decoded rows wait for further steps (`known`: where, a store for each learner). With `mean` the reader that is asked (`reader`, `fm`) has the running mean of the
    weights and a copy of it learns (`fast`, `fast_fm`); without, they are one. With `apart` the learners of the first and of the later stages take turns in the same tensors, which the
    captured steps read (`_turn`)."""

    def __init__(self, reader, learn: dict, file_rows: int, *args, kept: int = KEPT, known: list | None = None, white: dict | None = None, **kw):
        lastly = bool(learn.get("last"))
        assert not (lastly and learn.get("fresh")), "a head that no scene has taught has to learn to read the candidates"
        super().__init__(LateHead(reader) if lastly else reader, {k: v for k, v in learn.items() if k not in OWN}, file_rows, *args, **kw)
        self.lastly = lastly
        self.replay, self.apart, self.taken = int(learn.get("replay", 0)), bool(learn.get("apart")), 0
        self.thin, self.seen, self.due = float(learn.get("thin", 0)), 0, 0      # (the learner's rows so far and its steps on new ones)
        self.stores = known or [Decoded(kept) for _ in range(1 + self.apart)]
        assert len(self.stores) == 1 + self.apart
        self.known, self.turned, self.waiting = self.stores[0], 0, {}     # the store in use, whose turn it is, what the other learner left
        most = self.known.of.most if known else kept
        self.way = f"replay {self.replay} of {most}, mean {bool(learn.get('mean'))}, fresh {bool(learn.get('fresh'))}, apart {self.apart}"                 # (for the codec's identity)
        self.way += f", thin {self.thin:g}" if self.thin else ""
        self.way += ", last stage only" if self.lastly else ""
        self.way += ", fused" if learn.get("fuse") else ""
        self.fused = torch.compile(self._loss, fullgraph=True, dynamic=False) if learn.get("fuse") else None
        self.share = torch.zeros((), device=self.device)                 # of the learning weights in the mean's next value
        self.whole = {}                                                  # the rows of a step, where the captured steps read them
        if learn.get("mean"):
            self.fast, self.fast_fm = self.reader, self.fm
            self.reader = copy.deepcopy(self.fast).requires_grad_(False)
            if self.fm is not None:
                self.fm = copy.deepcopy(self.fast_fm).requires_grad_(False)
            pairs = [(self.reader, self.fast), *([(self.fm, self.fast_fm)] if self.fm is not None else [])]
            self.pairs = [list(ps) for ps in zip(*((a, b) for slow, fast in pairs for a, b in zip(slow.parameters(), fast.parameters()) if b.requires_grad))]
        else:
            self.pairs = None
        assert (white is not None) == bool(learn.get("white")), "`white` learns in coordinates that come from training rows"
        self.layers, self.inner = [], nn.ParameterList()
        if white is not None:
            self._whiten(white)
        self.start = {k: v.detach().clone() for k, v in self.state_dict().items()}

    def taught(self) -> tuple:
        """The head and FM's output networks that take the steps (with `mean` not the ones that are asked)."""
        return (self.fast, self.fast_fm) if self.pairs is not None else (self.reader, self.fm)

    def _whiten(self, white: dict) -> None:
        """Adam moves W of weight = U W T (a layer's bias is the weight's last column) in the place of the linear layers' own numbers."""
        instead, digest = {}, hashlib.sha256()
        for prefix, module in zip(("reader.", "fm."), self.taught()):
            for n, m in linears(module) if module is not None else ():
                if not m.weight.requires_grad:                          # (`last`: the parts that stay as they are)
                    continue
                of = white[prefix + n.removeprefix("late.")]
                for v in of:
                    digest.update(b"-" if v is None else v.numpy().tobytes())
                T, back, U, undo = (None if v is None else v.to(self.device) for v in of)
                W = (torch.cat([m.weight, m.bias[:, None]], 1) if m.bias is not None else m.weight).detach().double() @ back.double()
                self.inner.append(nn.Parameter((W if undo is None else undo.double() @ W).float()))
                self.inner[-1].grad = torch.zeros_like(self.inner[-1])
                self.layers.append((m.weight, m.bias, T, U, self.inner[-1]))
                instead.update({id(m.weight): [self.inner[-1]], id(m.bias): []})
        moved = lambda ps: [q for p in ps for q in instead.get(id(p), [p])]  # noqa: E731
        self.clipped = [moved(ps) for ps in self.clipped]
        self.opt = type(self.opt)([{"params": moved(g["params"]), "lr": g["lr"]} for g in self.opt.param_groups],
                                  **({"fused": True, "capturable": True} if self.device.type == "cuda" else {}))
        self.way += f", white {digest.hexdigest()[:16]}"

    def corrected(self, f: dict) -> dict:
        """With `last` FM's component as its networks correct it stands beside FM's own, for the last stage alone."""
        out = super().corrected(f)
        return {**f, "corrected": {k: out[k] for k in CORRECTED}} if self.lastly and self.fm is not None else out

    @torch.no_grad()
    def begin_scene(self, q: torch.Tensor | None = None) -> None:
        super().begin_scene(q)
        for store in self.stores:
            store.clear()
        self.known, self.turned, self.waiting, self.taken, self.seen, self.due = self.stores[0], 0, {}, 0, 0, 0

    # ------------------------------------------------------------ two learners in one

    def begin_stream(self, part: int, q: torch.Tensor | None = None) -> None:
        if part:
            self._turn(0)
        super().begin_stream(part, q)

    def follow(self, f: dict | None, x: torch.Tensor, at: int, stage_rows: int) -> None:
        """As the learner this one comes from, with a file's features in memory once: they are 0.4 GB for feq."""
        end = at + len(x)
        if f is None:
            super().follow(f, x, at, stage_rows)
        else:
            rows, last = {**f, "bare": f["bare"] if "bare" in f else x.new_zeros(len(x)), "_x": x.float()}, not end % self.file_rows or end == stage_rows
            if self.held or not last:                                   # a piece of a file: into tensors that have the file's rows
                if not self.held:
                    most = min(self.file_rows, stage_rows - at)
                    self.held = [{k: v.new_empty((most, *v.shape[1:])) for k, v in rows.items()}, 0]
                into, n = self.held
                for k, v in rows.items():
                    into[k][n: n + len(x)].copy_(v)
                self.held, rows = [into, n + len(x)], into
            if last:
                assert not self.held or self.held[1] == len(rows["_x"]), (self.held[1], len(rows["_x"]), "a file is not whole")
                self.held = []
                with torch.enable_grad():
                    self._file({k: v for k, v in rows.items() if k != "_x"}, rows["_x"])
        if end == stage_rows:                                           # the next rows that are asked for are a later stage's
            self._turn(1)

    @torch.no_grad()
    def _turn(self, to: int) -> None:
        if not self.apart or to == self.turned:
            return
        assert not self.held, "a stage ended inside a file"
        moving = lambda: [*self.state_dict().values(), *(t for state in self.opt.state.values() for t in state.values())]  # noqa: E731
        self.waiting[self.turned] = [t.clone() for t in moving()], self.steps, self.taken, self.seen, self.due
        if to in self.waiting:
            left, self.steps, self.taken, self.seen, self.due = self.waiting.pop(to)
            for t, v in zip(moving(), left):
                t.copy_(v)
        else:                                                           # its first turn in the scene: the weights and the Adam the scene begins with
            super().begin_scene()
            self.taken = self.seen = self.due = 0
        self.known, self.turned = self.stores[to], to

    # ------------------------------------------------------------ the steps

    def _steps(self, f: dict, x: torch.Tensor) -> None:
        """The steps on a file's rows, `replay` more after each on rows drawn from the decoded ones (this file's among them)."""
        many = self.replay if self.warmed else 0                          # (the first steps only wake CUDA's libraries)
        if many:
            self.known.add(f, x)
        for i in range(0, len(x), self.step)[: self._due(len(x))]:
            super()._steps({k: v[i: i + self.step] for k, v in f.items()}, x[i: i + self.step])
            for _ in range(many):
                super()._steps(*self.known.draw(self.step, self.device))

    def _due(self, n: int) -> int:
        """How many steps the next n rows are for (`thin`)."""
        whole = -(-n // self.step)
        if not (self.thin and self.warmed):
            return whole
        self.seen += n
        want = min(self.seen, self.thin) / self.step * (1 + math.log(max(1.0, self.seen / self.thin)))
        steps = min(whole, max(0, math.ceil(want - self.due - 1e-6)))
        self.due += steps
        return steps

    def _show(self, f: dict, x: torch.Tensor, at: slice) -> None:
        """Captured, a step reads all of its rows at once (`_do`): short of `step` the last one again, its bits not counted."""
        if not self.captured:
            return super()._show(f, x, at)
        if at.start:                                                    # (shown with the step's first pass)
            return
        n, rows = len(x), {**f, "_x": x, "_counted": x.new_ones(len(x), 1)}
        assert n <= self.step
        if not self.whole:
            self.whole = {k: v.new_empty((self.step, *v.shape[1:])) for k, v in rows.items()}
        for k, v in rows.items():
            self.whole[k][:n].copy_(v)
            if n < self.step:
                self.whole[k][n:].copy_(v[n - 1:] if k != "_counted" else 0 * v[n - 1:])

    def _do(self, key: str, work) -> None:
        """Captured, a step is one graph with its passes: the same kernels in the same order as a graph for a pass and one for the step, hence the same bits. A graph is launched again only
        when its last run is over, and on a card that other jobs use every such wait is a turn behind theirs; so two graphs of the same work take turns as well."""
        if key == "step":                                               # (before the captured step: its number is the CPU's)
            self.taken += 1
            self.share.fill_(1 - min(0.99, (1 + self.taken) / (10 + self.taken)))
        if not self.captured:
            work()
        elif key == "step":
            super()._do(f"whole {self.steps % 2}", self._whole)

    def _whole(self) -> None:
        for k in range(0, self.step, self.rows):
            self.given = {name: v[k: k + self.rows] for name, v in self.whole.items()}
            self._pass()
        self._step()

    def _loss(self, f: dict, x: torch.Tensor, counted: torch.Tensor, of_step: torch.Tensor) -> torch.Tensor:
        return (self.bits(f, x) * counted).sum() / of_step

    def _pass(self) -> None:
        f = {k: v for k, v in self.given.items() if not k.startswith("_")}
        asked = self.reader, self.fm
        self.reader, self.fm = self.taught()
        try:
            (self.fused or self._loss)(f, self.given["_x"], self.given["_counted"], self.of_step).backward()
        finally:
            self.reader, self.fm = asked

    def taught_bits(self, f: dict, x: torch.Tensor) -> torch.Tensor:
        """`bits` under the weights that take the steps."""
        asked = self.reader, self.fm
        self.reader, self.fm = self.taught()
        try:
            return self.bits(f, x)
        finally:
            self.reader, self.fm = asked

    def _step(self) -> None:
        with torch.no_grad():
            for weight, bias, T, U, inner in self.layers:               # (T and U are symmetric)
                g = (weight.grad if bias is None else torch.cat([weight.grad, bias.grad[:, None]], 1)) @ T
                inner.grad.copy_(g if U is None else U @ g)
        super()._step()
        with torch.no_grad():
            for weight, bias, T, U, inner in self.layers:
                w = inner @ T
                w = w if U is None else U @ w
                weight.copy_(w[:, : weight.shape[1]])
                weight.grad.zero_()
                if bias is not None:
                    bias.copy_(w[:, -1])
                    bias.grad.zero_()
        if self.pairs is not None:
            with torch.no_grad():
                slow, fast = self.pairs
                far = torch._foreach_sub(fast, slow)
                torch._foreach_mul_(far, self.share)
                torch._foreach_add_(slow, far)
