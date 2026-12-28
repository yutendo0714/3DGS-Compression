"""The combined readers' single-file codec, made for speed: gsclab.fcgs_combined_codec's networks and memory (CombinedArm), asked through
captured CUDA graphs, with an entropy coder that stands inside them (gsclab.fcgs_lanes).

The plain codec waits for the card three times a block (the range of the symbols, FCGS's coder, the lists of its runs) and hands it several hundred
small kernels one by one. A file of a stage (8,192 rows) has 8 to 48 blocks of one channel, so a scene of a million Gaussians is more than
five thousand such rounds. Here a file is

    once per channel group   FM's networks on the rows and what the memory's candidates show (`Steps.show`); the head's first pass (a graph);
    once per block           the head's mixture (a graph per block); the table of its cumulative probabilities and the lanes' rounds (a graph per
                             size of the table); the symbols join the evidence (a graph per block);

and the card is waited for once a file at most (the encoder, to take the symbols' probabilities away). The positions are decoded first, so the candidates do not
wait for a symbol: the card finds those of a sub-stage at once (gsclab.fcgs_near), or KD-trees on the CPU those of the next files beside the card's work
(`Ahead`). The two order equal distances differently, so a file says which it was written with.

A stream's first file is computed without graphs (what CUDA's libraries set up at their first call cannot be captured), as are the files without candidates (a
scene's first one); the next one is captured. The encoder and the decoder run the same pass (`QuickArm.stream`), the one with the true symbols (`Writing`), the other with those it reads (`Reading`).

The container: a header, then per part the positions, the mask and the hyperprior symbols as in gsclab.fcgs_codec, the channels of fea that never move (`still`, FCGS's
coder as there), and per stream the ranges of the symbols (varints: the smallest one of a block and the number of levels) and the lanes' bytes. A part's ledger adds up to the file.

Usage: python -m gsclab.fcgs_quick_codec encode scene.ply scene.bin --arm "E092:R.EPADKG.att" --checkpoint c.pt [--parts n] [--rows n] | decode scene.bin out.pt --checkpoint c.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

from . import fcgs_codec as C
from . import fcgs_scene_errors as SE
from .fcgs_block_reader import blockwise
from .fcgs_combined_codec import CombinedArm, reads_errors
from .fcgs_combined_codec import load as load_combined
from .fcgs_dict import channel_groups
from .fcgs_lean import LeanGrids
from .fcgs_error_memory import in_steps, moments
from .fcgs_error_train import PIECE, rounded
from .fcgs_lanes import Decoder, Encoder, table
from .fcgs_memory import NEAR, content_value
from .fcgs_memory_train import base_components, mixture_lists
from .fcgs_near import OnCard, surroundings
from .fcgs_passes import captured
from .fcgs_third_stage import edges_of, has_third, inner, middle, moved_one, warped
from .fcgs_sites import told

MAGIC, VERSION, LANES = b"GSQK", 4, 512                 # (4: 2026-12-28, a learning head is no longer shown the marks of an earlier file)
SEARCHES = ("trees", "card")                         # who finds the candidates
SIDE = ("xyz", "mask", "fea_hyp", "feq_hyp", "geo_hyp", "still")
MAIN = tuple(f"{s}{kind}" for s in C.STREAMS for kind in ("_ranges", ""))
AHEAD = 6                                            # files whose candidates may wait
BUILDERS = 6                                         # trees built at once, for the sub-stages to come
KIB = {True: 90, False: 52}                          # KiB a row of a file that feq's Steps hold with a local regression and without (the most of the three streams)
ERRORS = 12                                          # KiB a row of these: what FM predicted at the candidates, which a head that reads their symbols only does without
WORK = 166                                           # KiB a row that a piece of feq's work needs besides


class Room:
    """The memory in which the streams' Steps lie one over the other: only one stream is coded at a time, and nothing of its files is asked for after it. `turn` begins again at the
    first byte. Blocks of `first` bytes and, if a stream needs more, of what it asks for; they never move. `graphs`: whether one of the Steps has captured a graph into their pool."""

    def __init__(self, first: int, device):
        self.device, self.blocks, self.graphs = device, [torch.empty(first, dtype=torch.uint8, device=device)], False

    def turn(self):
        """A stream's way to tensors of this memory: a function (shape, type) -> zeros."""
        used = {}

        def zeros(shape, dtype=torch.float32) -> torch.Tensor:
            size = math.prod(shape) * dtype.itemsize
            i = next((i for i, b in enumerate(self.blocks) if used.get(i, 0) + size <= len(b)), len(self.blocks))
            if i == len(self.blocks):
                self.blocks.append(torch.empty(max(size, 1 << 24), dtype=torch.uint8, device=self.device))
            at = used.get(i, 0)
            used[i] = at + -(-size // 512) * 512
            return self.blocks[i][at: at + size].view(dtype).view(shape).zero_()

        return zeros


@contextmanager
def in_pool(pool):
    """New tensors of this thread come from the memory of the graphs captured into `pool` (there must be one), which nothing outlives there; as torch._inductor.cudagraph_trees does it.
    Freed memory serves the CUDA stream again that it was made on, so the work goes to the one captures use. The pool cannot grow into what the allocator keeps for others: that is given back
    first (a capture does the same)."""
    device, here, theirs = torch.cuda.current_device(), torch.cuda.current_stream(), torch.cuda.graph.default_capture_stream
    torch.cuda.empty_cache()
    theirs.wait_stream(here)
    with torch.cuda.stream(theirs):
        torch._C._cuda_beginAllocateCurrentThreadToPool(device, pool)
        try:
            yield
        finally:
            torch._C._cuda_endAllocateToPool(device, pool)
            torch._C._cuda_releasePool(device, pool)
    here.wait_stream(theirs)


class Steps:
    """A stream's head asked block by block about a file of at most `rows` rows. All that a piece of the work reads or writes lies in tensors that never move (the large ones in
    `room`, a Room), so that with `graphs` each piece is captured once and replayed from then on (gsclab.fcgs_passes: the same bits as without). The pieces of a file always
    come in the same order, which lets them share the memory of `pool`."""

    def __init__(self, reader, rows: int, graphs: bool, pool, room=None):
        assert reader.blocked and all(u.stop - u.start == 1 for u in reader.by_block.here) and rows % LANES == 0
        self.reader, self.rows, self.graphs, self.pool = blockwise(reader), rows, graphs, pool
        reader, device = self.reader, next(reader.parameters()).device
        self.room = room or Room(0, device)
        self.zeros = self.room.turn()
        self.regression = hasattr(reader, "gather")
        if self.regression:                                             # (the neighbourhoods' factors: once a file, or once a channel group)
            reader.hold(rows, device, self.zeros)
        self.shown, self.now, self.mix, self.kept, self.files, self.live = {}, None, None, {}, 0, False
        self.unread = () if reads_errors(reader) else ("e", "lk")       # (features that the head is given and does not look at: they take no memory here)
        self.ev = {k: self.zeros(v.shape, v.dtype) for k, v in reader.begin(rows, device).items()}        # (zeros before every file: `file`)
        self.symbols, self.value = self.zeros((rows, reader.C)), torch.zeros(rows, device=device)
        self.lo, self.levels = (torch.zeros((), dtype=torch.int64, device=device) for _ in range(2))
        self.counted, self.place = torch.zeros(rows, dtype=torch.bool, device=device), torch.arange(rows, device=device)
        self.blocks = [[b for b, k in enumerate(reader.by_block.group.tolist()) if k == j] for j in range(len(reader.col.here))]
        self.third = has_third(reader)                                  # (a last stage on the coded mixture: gsclab.fcgs_third_stage)
        if self.third:
            self.ev["r"] = self.zeros((rows, reader.C))

    def begin(self) -> None:
        """A part's stream begins: nothing is left of what other streams had in the same memory."""
        for v in (*(v for k, v in self.shown.items() if k not in self.unread), self.symbols):
            v.zero_()

    def do(self, key, work) -> None:
        """A piece of the work: as it is (in the graphs' memory if there are any: a stream's first file needs as much as its graphs do), or (`live`) captured the first time and replayed."""
        if not self.live:
            with in_pool(self.pool) if self.room.graphs else nullcontext():
                return work()
        if key not in self.kept:
            self.kept[key] = captured(work, self.pool)
            self.room.graphs = True
        self.kept[key].replay()

    def file(self, n: int, bare: bool) -> None:
        """A new file of n rows, of which nothing is decoded; `bare`: rows without candidates."""
        self.bare, self.files = bare, self.files + 1
        self.live = self.graphs and self.files > 1 and not bare
        self.now = None                                                 # (what was captured is captured: another stream may use the memory between two files)
        for v in self.ev.values():
            v.zero_()
        self.counted.copy_(self.place < n)

    def show(self, f: dict, at: int) -> None:
        """The features of rows from place `at` of the file on: all of them, or those that the last channel group has changed."""
        for k, v in f.items():
            if k in self.unread:
                self.shown.setdefault(k, v.new_zeros(()).expand(self.rows, *v.shape[1:]))
                continue
            if k not in self.shown:
                self.shown[k] = self.zeros((self.rows, *v.shape[1:]), v.dtype)
            self.shown[k][at: at + len(v)].copy_(v)

    def given(self) -> dict:
        """The features of the file at hand, for the head and for one that learns from them. A file without candidates marks its rows ("bare"), and the mark lies in the tensors from then on."""
        return {k: v for k, v in self.shown.items() if self.bare or k != "bare"}

    def group(self, j: int) -> None:
        def work():
            self.now = self.reader.group(self.given(), j)

        self.now = None                                                 # (the group before is done with: its memory may be used again)
        if self.regression and (j == 0 or not self.reader.own):         # (a head that reads the candidates' symbols only: with the predictions known by now)
            self.do(("gather", j), lambda: self.reader.gather(self.given(), self.ev, j))
        self.do(("group", j), work)

    def net(self, b: int) -> None:
        """Block b's mixture [rows, components] into `mix`."""
        def work():
            got = [t[:, 0] for t in self.reader.block(self.now, self.ev, b)]
            if self.third:
                got += moved_one(inner(self.reader), self.ev["r"], self.reader.by_block.here[b].start)
            if self.mix is None:
                self.mix = [self.zeros(t.shape, t.dtype) for t in got]
            for t, g in zip(self.mix, got):
                t.copy_(g)

        self.do(("net", b), work)

    def take(self, b: int) -> None:
        """Block b's symbols (`value`) join the evidence and the file's symbols."""
        def work():
            self.reader.decoded(self.now, self.ev, b, self.value[:, None])
            self.symbols[:, self.reader.by_block.here[b]] = self.value[:, None]
            if self.third:
                self.ev["r"][:, self.reader.by_block.here[b]] = middle(*edges_of(self.value[:, None], *(t[:, None] for t in self.mix[:3])))

        self.do(("take", b), work)

    def teach(self, learner, n: int, at: int, stage_rows: int) -> None:
        """The file's n rows (the first of them row `at` of its stage) are decoded: a head that goes on learning is shown what it was asked with, and their symbols."""
        self.now = None                                                 # (its memory is the learner's now)
        learner.follow({k: v[:n] for k, v in self.given().items()}, self.symbols[:n].clone(), at, stage_rows)

    def table(self, size: int) -> torch.Tensor:
        """The cumulative probabilities of the block's levels (fcgs_lanes.table)."""
        warp = (lambda total: warped(total, *(t[:, None] for t in self.mix[3:]))) if self.third else None
        return table(*self.mix[:3], self.lo, self.levels, size, warp)


class Reading:
    """The decoder's side: the ranges from the file, the symbols from the lanes."""

    def __init__(self, most: int, device, pool):
        self.most, self.lanes, self.pool, self.kept = most, Decoder(most, LANES, device), pool, {}

    def open(self, stream: str, streams: dict, files: list) -> None:
        self.data, self.pos = streams[f"{stream}_ranges"], 0
        self.lanes.load(streams[stream])

    def file(self, steps: Steps, rows: torch.Tensor, n: int) -> None:
        pass

    def block(self, stream: str, steps: Steps, b: int, n: int) -> None:
        lo, self.pos = C.get_varint(self.data, self.pos)
        levels, self.pos = C.get_varint(self.data, self.pos)
        lo = C.unzigzag(lo)
        if levels == 1:
            steps.value.fill_(float(lo))
            return
        steps.lo.fill_(lo)
        steps.levels.fill_(levels)
        size = 2 ** (levels - 1).bit_length()

        def work():
            t = steps.table(size)
            steps.value.copy_((self.lanes.block(t, steps.counted) + steps.lo).float())

        coded(self, steps, (stream, size), work)

    def close(self) -> None:
        assert self.pos == len(self.data), (self.pos, len(self.data))
        self.lanes.done()


class Writing:
    """The encoder's side: the true symbols, and what each one's probability is."""

    def __init__(self, truth: dict, q: dict, device, pool):
        self.truth, self.q, self.device, self.pool, self.kept, self.out, self.room = truth, q, device, pool, {}, {}, {}

    def open(self, stream: str, streams: dict, files: list) -> None:
        self.coder, self.ranges, self.streams, self.stream = Encoder(LANES), bytearray(), streams, stream
        x, self.at = self.steps_of(stream), -1
        self.bounds = torch.stack([torch.stack([x[a:b].amin(0), x[a:b].amax(0)]) for a, b in files]).long().tolist() if files else []        # [files, 2, channels]

    def steps_of(self, stream: str) -> torch.Tensor:
        x, (q, live) = self.truth[stream], self.q[stream]
        return torch.round(x[:, live] / q[live])

    def file(self, steps: Steps, rows: torch.Tensor, n: int) -> None:
        self.at += 1
        if self.stream not in self.out:
            self.out[self.stream] = (torch.zeros(steps.rows, steps.reader.C, device=self.device), torch.zeros(2, steps.rows, steps.reader.C, dtype=torch.int64, device=self.device))
        true, codes = self.out[self.stream]
        q, live = self.q[self.stream]
        true[:n].copy_(torch.round(self.truth[self.stream][rows][:, live] / q[live]))
        codes.zero_()
        self.coded = []

    def block(self, stream: str, steps: Steps, b: int, n: int) -> None:
        c = steps.reader.by_block.here[b].start
        lo, hi = self.bounds[self.at][0][c], self.bounds[self.at][1][c]
        levels, (true, codes) = hi - lo + 1, self.out[stream]
        C.put_varint(self.ranges, C.zigzag(lo))
        C.put_varint(self.ranges, levels)
        if levels == 1:
            steps.value.fill_(float(lo))
            return
        steps.value.copy_(torch.where(steps.counted, true[:, c], float(lo)))                       # (what the decoder has in the places without a row)
        steps.lo.fill_(lo)
        steps.levels.fill_(levels)
        size, room = 2 ** (levels - 1).bit_length(), self.room
        self.coded.append(c)
        if stream not in room:
            room[stream] = torch.zeros(2, steps.rows, dtype=torch.int64, device=self.device)

        def work():
            t = steps.table(size)
            level = (steps.value.long() - steps.lo)[:, None]
            start = torch.gather(t, 1, level)
            room[stream].copy_(torch.cat([start, torch.gather(t, 1, level + 1) - start], 1).T)

        coded(self, steps, (stream, size), work)
        codes[..., c] = room[stream]

    def end_file(self, n: int) -> None:
        if self.coded:
            codes = self.out[self.stream][1][:, :n].cpu().numpy()
            for c in self.coded:
                self.coder.block(codes[0, :, c], codes[1, :, c])

    def close(self) -> None:
        self.streams[f"{self.stream}_ranges"], self.streams[self.stream] = bytes(self.ranges), self.coder.bytes()


def coded(side, steps: Steps, key: tuple, work) -> None:
    """The coder's piece of a block: its graphs come in any order (a size of the table is captured when it is first met), so they have a pool of their own, in which
    nothing outlives a graph."""
    if not steps.live:
        return work()
    if key not in side.kept:
        side.kept[key] = captured(work, side.pool)
    side.kept[key].replay()


class Ahead:
    """The candidates of a stream's files (fcgs_memory.Positions.near and .offsets), found beside the card's work: a file after the other by one thread, its
    queries by `workers` (GSCLAB_SEARCH_WORKERS, by default 4), and before that the KD-trees of the sub-stages to come, a tree a thread (`BUILDERS`). What is
    found does not depend on their numbers. A part of 1,000,000 Gaussians takes 13 s of the CPU for a stream's trees and 54 us a row for the queries (geo, 2026-12-26)."""

    def __init__(self, pos, files: list):
        workers = int(os.environ.get("GSCLAB_SEARCH_WORKERS", 4))
        self.pos, self.files, self.inner = pos, files, getattr(pos, "pos", pos)
        for owner in (self.inner, getattr(pos, "view", None)):
            if owner is not None:
                owner.workers = workers
        self.finder, self.builder, self.trees = ThreadPoolExecutor(1), ThreadPoolExecutor(min(BUILDERS, workers)), {}
        self.starts, self.grown = getattr(self.inner, "starts", ()), 0                             # (without sub-stages the trees are the stages': built when asked for)
        self.waiting, self.next = [], 0
        self._more()

    def _stage(self, row: int) -> int:
        return int(self.inner.sub_stages(np.asarray([row]))[0])

    def _find(self, a: int, b: int) -> tuple:
        rows = np.arange(a, b, dtype=np.int64)
        if len(self.starts):
            u, tree = self._stage(a), None
            assert u == self._stage(b - 1), (a, b, "a file of two sub-stages")
            tree = self.trees.pop(u, None)
            if tree is not None:
                tree.result()
        found = self.pos.near(rows, NEAR)
        for v in [v for v in self.inner.subtrees if v < u] if len(self.starts) else ():            # (the files come in turn: these trees are not asked again)
            del self.inner.subtrees[v]
        return found, self.pos.offsets(rows, found)

    def _more(self) -> None:
        while self.next < len(self.files) and len(self.waiting) < AHEAD:
            file = self.files[self.next]
            while self.grown < len(self.starts) and self.grown <= self._stage(file[0]) + BUILDERS:
                if self.starts[self.grown] >= NEAR:
                    self.trees[self.grown] = self.builder.submit(self.inner.subtree, self.grown)
                self.grown += 1
            self.waiting.append(self.finder.submit(self._find, *file))
            self.next += 1

    def get(self) -> tuple:
        out = self.waiting.pop(0).result()
        self._more()
        return out

    def close(self) -> None:
        self.finder.shutdown()
        self.builder.shutdown()


class QuickArm(CombinedArm):
    """CombinedArm's networks and memory; a stream of a part in one go (`stream`)."""

    def __init__(self, arm: CombinedArm, graphs: bool = True, search: str = "card"):
        self.__dict__.update(arm.__dict__)
        assert search in SEARCHES, search
        self.search = search
        assert all(isinstance(h, SE.Reach) for h in self.heads.values()) and all(r.bare for r in self.readers.values())
        self.graphs = graphs and torch.cuda.is_available()
        learnt = [r.pool for r in self.readers.values() if getattr(r, "pool", None) is not None]          # (a learner's steps come between two files: they and the head's pieces never
        self.pool = (learnt[0] if learnt else torch.cuda.graph_pool_handle()) if self.graphs else None    #  need their memory at the same time)
        kib = KIB[any(getattr(r, "local", False) for r in self.readers.values())] - (0 if any(reads_errors(r) for r in self.readers.values()) else ERRORS)
        self.room = Room(self.piece * 1024 * kib, next(self.model.parameters()).device)
        if self.graphs:                                                 # (memory for graphs is taken piece by piece as it is asked for, and pieces of a size serve no larger one: so one
            self.first = captured(lambda: torch.empty(self.piece * 1024 * WORK, dtype=torch.uint8, device="cuda"), self.pool)              # large piece to begin with, which all share)
            self.room.graphs = True
        self.steps = {s: Steps(self.readers[s], self.piece, self.graphs, self.pool, self.room) for s in C.STREAMS}
        self.writing = self.reading = None                              # (made at the first part)

    def between(self):
        """For work on the card between two pieces of a file, of which only the CPU keeps something: it may use the graphs' memory."""
        return in_pool(self.pool) if self.room.graphs else nullcontext()

    def lie(self, world: np.ndarray) -> dict:
        return surroundings(world, next(self.model.parameters()).device) if self.search == "card" else super().lie(world)

    def features(self, state: dict, r: dict, j: int, found: dict, offsets, cues: dict | None) -> tuple:
        """What the head reads of the rows r (a piece of a file) when channel group j is coded (the first time all of it, then what the symbols of the group before
        have changed), FM's components and the head's features."""
        s, col, head = state["stream"], state["col"], self.heads[state["stream"]]
        q, comps_ys = r["q"][0], base_components(self.model, self.extras[s], s, r)
        comps, ys = comps_ys
        if j > 0:
            m, ls, lw = in_steps(comps, q, col.live)
            f = {"m": m, "ls": ls, "lw": lw, "y": torch.stack([content_value(y) for y in ys], 1)}
        elif bool(found["valid"].all()):
            f, _ = SE.features(s, col, head, comps, ys, state["x"], q, found, offsets, state["kept"], state["view"], state["earlier"])
            f = {**f, **cues}
        else:
            assert not found["valid"].any(), (s, "a file with and without candidates")
            f = {**SE.bare_features(col, head, comps, ys, q), **cues}
        return rounded(f), comps

    @torch.no_grad()
    def stream(self, dec: dict, stream: str, side, streams: dict, still) -> None:
        """The main symbols of a part's stream, in the decoder's order; `side`: Writing or Reading, `still`: C._Writer or C._Reader for the channels that never move."""
        hyper, x, q_all = C._symbols(dec, stream)
        grids = LeanGrids(self.model, dec, stream)
        device, feq_rows = x.device, dec["mask_feq"].nonzero()[:, 0]
        self.dec = dec
        state = CombinedArm.begin_stream(self, stream, grids, x, q_all, "", self.piece)
        cum, col, reader, steps, q = state["cum"], state["col"], self.readers[stream], self.steps[stream], q_all[0]
        files = [(a, min(a + self.piece, cum[g + 1]), g) for g in range(4) for a in range(cum[g], cum[g + 1], self.piece)]
        side.open(stream, streams, [f[:2] for f in files])
        steps.begin()
        finder = OnCard(state["pos"], [f[:2] for f in files], NEAR, device, self.between) if self.search == "card" else Ahead(state["pos"], [f[:2] for f in files])
        stage = built = None
        groups, keep = [torch.tensor(c, device=device) for c in channel_groups(stream)], SE.read_rows(self.heads[stream], cum, self.scene)
        unmoved = [torch.tensor([c for k, c in enumerate(cs) if k not in set(own.tolist())], dtype=torch.int64, device=device) for cs, own in zip(channel_groups(stream), col.own)]
        for a, b, g in files:
            if g != stage:
                built, stage = None, g                                  # (they go before the next ones are built)
                built = grids.build(g) if g > 0 else None
            n, rows = b - a, torch.arange(a, b, device=device)
            ctx = C._contexts(grids, built, rows)
            found, offsets = finder.get()
            pieces = [slice(k, min(k + PIECE, n)) for k in range(0, n, PIECE)]
            steps.file(n, not found["valid"].all())
            side.file(steps, rows, n)
            for j, cols in enumerate(groups):
                comps = []
                for p in pieces:
                    here = {k: v[p] for k, v in found.items()}
                    r = {"ctx": ctx[p], "hyper": hyper[rows[p]], "x": x[rows[p]], "q": q_all[rows[p]]}
                    cues = told(state["makers"], torch.arange(a + p.start, a + p.stop), here if here["valid"].all() else None) if j == 0 else None
                    f, c = self.features(state, r, j, here, offsets[p], cues)
                    steps.show(f, p.start)
                    comps.append(c)
                if len(unmoved[j]):                                      # (fea's)
                    self._still(stream, still, rows, unmoved[j], comps, q_all, x)
                steps.group(j)
                for k in steps.blocks[j]:
                    steps.net(k)
                    side.block(stream, steps, k, n)
                    steps.take(k)
                x[a:b, cols[col.own[j]]] = steps.symbols[:n, col.here[j]] * q[cols[col.own[j]]]
            if isinstance(side, Writing):
                side.end_file(n)
            for p, c in zip(pieces, comps) if b <= keep and reads_errors(reader) else ():              # later rows may read what FM predicted here
                state["kept"].write(rows[p], slice(None), steps.symbols[p], *moments(*in_steps(c, q, col.live)))
            if hasattr(reader, "follow"):
                steps.teach(reader, n, a - cum[g], cum[g + 1] - cum[g])
            if stream == "feq":                                         # later stages' grids read the decoded colours
                dec["fe_final"][feq_rows[a:b]] = x[a:b]
        finder.close()
        side.close()
        if stream == "fea":
            from .fcgs_dict import _decode_fea_colours

            dec["fe_final"][dec["mask_fea"]] = _decode_fea_colours(self.model, x)

    def _still(self, stream: str, still, rows, cols, comps: list, q_all, x) -> None:
        """The channels `cols` of a group that never move: FM's mixture, FCGS's coder."""
        lists = [mixture_lists([(m[:, cols], s[:, cols], lg[:, cols]) for m, s, lg in c], None) for c in comps]
        qb = q_all[rows][:, cols].contiguous().view(-1)
        values = still.block(stream, rows, cols, *([torch.cat(k) for k in zip(*(one[i] for one in lists))] for i in range(3)), qb)
        x[rows[:, None], cols[None, :]] = values.view(len(rows), len(cols))


# ---------------------------------------------------------------- parts and scenes

def load(arm: str, checkpoint: str, graphs: bool = True, search: str = "card") -> QuickArm:
    return QuickArm(load_combined(arm, checkpoint), graphs, search)


def _header(arm: str, model_id: bytes, lam: float, piece: int, parts: int, search: str) -> bytes:
    out = bytearray(MAGIC + bytes([VERSION, SEARCHES.index(search), len(arm.encode())]) + arm.encode() + model_id + struct.pack("<f", lam))
    for n in (C.CHUNK, piece, parts):
        C.put_varint(out, n)
    return bytes(out)


def pack(arm: str, model_id: bytes, lam: float, piece: int, parts: list[dict], search: str = "card") -> bytes:
    out = bytearray(_header(arm, model_id, lam, piece, len(parts), search))
    for part in parts:
        for name in SIDE + MAIN:
            C.put_varint(out, len(part[name]))
            out += part[name]
    return bytes(out)


def unpack(data: bytes) -> dict:
    """The header's fields, every part's streams, and the bytes of each (`ledger`: they add up to the file)."""
    assert data[:4] == MAGIC and data[4] == VERSION, data[:5]
    n = data[6]
    pos = 7 + n + 8 + 4
    out = {"search": SEARCHES[data[5]], "arm": data[7: 7 + n].decode(), "model_id": data[7 + n: 15 + n], "lam": float(str(np.float32(struct.unpack("<f", data[15 + n: pos])[0])))}
    chunk, pos = C.get_varint(data, pos)
    out["piece"], pos = C.get_varint(data, pos)
    count, pos = C.get_varint(data, pos)
    assert chunk == C.CHUNK, chunk
    out["parts"], ledger = [], {"header": pos, "lengths": 0}
    for _ in range(count):
        part = {}
        for name in SIDE + MAIN:
            start = pos
            size, pos = C.get_varint(data, pos)
            part[name] = data[pos: pos + size]
            ledger["lengths"] += pos - start
            ledger[name] = ledger.get(name, 0) + size
            pos += size
        out["parts"].append(part)
    assert pos == len(data) == sum(ledger.values()), (pos, len(data), ledger)
    return {**out, "ledger": {"total": len(data), **ledger}}


def _wait(times: dict, key: str) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times[key] = time.time()


@torch.no_grad()
def encode_part(arm: QuickArm, xyz: torch.Tensor, fea: torch.Tensor) -> tuple:
    """(streams, digests {"decoder", "fcgs"}, seconds) of a part (fcgs_codec.encode_part's steps)."""
    from .fcgs_entropy import prepare

    t = {"start": time.time()}
    p = prepare(arm.model, xyz, fea)
    streams = {"xyz": C.encode_positions(p["xyz_sorted"])}
    positions = C.decode_positions(streams["xyz"], device=p["xyz_sorted"].device)
    assert torch.equal(positions, p["xyz_sorted"]), "the decoder's positions differ from the encoder's"
    streams["mask"], hyper = C.encode_mask(p["mask_fea"], C.CHUNK), {}
    for s in C.STREAMS:
        key, _, prior = C.HYPER[s]
        streams[f"{s}_hyp"], hyper[key] = C.encode_factorized(p[key], getattr(arm.model, prior)._logits_cumulative, arm.model.Q, C.CHUNK)
    order = C._order(positions.shape[0])
    fcgs = C.part_digests(p["xyz_sorted"][order], p["mask_fea"], {k: p[k] for k in C.SYMBOLS}, p["fe_final"], p["geo_q"])
    truth, mask_fea = {s: C._symbols(p, s)[1] for s in C.STREAMS}, p["mask_fea"]
    q = {s: (C._symbols(p, s)[2][0].clone(), arm.steps[s].reader.col.live) for s in C.STREAMS}
    del p
    torch.cuda.empty_cache()
    dec = C.decoder_state(arm.model, positions[order], mask_fea, hyper)
    arm.begin_part(positions[order])
    _wait(t, "side")
    if arm.writing is None:
        arm.writing = Writing(truth, q, positions.device, torch.cuda.graph_pool_handle() if arm.graphs else None)
    side, still = arm.writing, C._Writer(truth, {s: C.CHUNK for s in C.STREAMS})
    side.truth, side.q = truth, q
    for s in C.STREAMS:
        arm.stream(dec, s, side, streams, still)
        if s == "feq":
            dec["fe_final"][dec["mask_feq"]] = dec["fe_q"]
        _wait(t, s)
    streams["still"] = still.take()
    arm.end_part(dec)
    mirror = C.part_digests(positions[order], dec["mask_fea"], {k: dec[k] for k in C.SYMBOLS}, dec["fe_final"], dec["geo_q"])
    return streams, {"decoder": mirror, "fcgs": fcgs}, C._seconds(t)


@torch.no_grad()
def decode_part(arm: QuickArm, streams: dict, most: int, device="cuda") -> tuple:
    """(xyz [N, 3], attributes [N, 56], digests, seconds) of a part; `most`: the bytes of the file's largest stream."""
    t = {"start": time.time()}
    positions = C.decode_positions(streams["xyz"], device=device)
    n = positions.shape[0]
    xyz = positions[C._order(n)]
    _wait(t, "xyz")
    mask_fea, hyper = C.decode_mask(streams["mask"], n, C.CHUNK, device), {}
    n_fea = int(mask_fea.sum())
    for s, rows in (("fea", n_fea), ("feq", n - n_fea), ("geo", n)):
        key, channels, prior = C.HYPER[s]
        hyper[key] = C.decode_factorized(streams[f"{s}_hyp"], getattr(arm.model, prior)._logits_cumulative, arm.model.Q, rows, channels, C.CHUNK, device)
    dec = C.decoder_state(arm.model, xyz, mask_fea, hyper)
    arm.begin_part(xyz)
    if arm.reading is None:
        arm.reading = Reading(most, device, torch.cuda.graph_pool_handle() if arm.graphs else None)
    side, still = arm.reading, C._Reader(streams["still"], C.CHUNK)
    _wait(t, "side")
    for s in C.STREAMS:
        arm.stream(dec, s, side, streams, still)
        if s == "feq":
            dec["fe_final"][dec["mask_feq"]] = dec["fe_q"]
        _wait(t, s)
    still.done()
    arm.end_part(dec)
    dig = C.part_digests(xyz, mask_fea, {k: dec[k] for k in C.SYMBOLS}, dec["fe_final"], dec["geo_q"])
    return xyz, torch.cat([dec["fe_final"], dec["geo_q"]], -1), dig, C._seconds(t)


def encode_scene(arm: QuickArm, ply: Path, out: Path, max_parts: int | None = None, rows: int | None = None) -> dict:
    """A scene's file, written by an arm that may have coded others before; returns the encoder's digests and times (not part of the rate)."""
    arm.begin_scene()
    parts, digests, seconds, gaussians = [], [], [], 0
    for xyz, fea in C.scene_parts(ply, rows)[:max_parts]:
        streams, dig, sec = encode_part(arm, xyz.cuda(), fea.cuda())
        parts.append(streams)
        digests.append(dig)
        seconds.append(sec)
        gaussians += len(xyz)
        torch.cuda.empty_cache()
    data = pack(arm.name, arm.identity(), arm.lam, arm.piece, parts, arm.search)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return {"ply": str(ply), "arm": arm.name, "gaussians": gaussians, "bytes": len(data), "ledger": unpack(data)["ledger"], "digests": digests, "seconds": seconds,
            "graphs": arm.graphs, "search": arm.search, "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}


def decode_scene(arm: QuickArm, data: bytes) -> tuple:
    """(positions, attributes of the whole scene, on the CPU, parts in order; the digests and times) of a file."""
    c = unpack(data)
    assert (arm.name, arm.identity(), arm.piece) == (c["arm"], c["model_id"], c["piece"]), "not the network this file was coded with"
    arm.search = c["search"]
    arm.begin_scene()
    xyzs, feas, digests, seconds, start = [], [], [], [], time.time()
    most = 1 << max(22, (max(len(p[s]) for p in c["parts"] for s in C.STREAMS) - 1).bit_length())      # (room for the longest stream, and for most scenes to come)
    if arm.reading is not None and arm.reading.most < most:
        arm.reading = None
    for streams in c["parts"]:
        xyz, fea, dig, sec = decode_part(arm, streams, most)
        xyzs.append(xyz.cpu())
        feas.append(fea.cpu())
        digests.append(dig)
        seconds.append(sec)
        torch.cuda.empty_cache()
    return torch.cat(xyzs), torch.cat(feas), {"bytes": len(data), "digests": digests, "seconds": seconds, "decode_seconds": round(time.time() - start, 3),
                                              "graphs": arm.graphs, "search": arm.search, "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}


def encode(ply: Path, out: Path, name: str, checkpoint: str, max_parts: int | None = None, rows: int | None = None, graphs: bool = True) -> dict:
    """scene.ply -> scene.bin; beside it scene.bin.json (the encoder's digests and times; not part of the rate)."""
    info = {**encode_scene(load(name, checkpoint, graphs), ply, out, max_parts, rows), "checkpoint": checkpoint, "rows": rows}
    Path(str(out) + ".json").write_text(json.dumps(info, indent=1))
    return info


def decode(path: Path, out: Path, checkpoint: str, graphs: bool = True) -> dict:
    """scene.bin -> decoded.pt ({"xyz", "fea"} of the whole scene, parts in order) and decoded.pt.json."""
    data, start = path.read_bytes(), time.time()
    arm = load(unpack(data)["arm"], checkpoint, graphs)
    loaded = time.time()
    xyz, fea, info = decode_scene(arm, data)
    info = {"bin": str(path), **info, "load_seconds": round(loaded - start, 3)}
    torch.save({"xyz": xyz, "fea": fea}, out)
    Path(str(out) + ".json").write_text(json.dumps(info, indent=1))
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gsclab.fcgs_quick_codec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("ply", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--arm", required=True)
    e.add_argument("--parts", type=int)
    e.add_argument("--rows", type=int)
    d = sub.add_parser("decode")
    d.add_argument("bin", type=Path)
    d.add_argument("out", type=Path)
    for p in (e, d):
        p.add_argument("--checkpoint", required=True)
        p.add_argument("--plain", action="store_true", help="without captured graphs (the file decodes only if it was written so)")
    a = ap.parse_args(argv)
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    info = encode(a.ply, a.out, a.arm, a.checkpoint, a.parts, a.rows, not a.plain) if a.cmd == "encode" else decode(a.bin, a.out, a.checkpoint, not a.plain)
    print(json.dumps({k: info[k] for k in ("bytes", "seconds", "peak_gib")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
