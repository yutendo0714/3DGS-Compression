"""A scene in one file, written and read fast: E093's head (or another that gsclab.fcgs_rapid_reader.Packed takes) on FM's networks, over the memory R, by kernels made for it. What
gsclab.fcgs_quick_codec does with several hundred of PyTorch's small kernels a channel and with candidates that travel through the main memory, here never leaves the card:

    the candidates and the lie of the positions     gsclab.fcgs_rapid_near, a sub-stage at a time;
    FM's mixture                                    gsclab.fcgs_rapid_prior, each network once;
    the head and the coder                          gsclab.fcgs_rapid_reader, about seven kernels a channel.

A file of a stage (FILE rows) runs from FM's inputs to its symbols without the processor: one captured CUDA graph a stream (`Pass`), the same for the writer and the reader but for the coder's kernel.
Of a part the processor makes the positions (G-PCC, as FCGS), the lists of the symbols' ranges and the order of the work.

Without a head the same file is written with FM's own mixture (`FM`) or with that of FCGS's released networks (`F0`): what a head saves is then the difference of two files of one kind.

The bits are this codec's own: it takes the same networks and the same rows as the quick codec, but rounds otherwise, so neither reads the other's files. The probabilities have 20 bits, not 16. All
of a part's symbols (the mask, the hyperpriors, fea, feq, geo) stand in one stream of 512 lanes (rANS), where the plain codecs and FCGS open a new code every 10,000 symbols; and the channels of
fea that hardly ever move are a list of what differs from zero, where FCGS codes 240 numbers a row. Both make a file smaller than FCGS's coder would with the same probabilities, which is the
container's merit and not the head's: the ledger names the parts.

    header      GSRP, version, the arm's name, 8 bytes that identify its weights, the rate, the number of parts; then per part, each with its length:
    xyz         the positions' box and G-PCC's bytes (gsclab.fcgs_codec);
    sides       the mask's probability; per channel of the hyperpriors the lowest symbol and the number of levels;
    apart       symbols given one by one: of fea's other 240 channels, and of the few that lie outside the CAP levels of a table;
    ranges      per file and channel the lowest symbol and the number of levels;
    main        the lanes' last states and their words.

    python -m gsclab.fcgs_rapid encode scene.ply scene.bin --arm "E092:R.VPADKGL.att+AT" --checkpoint c.pt [--parts n] [--rows n] | decode scene.bin out.pt --checkpoint c.pt
        (--arm FM --lam 0.0004 with FM's checkpoint; --arm F0 --lam 0.0004 without one)
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from . import fcgs_bridge as fb
from . import fcgs_codec as C
from . import fcgs_rapid_near as RN
from . import fcgs_rapid_reader as RR
from . import fcgs_scene_errors as SE
from .fcgs_colours import SCALE, in_steps
from .fcgs_dict import SIZES
from .fcgs_entropy import NET_CHUNK, _groups, _rows_apply
from .fcgs_error_memory import LIVE
from .fcgs_head_learning import LearningReader
from .fcgs_passes import captured
from .fcgs_rapid_near import Finder, around, program
from .fcgs_rapid_prior import LiveGrids, Prior
from .fcgs_rapid_reader import BITS, CAP, LANES, Alone, Asked, File, Packed

MAGIC, VERSION = b"GSRP", 1
FILE = 8192                                          # rows of a stage computed at once
SECTIONS = ("xyz", "sides", "apart", "ranges", "main")
STREAMS = C.STREAMS
SOURCES = (RR.HEAD, RR.SOURCE, RN.SOURCE)            # the kernels' texts: they decide the bits as the modules do
START = 1 << 31                                      # a lane's state before its first symbol


@contextmanager
def tensor_cores():
    """Products of 32-bit numbers on the card's tensor cores (their factors rounded to 10 bits of fraction), in the passes only: what decodes the colours stays FCGS's own arithmetic."""
    had, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = had


# ---------------------------------------------------------------- whole numbers

def whole(cdf: torch.Tensor) -> torch.Tensor:
    """The cumulative probabilities at the edges of a symbol's levels [levels + 1] as whole numbers of 2^-BITS: 0, ..., the whole, every level at least one (the outer two take what lies beyond)."""
    levels = len(cdf) - 1
    left = (1 << BITS) - levels
    t = torch.floor(cdf.clamp(0, 1) * left).int()
    t[0], t[-1] = 0, left
    return torch.cummax(t, 0).values.int() + torch.arange(levels + 1, dtype=torch.int32, device=cdf.device)


def side_tables(prior, q: float, lows: list, levels: list, device) -> list:
    """Per channel of a hyperprior the table of its levels, by FCGS's factorised model."""
    lo, hi = min(lows), max(a + n for a, n in zip(lows, levels))
    edge = ((torch.arange(lo, hi + 1, dtype=torch.float32, device=device) - 0.5) * q).expand(len(lows), 1, -1)
    cdf = torch.sigmoid(prior._logits_cumulative(edge, stop_gradient=False))[:, 0]
    return [whole(cdf[c, a - lo: a - lo + n + 1]) for c, (a, n) in enumerate(zip(lows, levels))]


def mask_table(p: int, device) -> torch.Tensor:
    """0: a Gaussian on FCGS's direct path (feq), 1: on its latents' (fea), of the probability p 2^-BITS."""
    return torch.tensor([0, (1 << BITS) - p, 1 << BITS], dtype=torch.int32, device=device)


def put_list(out: bytearray, rows, channels, values) -> None:
    """Symbols given one by one, in the order of their rows (and channels)."""
    C.put_varint(out, len(rows))
    last = 0
    for r, c, v in sorted(zip(map(int, rows), map(int, channels), map(int, values))):
        C.put_varint(out, r - last)
        C.put_varint(out, c)
        C.put_varint(out, C.zigzag(v))
        last = r


def get_list(data: bytes, pos: int) -> tuple:
    n, pos = C.get_varint(data, pos)
    out, row = np.zeros((n, 3), dtype=np.int64), 0
    for i in range(n):
        gap, pos = C.get_varint(data, pos)
        c, pos = C.get_varint(data, pos)
        v, pos = C.get_varint(data, pos)
        row += gap
        out[i] = row, c, C.unzigzag(v)
    return out, pos


# ---------------------------------------------------------------- the coder's two sides

class Reading:
    """The decoder's: the lanes' words of a part, read block after block."""
    kind = "read"

    def __init__(self, most: int, device):
        """`most`: bytes of the longest stream (the buffers never move: the graphs know their places)."""
        self.most, self.device = most // 4, device
        self.words = torch.zeros(self.most + 1, dtype=torch.int32, device=device)                 # (one more: read where nothing is needed)
        self.state, self.at = torch.zeros(LANES, dtype=torch.int64, device=device), torch.zeros(1, dtype=torch.int32, device=device)

    def load(self, data: bytes) -> None:
        words = np.frombuffer(data, "<i4", offset=8 * LANES)
        self.size = len(words)
        assert self.size <= self.most, (self.size, self.most)
        self.state.copy_(torch.from_numpy(np.frombuffer(data, "<i8", LANES).copy()))
        self.words[: self.size] = torch.from_numpy(words.copy()).to(self.device)
        self.at.zero_()

    def block(self, asked: File, table: torch.Tensor, rows: int, lo: int) -> torch.Tensor:
        """The symbols of `rows` rows that share a table (a side's)."""
        out = torch.zeros(rows, device=self.device)
        asked.run("lanes", 1, asked.one(rows, lo, len(table) - 1), asked.none, table, self.words, self.state, self.at, out, 0, 0, self.most)
        return out

    def channel(self, asked: File, t: int) -> None:
        asked.run("lanes", 1, asked.ctl, asked.fix, asked.table, self.words, self.state, self.at, asked.value, asked.p.order[t], CAP + 1, self.most)

    def open(self, name: str) -> None:
        pass

    def file(self, asked: File, a: int, b: int) -> None:
        pass

    def filed(self, asked: File, n: int, levels) -> None:
        pass

    def done(self) -> None:
        """The part is read to its end, and every lane is back where the writer began."""
        assert int(self.at) == self.size and bool((self.state == START).all()), ("the file does not end where it should", int(self.at), self.size)


class Writing:
    """The encoder's: each symbol's place in its table, kept until the part's last one (rANS codes backwards)."""
    kind = "write"

    def __init__(self, device):
        self.device, self.kept, self.blocks, self.bits, self.truth = device, {}, [], {}, {}

    def open(self, name: str) -> None:
        """What follows belongs to `name`: a stream, whose true symbols are truth[name] [rows, C], or one of the sides."""
        self.name = name

    def block(self, asked: File, table: torch.Tensor, x: torch.Tensor, lo: int) -> None:
        s = (x - lo).long()
        self._keep(table[s][None], (table[s + 1] - table[s])[None])

    def _keep(self, start: torch.Tensor, width: torch.Tensor) -> None:
        self.blocks.append((start.int().contiguous(), width.int().contiguous()))
        self.bits.setdefault(self.name, []).append((BITS - torch.log2(width.double())).sum())

    def _of(self, asked: File) -> tuple:
        if id(asked) not in self.kept:
            C_, i32 = asked.p.C, dict(dtype=torch.int32, device=self.device)
            self.kept[id(asked)] = torch.zeros(asked.rows, C_, **i32), torch.zeros(C_, asked.rows, **i32), torch.zeros(C_, asked.rows, **i32)
        return self.kept[id(asked)]

    def file(self, asked: File, a: int, b: int) -> None:
        self._of(asked)[0][: b - a].copy_(self.truth[self.name][a:b])

    def channel(self, asked: File, t: int) -> None:
        truth, start, width = self._of(asked)
        asked.run("codes", -(-asked.rows // 256), asked.ctl, asked.fix, truth, asked.table, asked.value, start, width, asked.p.order[t], asked.rows)

    def filed(self, asked: File, n: int, levels) -> None:
        """A file of n rows is through; `levels`: its channels' (those with one have no code)."""
        coded = [c for c in asked.p.order if levels[c] > 1]
        if coded:
            _, start, width = self._of(asked)
            at = torch.tensor(coded, device=self.device)
            self._keep(start[at, :n], width[at, :n])

    def bytes(self, asked: File) -> bytes:
        bits = {k: torch.stack(v).sum() for k, v in self.bits.items()}
        total = float(sum(bits.values())) if bits else 0.0
        room = int(total / 32 * 1.002) + 4 * LANES + 1024 + len(self.blocks)
        words, state = torch.zeros(room, dtype=torch.int32, device=self.device), torch.full((LANES,), START, dtype=torch.int64, device=self.device)
        at = torch.full((1,), room, dtype=torch.int64, device=self.device)
        for start, width in reversed(self.blocks):
            k, m = start.shape
            asked.run("pack", 1, start, width, torch.arange(k, device=self.device) * m, torch.full((k,), m, dtype=torch.int32, device=self.device), state, words, at, k)
        begin = int(at)
        assert begin >= 0, (begin, room)
        self.share = {k: float(v) / 8 for k, v in bits.items()}
        out = state.cpu().numpy().astype("<i8").tobytes() + words[begin:].cpu().numpy().astype("<i4").tobytes()
        self.blocks, self.bits, self.truth = [], {}, {}
        return out


# ---------------------------------------------------------------- a file of a stream

class Pass:
    """A stream's file from FM's inputs to its symbols, in tensors that never move; with `graphs` one captured graph for each side of the coder. (The first file a side sees runs without: what CUDA's
    libraries set up at their first call cannot be captured.) `reader`: the stream's head; None: the mixture of `model` and `extra` codes the symbols."""

    def __init__(self, model, extra, reader, stream: str, q: torch.Tensor, graphs: bool, pool):
        self.prior, self.graphs, self.pool, self.kept, self.warm = Prior(model, extra, stream, q), graphs, pool, {}, set()
        components = (2 if stream == "geo" else 3) + (extra is not None)
        self.asked = Alone(stream, FILE, components, q.device) if reader is None else Asked(Packed(reader), FILE, components)
        spatial, hyper, _ = SIZES[stream]
        zeros = lambda c: torch.zeros(FILE, c, device=q.device)                                                                # noqa: E731
        self.ctx, self.hyper, self.lay, self.hue = zeros(spatial), zeros(hyper), zeros(24), zeros(48)
        self.learner = None
        if isinstance(reader, LearningReader):
            from .fcgs_rapid_learning import Learner

            self.learner = Learner(reader, self.asked, self.prior, self.prior.q, graphs, pool)
            if reader.fm is not None:
                self.prior.learns()

    def work(self, side) -> None:
        a, p = self.asked, self.prior
        with tensor_cores():
            p.start(self.ctx, self.hyper)
            a.start(self.lay, self.hue)
            for j, (_, _, _, t0, t1) in enumerate(a.p.groups):
                *mixture, y = p.group(j, a.X)
                a.group(j, *mixture, y)
                if self.learner is not None:
                    self.learner.keep(j, y, p.frozen or mixture)
                for t in range(t0, t1):
                    a.channel(t)
                    side.channel(a, t)
                    a.take(t)

    def run(self, side) -> None:
        if not self.graphs or side.kind not in self.warm:
            self.warm.add(side.kind)
            return self.work(side)
        at, graph = self.kept.get(side.kind, (None, None))
        if at is not side:                                              # (another reader's words lie elsewhere)
            graph = captured(lambda: self.work(side), self.pool)
            self.kept[side.kind] = side, graph
        graph.replay()


# ---------------------------------------------------------------- scenes

class Rapid:
    """`arm`: gsclab.fcgs_combined_codec's of the head's checkpoint, or gsclab.fcgs_codec's FM or F0 (their networks; nothing of their own way of coding)."""

    def __init__(self, arm, lam: float, graphs: bool = True):
        self.arm, self.model, self.name, self.lam = arm, arm.model, arm.name, float(lam)
        self.device = next(self.model.parameters()).device
        self.reaches, readers = getattr(arm, "heads", None), getattr(arm, "readers", {})
        self.reads = bool(readers)                                      # (without a head no row's neighbours are looked for)
        assert self.reads == bool(self.reaches), arm.name
        assert not self.reads or all(isinstance(h, SE.Reach) and h.bank and h.grow and h.real and h.chunk == FILE for h in self.reaches.values()), "the memory R is meant"
        assert self.model.Q == 1, self.model.Q
        with torch.no_grad():
            q_fe, q_geo = C._steps(self.model, 1, 1)
        self.q = {"fea": torch.ones(256, device=self.device), "feq": q_fe[0].detach(), "geo": q_geo[0].detach()}
        self.graphs = graphs and self.device.type == "cuda"
        pool = torch.cuda.graph_pool_handle() if self.graphs else None
        self.passes = {s: Pass(self.model, arm.extras.get(s), readers.get(s), s, self.q[s], self.graphs, pool) for s in STREAMS}
        self.near, self.live = program(self.device), torch.tensor(LIVE["fea"], device=self.device)
        self.dead = torch.tensor([c for c in range(256) if c not in set(LIVE["fea"])], device=self.device)
        self.hues = torch.tensor(SCALE, device=self.device)
        self.writing, self.reading, self._id = Writing(self.device), None, None

    def identity(self) -> bytes:
        self._id = self._id or self.arm.identity()                      # (a hash over all weights)
        return self._id

    def begin_scene(self) -> None:
        none = lambda *shape, dtype=torch.float32: torch.zeros(0, *shape, dtype=dtype, device=self.device)                      # noqa: E731
        self.count = self.index = 0                                     # Gaussians of the parts before, and how many parts these are
        self.places = {"pos": none(3), "size": none(6), "normal": none(3), "along": none(3)}                                    # per Gaussian: where it lies and how its neighbours lie
        self.who, self.symbols = {s: none(dtype=torch.int32) for s in STREAMS}, {s: none(len(LIVE[s]), dtype=torch.int16) for s in STREAMS}                    # per row of a stream
        self.tint = none(48, dtype=torch.float16)                       # per Gaussian: its decoded colour

    @torch.no_grad()
    def part(self, xyz: torch.Tensor, mask_fea: torch.Tensor, hyper: dict, side, lists: dict, ranges: dict) -> tuple:
        """The main symbols of a part, on either side. `xyz` [n, 3]: the decoded positions in prepare's order; `hyper`: the streams' hyperprior symbols; `lists`: the symbols given one by one;
        `ranges`: {stream: (lowest symbols, numbers of levels) [files, C]}. Returns (colours [n, 48], geometry [n, 8])."""
        model, n, d = self.model, len(xyz), self.device
        _, norm, _ = fb.fcgs().normalize_xyz(xyz, K=model.norm_radius)
        mean, std = torch.mean(xyz, dim=0), torch.std(xyz, dim=0)
        lower, upper = (mean - model.norm_radius * std).double(), (mean + model.norm_radius * std).double()
        scale = torch.exp(-torch.log((upper - lower).clamp_min(1e-12)).mean()).view(1)                                          # (fcgs_scene_errors.real_frame's)
        sn, sofar = _groups(n), torch.cat([torch.zeros(1, dtype=torch.int64, device=d), mask_fea.long().cumsum(0)])
        kn = sofar[torch.tensor(sn, device=d)].tolist()
        p = {"n": n, "norm_xyz": norm, "freq": _rows_apply(model.freq_enc, norm), "mask_fea": mask_fea, "mask_feq": ~mask_fea, "sn": sn, "kn": kn, "tn": [a - b for a, b in zip(sn, kn)],
             "determ": True, "fe_final": torch.zeros(n, 48, device=d), "geo_q": torch.zeros(n, 8, device=d)}
        lie = around(self.near, xyz) if self.reads else {"own": None}
        for key, v in (("pos", xyz), ("size", lie["size"]), ("normal", lie["normal"]), ("along", lie["main"])) if self.reads else ():
            self.places[key] = torch.cat([self.places[key], v]).contiguous()
        for s in STREAMS:
            rows = {"fea": mask_fea, "feq": ~mask_fea}[s].nonzero()[:, 0] if s != "geo" else torch.arange(n, device=d)
            if s == "geo" and self.reads:                               # (all of the part's colours are known)
                self.tint = torch.cat([self.tint, in_steps(p["fe_final"], d)]).contiguous()
            self.stream(p, s, rows, hyper[s], lie["own"], scale, side, lists[s], *ranges[s])
            if s == "fea" and len(rows):
                p["fe_final"][rows] = self.colours(self.symbols["fea"][-len(rows):], lists["dead"])
        self.count, self.index = self.count + n, self.index + 1
        return p["fe_final"], p["geo_q"]

    def colours(self, symbols: torch.Tensor, dead: np.ndarray) -> torch.Tensor:
        """What FCGS decodes from its latents, in the pieces of rows that `prepare` takes."""
        model, out = self.model, []
        others, at = torch.from_numpy(dead).to(self.device), 0
        for i in range(0, len(symbols), NET_CHUNK):
            z = torch.zeros(len(symbols[i: i + NET_CHUNK]), 256, device=self.device)
            z[:, self.live] = symbols[i: i + NET_CHUNK].float()
            to = int(np.searchsorted(dead[:, 0], i + NET_CHUNK))
            z[others[at: to, 0] - i, self.dead[others[at: to, 1]]] = others[at: to, 2].float()
            at, h = to, model.Decoder_fea(z)
            out.append(torch.cat([model.head_f_dc(h), model.head_f_rst(h)], -1))
        return torch.cat(out)

    def stream(self, p: dict, s: str, rows: torch.Tensor, hyper: torch.Tensor, own: torch.Tensor | None, scale: torch.Tensor, side, fixes: np.ndarray, lows: np.ndarray, levels: np.ndarray) -> None:
        run, d, C_, reads = self.passes[s], self.device, len(LIVE[s]), self.reads
        asked, n, first = run.asked, len(rows), len(self.who[s])
        earlier = self.places["pos"][self.who[s].long()] if first and reads else None
        self.who[s] = torch.cat([self.who[s], (self.count + rows).int()])
        self.symbols[s] = torch.cat([self.symbols[s], torch.zeros(n, C_, dtype=torch.int16, device=d)])
        if run.learner is not None:
            run.learner.begin(self.index)
        if not n:
            return
        table, q = self.symbols[s][first:], self.q[s]
        grids, target = LiveGrids(self.model, p, s, table), {"feq": p["fe_final"], "geo": p["geo_q"]}.get(s)
        cum = [int(c) for c in grids.cum]
        files = [(a, min(a + FILE, cum[g + 1]), g) for g in range(4) for a in range(cum[g], cum[g + 1], FILE)]
        starts = [int(a) for a in self.reaches[s].starts(cum)] if reads else []
        finder = Finder(self.near, self.places["pos"][self.count:][rows], starts, earlier) if reads else None
        ctl = np.zeros((len(files), 8 + 2 * C_), dtype=np.int32)
        for i, (a, b, g) in enumerate(files):
            ctl[i, :7] = b - a, not (reads and finder.some(a)), first, *cum[1:4], g
        ctl[:, 8: 8 + C_], ctl[:, 8 + C_:] = lows, levels
        ctl, fixed = torch.from_numpy(ctl).to(d), torch.from_numpy(fixes).to(d)
        lay, hue = own[rows].float() if reads else None, (self.tint[self.count:].float() / self.hues).clamp(-3, 3).half().float() if s == "geo" and reads else None
        at, stage, u, built, filled = torch.arange(first, first + n, dtype=torch.int32, device=d), None, -1, None, 0
        side.open(s)

        def fill(to: int) -> None:                                      # the values that the later stages' grids read
            nonlocal filled
            if target is not None and to > filled:
                target[rows[filled:to]] = table[filled:to].float() * q
            filled = to

        for i, (a, b, g) in enumerate(files):
            k = b - a
            if g != stage:
                built, stage = None, g                                  # (they go before the next ones are built)
                fill(a)
                built = grids.build(g) if g > 0 else None
            if u + 1 < len(starts) and a >= starts[u + 1]:
                u = finder.sub_stage(a)
                ids = finder.ids(u)
            asked.ctl.copy_(ctl[i])
            run.ctx[:k].copy_(C._contexts(grids, built, torch.arange(a, b, device=d)))
            run.hyper[:k].copy_(hyper[a:b])
            from_, to = (int(v) for v in np.searchsorted(fixes[:, 0], (a, b)))
            if to > from_:
                asked.fix[fixed[from_:to, 0] - a, fixed[from_:to, 1]] = fixed[from_:to, 2].int()
            if reads:
                run.lay[:k].copy_(lay[a:b])
                if hue is not None:
                    run.hue[:k].copy_(hue[a:b])
                here = asked.none if ids is None else ids[a - starts[u]: b - starts[u]].contiguous()
                asked.show(scale, here, at[a:b].contiguous(), self.who[s], self.places["pos"], self.places["size"], self.places["normal"], self.places["along"], self.symbols[s],
                           self.tint if s == "geo" else asked.none)
            side.file(asked, a, b)
            run.run(side)
            table[a:b] = asked.X[:k].short()
            side.filed(asked, k, levels[i])
            if run.learner is not None:
                run.learner.file(k, None if ids is None else here, self.symbols[s], run.lay, None if hue is None else run.hue)
            if to > from_:
                asked.fix.zero_()
        fill(n)

    # ------------------------------------------------------------ a part, written and read

    @torch.no_grad()
    def encode_part(self, xyz: torch.Tensor, fea: torch.Tensor) -> tuple:
        """(sections, digests {"decoder", "fcgs"}, seconds, the shares of `main` in bytes)."""
        from .fcgs_entropy import prepare

        t = {"start": time.time()}
        p, d, side, asked = prepare(self.model, xyz, fea), self.device, self.writing, self.passes["geo"].asked
        n = p["n"]
        out = {"xyz": C.encode_positions(p["xyz_sorted"])}
        _wait(t, "prepare")
        # the sides
        sides, mask = bytearray(), p["mask_fea"]
        n_fea = int(mask.sum())
        of = min(max(round(n_fea / n * (1 << BITS)), 1), (1 << BITS) - 1)
        C.put_varint(sides, of)
        side.open("mask")
        side.block(asked, mask_table(of, d), mask.int(), 0)
        for s in STREAMS:
            key, _, prior = C.HYPER[s]
            x = torch.round(p[key]).int()
            if not len(x):
                continue
            lows, highs = torch.stack([x.amin(0), x.amax(0)]).tolist()
            levels = [b - a + 1 for a, b in zip(lows, highs)]
            for a, k in zip(lows, levels):
                C.put_varint(sides, C.zigzag(a))
                C.put_varint(sides, k)
            side.open(f"{s}_hyp")
            for c, table in enumerate(side_tables(getattr(self.model, prior), 1.0, lows, levels, d)):
                if levels[c] > 1:
                    side.block(asked, table, x[:, c], lows[c])
        # the true symbols: those of the channels that move in tables, the others one by one
        truth = {"fea": torch.round(p["lat_q"][:, self.live]).int(), "feq": torch.round(p["fe_q"] / self.q["feq"]).int(), "geo": torch.round(p["geo_q"] / self.q["geo"]).int()}
        found = [torch.zeros(0, 3, dtype=torch.int64, device=d)]
        for i in range(0, n_fea, NET_CHUNK):                            # (the dead channels of a whole part are a table of up to a gigabyte)
            rest = torch.round(p["lat_q"][i: i + NET_CHUNK][:, self.dead]).int()
            where = rest.nonzero()
            found.append(torch.cat([where[:, :1] + i, where[:, 1:], rest[where[:, 0], where[:, 1]][:, None]], 1))
            del rest, where
        lists = {"dead": torch.cat(found).cpu().numpy()}
        ranges, tables = bytearray(), {}
        for s in STREAMS:
            files = self.files_of(s, n, mask)
            tables[s] = lows, levels = self.windows(truth[s], files)
            lists[s] = self.outside(truth[s], files, lows, levels)
            for low, many in zip(lows.reshape(-1).tolist(), levels.reshape(-1).tolist()):
                C.put_varint(ranges, C.zigzag(low))
                C.put_varint(ranges, many)
        side.truth = truth
        xyz_, hyper = p["xyz_sorted"][C._order(n).to(d)], {s: p[C.HYPER[s][0]] for s in STREAMS}
        fcgs = C.part_digests(xyz_, mask, {}, p["fe_final"], p["geo_q"])
        del p, found
        _wait(t, "sides")
        fe_final, geo_q = self.part(xyz_, mask, hyper, side, lists, tables)
        _wait(t, "main")
        apart = bytearray()
        for key in ("dead", *STREAMS):
            put_list(apart, *lists[key].T)
        out.update(sides=bytes(sides), apart=bytes(apart), ranges=bytes(ranges), main=side.bytes(asked))
        _wait(t, "pack")
        return out, {"decoder": C.part_digests(xyz_, mask, {}, fe_final, geo_q), "fcgs": fcgs}, C._seconds(t), side.share

    def files_of(self, s: str, n: int, mask: torch.Tensor) -> list:
        """The first and the last row + 1 of a stream's files, stage by stage."""
        cum = _groups(n)
        if s != "geo":
            sofar = torch.cat([torch.zeros(1, dtype=torch.int64, device=mask.device), (mask if s == "fea" else ~mask).long().cumsum(0)])
            cum = sofar[torch.tensor(cum, device=mask.device)].tolist()
        return [(a, min(a + FILE, cum[g + 1])) for g in range(4) for a in range(cum[g], cum[g + 1], FILE)]

    @staticmethod
    def windows(x: torch.Tensor, files: list) -> tuple:
        """(lowest symbols, numbers of levels) [files, C] of the files' tables: the symbols' ranges or, where they are wider than CAP, the CAP levels that hold the most of them."""
        both = torch.stack([torch.stack([x[a:b].amin(0), x[a:b].amax(0)]) for a, b in files] or [x.new_zeros(2, x.shape[1])]).cpu().numpy()[: len(files)]          # [files, 2, C]
        lows, levels = both[:, 0].copy(), both[:, 1] - both[:, 0] + 1
        for i, c in zip(*np.nonzero(levels > CAP)):
            v = np.sort(x[slice(*files[i]), c].cpu().numpy())
            most = np.searchsorted(v, v + CAP - 1, side="right") - np.arange(len(v))
            lows[i, c], levels[i, c] = v[int(most.argmax())], CAP
        return lows, levels

    @staticmethod
    def outside(x: torch.Tensor, files: list, lows: np.ndarray, levels: np.ndarray) -> np.ndarray:
        """[m, 3] (row, channel, what the symbol lies beyond its table's levels) of the few that do."""
        out = []
        for (a, b), low, many in zip(files, lows, levels):
            if many.max() == CAP:
                lo = torch.from_numpy(low).to(x.device)
                v = x[a:b]
                far = v - torch.minimum(torch.maximum(v, lo), lo + CAP - 1)
                at = far.nonzero()
                out.append(torch.cat([at[:, :1] + a, at[:, 1:], far[at[:, 0], at[:, 1]][:, None]], 1).cpu().numpy())
        return np.concatenate(out).astype(np.int64) if out else np.zeros((0, 3), dtype=np.int64)

    @torch.no_grad()
    def decode_part(self, part: dict, positions: torch.Tensor) -> tuple:
        """(xyz [n, 3], attributes [n, 56], digests, seconds); `positions`: gsclab.fcgs_codec.decode_positions of the part's `xyz`."""
        t = {"start": time.time()}
        d, side, asked, n = self.device, self.reading, self.passes["geo"].asked, len(positions)
        xyz = positions.to(d)[C._order(n).to(d)]
        side.load(part["main"])
        data = part["sides"]
        of, pos = C.get_varint(data, 0)
        mask, hyper = side.block(asked, mask_table(of, d), n, 0) > 0.5, {}
        n_fea = int(mask.sum())
        for s, rows in (("fea", n_fea), ("feq", n - n_fea), ("geo", n)):
            _, channels, prior = C.HYPER[s]
            hyper[s] = torch.zeros(rows, channels, device=d)
            if not rows:
                continue
            lows, levels = [], []
            for _ in range(channels):
                a, pos = C.get_varint(data, pos)
                k, pos = C.get_varint(data, pos)
                lows.append(C.unzigzag(a))
                levels.append(k)
            for c, table in enumerate(side_tables(getattr(self.model, prior), 1.0, lows, levels, d)):
                hyper[s][:, c] = side.block(asked, table, rows, lows[c]) if levels[c] > 1 else float(lows[c])
        assert pos == len(data), (pos, len(data))
        lists, pos = {}, 0
        for key in ("dead", *STREAMS):
            lists[key], pos = get_list(part["apart"], pos)
        assert pos == len(part["apart"]), pos
        ranges, pos, data = {}, 0, part["ranges"]
        for s in STREAMS:
            files, c = self.files_of(s, n, mask), len(LIVE[s])
            both = np.zeros((len(files), c, 2), dtype=np.int64)
            for i in range(len(files)):
                for j in range(c):
                    a, pos = C.get_varint(data, pos)
                    k, pos = C.get_varint(data, pos)
                    both[i, j] = C.unzigzag(a), k
            ranges[s] = both[..., 0], both[..., 1]
        assert pos == len(data), (pos, len(data))
        _wait(t, "sides")
        fe_final, geo_q = self.part(xyz, mask, hyper, side, lists, ranges)
        side.done()
        _wait(t, "main")
        return xyz, torch.cat([fe_final, geo_q], -1), C.part_digests(xyz, mask, {}, fe_final, geo_q), C._seconds(t)


def _wait(times: dict, key: str) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times[key] = time.time()


# ---------------------------------------------------------------- files

def pack(name: str, model_id: bytes, lam: float, parts: list) -> bytes:
    out = bytearray(MAGIC + bytes([VERSION, len(name.encode())]) + name.encode() + model_id + struct.pack("<f", lam))
    C.put_varint(out, len(parts))
    for part in parts:
        for key in SECTIONS:
            C.put_varint(out, len(part[key]))
            out += part[key]
    return bytes(out)


def unpack(data: bytes) -> dict:
    """The header's fields, every part's sections, and the bytes of each (`ledger`: they add up to the file)."""
    assert data[:4] == MAGIC and data[4] == VERSION, data[:5]
    n = data[5]
    pos = 6 + n + 8 + 4
    out = {"arm": data[6: 6 + n].decode(), "model_id": data[6 + n: 14 + n], "lam": float(str(np.float32(struct.unpack("<f", data[14 + n: pos])[0]))), "parts": []}
    count, pos = C.get_varint(data, pos)
    ledger = {"header": pos, "lengths": 0, **{k: 0 for k in SECTIONS}}
    for _ in range(count):
        part = {}
        for key in SECTIONS:
            start = pos
            size, pos = C.get_varint(data, pos)
            part[key] = data[pos: pos + size]
            ledger["lengths"] += pos - start
            ledger[key] += size
            pos += size
        out["parts"].append(part)
    assert pos == len(data) == sum(ledger.values()), (pos, len(data), ledger)
    return {**out, "ledger": {"total": len(data), **ledger}}


def ledger_of(data: bytes, share: dict) -> dict:
    """The file's ledger with the lanes' one stream by what stands in it (`share`: the writer's, its codes' lengths, rounded to bytes); `lanes`: what is left of it, the last states and the rounding."""
    ledger = unpack(data)["ledger"]
    main, share = ledger.pop("main"), {k: round(v) for k, v in share.items()}
    return {**ledger, **share, "lanes": main - sum(share.values())}


def encode_scene(arm: Rapid, parts: list) -> tuple:
    """(the file's bytes, {"digests", "seconds", "share"}) of a scene given as its parts' (xyz, fea)."""
    arm.begin_scene()
    sections, info = [], {"digests": [], "seconds": [], "share": {}}
    for xyz, fea in parts:
        out, digests, seconds, share = arm.encode_part(xyz.to(arm.device), fea.to(arm.device))
        sections.append(out)
        info["digests"].append(digests)
        info["seconds"].append(seconds)
        for k, v in share.items():
            info["share"][k] = info["share"].get(k, 0.0) + v
    return pack(arm.name, arm.identity(), arm.lam, sections), info


def decode_scene(arm: Rapid, data: bytes) -> tuple:
    """(positions, attributes of the whole scene, on the CPU, the parts in order; {"digests", "seconds"})."""
    c = unpack(data)
    assert (arm.name, arm.identity()) == (c["arm"], c["model_id"]), "not the network this file was coded with"
    most = 1 << max(22, (max(len(p["main"]) for p in c["parts"]) - 1).bit_length())                                             # (room for the longest part, and for most scenes to come)
    if arm.reading is None or arm.reading.most < most // 4:
        arm.reading = Reading(most, arm.device)
    arm.begin_scene()
    xyzs, feas, info = [], [], {"digests": [], "seconds": []}
    with ThreadPoolExecutor(min(4, len(c["parts"]))) as threads:        # (G-PCC's decoder takes a core a part)
        for part, positions in zip(c["parts"], threads.map(lambda p: C.decode_positions(p["xyz"], device="cpu"), c["parts"])):
            xyz, fea, digests, seconds = arm.decode_part(part, positions)
            xyzs.append(xyz.cpu())
            feas.append(fea.cpu())
            info["digests"].append(digests)
            info["seconds"].append(seconds)
    return torch.cat(xyzs), torch.cat(feas), info


def load(name: str, checkpoint: str | None, graphs: bool = True, lam: float | None = None) -> Rapid:
    """`lam`: FM's or F0's rate (a head's checkpoint knows its own)."""
    if name in ("FM", "F0"):
        return Rapid(C.load_arm(name, lam, checkpoint), lam, graphs)
    from .fcgs_combined_codec import load as load_combined

    if "@" in name:                                                     # (a head that goes on learning takes the fused steps)
        from .fcgs_rapid_learning import fused

        fused()
    arm = load_combined(name, checkpoint)
    assert lam is None or abs(arm.lam - lam) < 1e-9, (arm.lam, lam)
    return Rapid(arm, arm.lam, graphs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="gsclab.fcgs_rapid")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("ply", type=Path)
    e.add_argument("out", type=Path)
    e.add_argument("--arm", required=True)
    e.add_argument("--parts", type=int)
    e.add_argument("--rows", type=int)
    e.add_argument("--lam", type=float, help="FM's or F0's rate")
    d = sub.add_parser("decode")
    d.add_argument("bin", type=Path)
    d.add_argument("out", type=Path)
    for p in (e, d):
        p.add_argument("--checkpoint", help="the head's or FM's (F0 has none)")
        p.add_argument("--plain", action="store_true", help="without captured graphs (the same bits)")
    a = ap.parse_args(argv)
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    if a.cmd == "encode":
        data, info = encode_scene(load(a.arm, a.checkpoint, not a.plain, a.lam), C.scene_parts(a.ply, a.rows)[: a.parts])
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_bytes(data)
        info = {"ply": str(a.ply), "bytes": len(data), "ledger": unpack(data)["ledger"], **info}
        Path(f"{a.out}.json").write_text(json.dumps(info, indent=1))
    else:
        data = a.bin.read_bytes()
        head = unpack(data)
        xyz, fea, info = decode_scene(load(head["arm"], a.checkpoint, not a.plain, head["lam"]), data)
        torch.save({"xyz": xyz, "fea": fea}, a.out)
        info = {"bytes": len(data), **info}
        Path(f"{a.out}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({"bytes": info["bytes"], "seconds": info["seconds"], "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
