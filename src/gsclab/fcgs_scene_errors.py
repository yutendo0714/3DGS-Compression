"""The memory of a scene that keeps, beside the symbols, what FM predicted there: gsclab.fcgs_error_memory's record (E091, over
E084's M) for E085's scene memory S (gsclab.fcgs_scene_memory: a row's candidates are the 64 nearest decoded rows of the part's
earlier stages and of the scene's earlier parts) and E087's window memory W (gsclab.fcgs_window_memory: also the rows of the row's
own stage before its sub-stage), or a memory without a head of its own (Reach). The decoder computed FM's mixture at every row of
the scene it has decoded.

    KeptScene    the record (error and log sig of fcgs_error_memory.Kept) of a stream's rows of the earlier parts, in the order of
                 fcgs_scene_memory.Bank's rows;
    ScenePositions   the candidates of S and W as fcgs_memory.Positions gives those of M;
    Reach        a memory of which the readers use the candidates only (fcgs_combined_reader.by_distance): it stands where a head does;
    features     fcgs_error_memory.features for any of the memories: M's candidates and head, or S's and W's (then the gap has a
                 fourth value, W's a fifth, and the statistics a seventh column, the rows of stage 0);
    bare_features   the same tensors for rows that have no candidates;
    drawn_rows   fcgs_error_train.drawn_rows (the same drawn rows for the same seed, scene and part) with their candidates;
    stream_bits, scene_record   the bits of whole scenes under readers of a memory (gsclab.fcgs_combined_reader), ideal and as
                 FCGS's coder writes them.
"""
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import fcgs_bridge as fb
from . import fcgs_error_train as ET
from . import fcgs_lean as lean
from . import fcgs_memory_train as T
from . import fcgs_scene_memory as SM
from . import fcgs_window_memory as WM
from .fcgs_coded_sizes import Sizes, at_edges, bounds, intervals, spans
from .fcgs_colours import Tints
from .fcgs_colours import in_steps as in_colour_steps
from .fcgs_combined_reader import HIDDEN, covered
from .fcgs_dict import CODER_CHUNK, _rows, _stream_tensors, fcgs_components
from .fcgs_error_memory import STREAMS, TOP, Columns, Kept, in_steps, mixture_bits, moments, pack
from .fcgs_geo import voxels
from .fcgs_memory import EVAL_ROWS, NEAR, Positions, candidate_features, content_value, group_bits, group_slices
from .fcgs_passes import Answers
from .fcgs_sites import Around, sites, told
from .fcgs_train import parts_of, scene_id


# ---------------------------------------------------------------- what is kept of the earlier parts

class KeptScene:
    """The record of a stream's rows of the scene's earlier parts, fp16 on the CPU: of all of them (parts added in turn), or, for
    a training scene, of the rows `rows` (sorted) only."""

    def __init__(self, rows: np.ndarray | None = None):
        self.rows, self.e, self.lk = rows, None, None

    def add(self, e: torch.Tensor, lk: torch.Tensor) -> None:
        for name, new in (("e", e), ("lk", lk)):
            old = getattr(self, name)
            new = new.to(torch.float16).cpu()
            setattr(self, name, new if old is None else torch.cat([old, new]))

    def at(self, rows: np.ndarray) -> tuple:
        if self.rows is not None:
            place = np.searchsorted(self.rows, rows)
            assert (self.rows[np.minimum(place, len(self.rows) - 1)] == rows).all(), "a row the record does not hold"
            rows = place
        i = torch.from_numpy(np.asarray(rows, dtype=np.int64))
        return self.e[i], self.lk[i]


class ScenePositions:
    """E085's and E087's candidates behind fcgs_memory.Positions' two calls: the nearest of the part's rows (`pos`) and of the
    earlier parts' (`view`, a fcgs_scene_memory.BankView, or None)."""

    def __init__(self, pos: Positions, view):
        self.pos, self.view = pos, view

    def near(self, rows: np.ndarray, k: int = NEAR) -> dict:
        return SM.scene_near(self.pos, rows, k, self.view)

    def offsets(self, rows: np.ndarray, found: dict) -> np.ndarray:
        return SM.scene_offsets(self.pos, rows, found, self.view)


class Reach(nn.Module):
    """A memory that has no head (a module without parameters): the 64 nearest rows of the part's earlier stages; with `bank` of the scene's earlier parts too; with
    `grow` also of the row's own stage before its sub-stage, a new sub-stage at the first file end (`chunk` rows) by which the part's
    decoded rows have grown by this share since the last one. The coder writes the files of a stage in turn, so more sub-stages ask
    for no more steps of the decoder, for searches only. `real`: near in the scene (`real_frame`); else, as for E084's to E087's
    memories, in FCGS's frame of the part, which divides each axis by its own standard deviation (2 to 5 times apart on dev) and moves
    what lies more than 3 of them from the mean onto the box."""

    def __init__(self, stream: str, bank: bool = True, grow: float | None = 0.125, chunk: int = 8192, real: bool = False):
        super().__init__()
        self.stream, self.bank, self.grow, self.chunk, self.real = stream, bank, grow, chunk, real

    def starts(self, cum: list[int]) -> np.ndarray:
        """The first rows of the sub-stages."""
        out = [0]
        for g in range(4):
            lo, hi = int(cum[g]), int(cum[g + 1])
            if lo > out[-1]:
                out.append(lo)
            for at in range(lo + self.chunk, hi, self.chunk) if self.grow is not None else ():
                if at >= (1 + self.grow) * out[-1]:
                    out.append(at)
        return np.asarray(out, dtype=np.int64)


class ReachPositions(WM.WindowPositions):
    """WindowPositions with a Reach's sub-stages."""

    def __init__(self, xyz, cum: list[int], reach: Reach, workers: int = 4):
        super().__init__(xyz, cum, 1, reach.chunk, workers)
        self.starts = reach.starts(self.cum)

    def near(self, rows: np.ndarray, k: int = NEAR) -> dict:
        """WindowPositions.near, the trees of the rows' sub-stages built side by side (rows drawn from a whole part need all of them)."""
        need = [int(u) for u in np.unique(self.sub_stages(rows)) if self.starts[u] >= k and int(u) not in self.subtrees]
        if len(need) > 1:
            with ThreadPoolExecutor(self.workers) as pool:
                list(pool.map(self.subtree, need[::-1]))                # (the largest first)
        return super().near(rows, k)


def of_scene(head) -> bool:
    return head.bank if isinstance(head, Reach) else isinstance(head, SM.SceneMemoryHead)


def of_window(head) -> bool:
    return head.grow is not None if isinstance(head, Reach) else isinstance(head, WM.WindowMemoryHead)


def in_real(head) -> bool:
    return isinstance(head, Reach) and head.real


def real_frame(world: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """World positions (float64, as G-PCC decodes them) in the part's place and size, one scale for the three axes and nothing cut:
    the box of FCGS's frame (mean -/+ 3 standard deviations) has the volume 1."""
    return (world - 0.5 * (lower + upper)) / np.exp(np.log(np.maximum(upper - lower, 1e-12)).mean()) + 0.5


def bank_view(head, bank: "SM.Bank", frame: tuple) -> "SM.BankView | None":
    """The rows of the scene's earlier parts as the head's memory sees them from a part of this frame (fcgs_scene_memory.part_frame)."""
    if len(bank) < NEAR:
        return None
    if in_real(head):
        return SM.BankView(real_frame(np.concatenate(bank.world), *frame[1:]), torch.cat(bank.steps))
    return bank.view(*frame[1:])


def positions(head, grids, cum: list[int], view, frame: tuple | None = None):
    """Where the head's memory finds its candidates (W's head carries its `sub_stages`: fcgs_combined_train.frozen). `frame`: of the
    part, for a memory in the real space."""
    if isinstance(head, Reach):
        xyz = grids.xyz
        if head.real:
            world = frame[0] if grids.sel is None else frame[0][grids.sel.cpu().numpy()]
            assert len(world) == len(xyz), (len(world), len(xyz))
            xyz = torch.from_numpy(real_frame(world, *frame[1:]))
        return ScenePositions(ReachPositions(xyz, cum, head) if of_window(head) else Positions(xyz, cum), view)
    if of_window(head):
        return ScenePositions(WM.WindowPositions(grids.xyz, cum, head.sub_stages, ET.PIECE), view)
    pos = Positions(grids.xyz, cum)
    return ScenePositions(pos, view) if of_scene(head) else pos


def read_rows(head, cum: list[int], keep: bool = False) -> int:
    """How many of the part's rows the record must hold: those of stages 0-2, for W (or `keep`, for the later parts) all."""
    return max(cum[4], 1) if keep or of_window(head) else T.candidate_rows(cum)


def read(head, x_all: torch.Tensor, q: torch.Tensor, found: dict, offsets, device, view, live: torch.Tensor | None = None) -> dict:
    """What the memory's own head reads of the candidates; a Reach, which has none, their channels `live` only."""
    if live is not None:
        assert isinstance(head, Reach)
        x_all, q, view = lean.Some(x_all, live), q[live], view and SimpleNamespace(steps=lean.Some(view.steps, live))
    if of_scene(head) or isinstance(head, Reach):
        return SM.scene_features(x_all, q, found, offsets, device, view)
    return candidate_features(x_all, q, found, offsets, device)


# ---------------------------------------------------------------- what a reader reads

def head_part(head, ys: list, feats: dict, q: torch.Tensor) -> list:
    """fcgs_error_memory.memory_part for any of the heads: per channel group the head's outputs (means, width, logit, log w), the
    candidates of its components, log w over the 64 and its statistics. A Reach has no outputs (None) and leaves the others empty but for
    the nearest one's distance and the stage: its readers go by the distance."""
    st = feats["stage"].long()
    if of_scene(head) or isinstance(head, Reach):
        stage = nn.functional.one_hot(torch.where(st == 0, SM.BANK_STAGE, (st - 1).clamp(0, 2)), 4).float()
    else:
        stage = nn.functional.one_hot((st - 1).clamp(0, 2), 3).float()
    if isinstance(head, Reach):
        n, none = len(st), torch.zeros(len(st), 2, device=st.device)
        stats = torch.cat([none, feats["log_d2_1"][:, None] / 10.0, stage], -1)
        top = torch.arange(TOP, device=st.device).expand(n, TOP)
        return [(None, top, none.new_zeros(n, NEAR), stats)] * len(ys)
    out, keys = [], head.keys(feats)
    valid = feats["valid"]
    for j, cols in enumerate(head.groups):
        y, c, n, sl = ys[j], len(cols), ys[j].shape[0], head.slices[j]
        w_all = head.attention(y, keys, feats["logd"])
        w, top = torch.topk(w_all, head.components, dim=1)
        w = w / w.sum(-1, keepdim=True)
        means = torch.gather(feats["values"][:, :, sl], 1, top[..., None].expand(n, head.components, c))
        ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
        stats = torch.cat([ent, w_all.max(-1, keepdim=True).values, feats["log_d2_1"][:, None] / 10.0, stage], -1)
        width = (nn.functional.softplus(head.width_head(y)[:, :c]) + 1e-3) * q[sl]
        logit = head.logit_head(torch.cat([y, stats], -1))[:, :c]
        logit = torch.where(valid[:, None], logit, torch.full_like(logit, -1e9))
        out.append(((means, width, logit, torch.log(w.clamp_min(1e-30))), top, torch.log(w_all.clamp_min(1e-30)), stats))
    return out


def kept_at(found: dict, kept: Kept, earlier: KeptScene | None, device) -> tuple:
    """(errors, log sig) [n, 64, C] recorded at the candidates: the part's rows in `kept`, the earlier parts' in `earlier`."""
    i, bank = found["i"], found.get("bank")
    if bank is None or not bank.any():
        at = torch.as_tensor(i, device=device)
        return kept.e[at], kept.lk[at]
    at = torch.as_tensor(np.where(bank, 0, i), device=device)
    e, lk, there = kept.e[at], kept.lk[at], torch.as_tensor(bank, device=device)
    e_b, lk_b = earlier.at(i[bank])
    e[there], lk[there] = e_b.to(device), lk_b.to(device)
    return e, lk


@torch.no_grad()
def features(stream: str, col: Columns, head, comps: list, ys: list, x_all: torch.Tensor, q: torch.Tensor, found: dict, offsets,
             kept: Kept, view=None, earlier: KeptScene | None = None) -> tuple[dict, list]:
    """fcgs_error_memory.features for M's head (the same numbers) or S's and W's, whose candidates may be the rows of `view`."""
    n, device = ys[0].shape[0], ys[0].device
    m, ls, lw = in_steps(comps, q, col.live)
    total = torch.logsumexp(torch.stack([c[2][:, col.live] for c in comps], -1), -1)
    C, live = len(col.live), col.live if isinstance(head, Reach) else None
    out = {"m": m, "ls": ls, "lw": lw, "y": torch.stack([content_value(y) for y in ys], 1),
           "A": torch.full((n, C), HIDDEN, device=device), "h": torch.ones(n, C, device=device)}         # (a Reach's: FM's mixture)
    parts, mem = {k: [] for k in ("v", "e", "lk", "logd", "offsets", "gap", "stage", "top", "lw_all", "logw", "stats")}, []
    for a in range(0, n, EVAL_ROWS):
        sl = slice(a, min(a + EVAL_ROWS, n))
        here = {k: v[sl] for k, v in found.items()}
        f = read(head, x_all, q, here, offsets[sl], device, view, live)
        e, lk = kept_at(here, kept, earlier, device)
        got = head_part(head, [y[sl] for y in ys], f, q)
        mem.append([g[0] for g in got])
        for j, (outputs, _, _, _) in enumerate(got):
            if outputs is not None:
                cols, own, (_, width, logit, _) = col.here[j], col.own[j], outputs
                out["h"][sl, cols] = width[:, own] / q[head.slices[j]][own]
                out["A"][sl, cols] = logit[:, own] - total[sl][:, cols]
        for key, value in (("v", torch.round(f["steps"] if live is not None else f["steps"][:, :, col.live])), ("e", e), ("lk", lk), ("logd", f["logd"]),
                           ("offsets", f["offsets"]), ("gap", f["gap"]), ("stage", f["stage"]),
                           ("top", torch.stack([g[1] for g in got], 1)), ("lw_all", torch.stack([g[2] for g in got], 1).half()),
                           ("logw", torch.stack([torch.zeros_like(g[2][:, :TOP]) if g[0] is None else g[0][3] for g in got], 1)),
                           ("stats", torch.stack([g[3] for g in got], 1))):
            parts[key].append(value)
        del f, got, e, lk
    out.update({k: torch.cat(v) for k, v in parts.items()})
    return out, [None if mem[0][j] is None else tuple(torch.cat([p[j][t] for p in mem]) for t in range(4)) for j in range(len(ys))]


@torch.no_grad()
def bare_features(col: Columns, head, comps: list, ys: list, q: torch.Tensor) -> dict:
    """`features` of rows without candidates: FM's part and the width the memory's head gives; the rest as
    fcgs_combined_reader.covered shows it, and "bare" [n] ones."""
    n, C, G, device = ys[0].shape[0], len(col.live), len(ys), ys[0].device
    m, ls, lw = in_steps(comps, q, col.live)
    h = torch.ones(n, C, device=device)
    for j, y in enumerate(ys) if not isinstance(head, Reach) else ():
        h[:, col.here[j]] = (nn.functional.softplus(head.width_head(y)) + 1e-3)[:, col.own[j]]
    none = {"v": (n, NEAR, C), "e": (n, NEAR, C), "lk": (n, NEAR, C), "A": (n, C), "logd": (n, NEAR), "offsets": (n, NEAR, 3), "lw_all": (n, G, NEAR),
            "logw": (n, G, TOP), "stats": (n, G, 7 if of_scene(head) or isinstance(head, Reach) else 6)}
    f = {"m": m, "ls": ls, "lw": lw, "y": torch.stack([content_value(y) for y in ys], 1), "h": h, "bare": torch.ones(n, device=device),
         **{k: torch.zeros(size, device=device) for k, size in none.items()},
         **{k: torch.zeros(size, dtype=torch.int64, device=device) for k, size in {"gap": (n, NEAR), "stage": (n,), "top": (n, G, TOP)}.items()}}
    return covered(f)


# ---------------------------------------------------------------- one stream of one part

class Stream:
    """A part's stream: its grids, positions, symbols and steps, and the rows' inputs to FM."""

    def __init__(self, model, p: dict, s: str):
        self.model, self.p, self.s = model, p, s
        self.grids = lean.LeanGrids(model, p, s)
        self.dev, self.cum = self.grids.xyz.device, [int(c) for c in self.grids.cum]
        self.col = Columns(s, self.dev)
        _, self.x_all, q_all = _stream_tensors(p, s)
        self.q = torch.ones(self.x_all.shape[1], device=self.dev) if q_all is None else q_all[0].float()
        self.ql = self.q[self.col.live]
        self.stage, self.built = None, None

    def rows(self, g: int, idx: torch.Tensor) -> dict:
        """The inputs of rows of stage g (the grids of the last stage asked for are kept)."""
        if g != self.stage:
            self.built = None                                          # they go before the next ones are built
            self.built, self.stage = self.grids.build(g) if g > 0 else None, g
        ctx = self.grids.read(self.built, self.grids.xyz[idx]) if self.built is not None else \
            self.grids.xyz.new_zeros(len(idx), 12 * self.grids.width)
        return _rows(self.p, self.s, self.grids, idx, torch.cat([ctx, self.grids.freq[idx]], -1))

    def steps(self, r: dict) -> torch.Tensor:
        return torch.round(r["x"][:, self.col.live] / self.ql)


@torch.no_grad()
def record_rows(st: Stream, extra, g: int, rows: torch.Tensor, write) -> None:
    """FM's prediction at rows (sorted, all of stage g): write(place, symbols, mean, log sig) for each piece of them, `place` its
    slice of `rows`."""
    for i in range(0, len(rows), ET.MOMENT_CHUNK):
        r = st.rows(g, rows[i: i + ET.MOMENT_CHUNK].to(st.dev))
        comps = [tuple(c) for c in fcgs_components(st.model, st.s, r)] + [extra(r)]
        write(slice(i, i + ET.MOMENT_CHUNK), st.steps(r), *moments(*in_steps(comps, st.q, st.col.live)))


@torch.no_grad()
def recorded(model, extra, p: dict, s: str, rows: np.ndarray) -> tuple:
    """The record (errors, log sig: Kept's fp16) at the sorted rows of a coded part's stream (p: its stream_view)."""
    st = Stream(model, p, s)
    kept = Kept(len(rows), len(st.col.live), st.dev)
    rows = torch.from_numpy(rows)
    for g in range(4):
        a, b = int((rows < st.cum[g]).sum()), int((rows < st.cum[g + 1]).sum())
        record_rows(st, extra, g, rows[a: b], lambda at, x, mu, ls: kept.write(slice(a + at.start, min(a + at.stop, b)), slice(None), x, mu, ls))
    return kept.e, kept.lk


class Places:
    """Where the coded rows of a part's stream are, as Grids has them, without anything on the card: `xyz` in FCGS's frame, `sel` the
    part's rows of the stream (None: all), the stages' bounds `cum` and the number of rows `n`."""

    def __init__(self, p: dict, s: str):
        self.sel = {"fea": p["mask_fea"], "feq": p["mask_feq"], "geo": None}[s]
        self.cum = [int(c) for c in {"fea": p["kn"], "feq": p["tn"], "geo": p["sn"]}[s]]
        self.xyz = p["norm_xyz"] if self.sel is None else p["norm_xyz"][self.sel]
        self.n = len(self.xyz)


def earlier_record(model, extra, scene: list, s: str, need: np.ndarray) -> KeptScene | None:
    """The record at the rows `need` (sorted) of the scene's earlier parts ([(parked part, its rows of the stream)])."""
    if not len(need):
        return None
    out, start = KeptScene(need), np.cumsum([0, *(n for _, n in scene)])
    for k, (p, _) in enumerate(scene):
        mine = need[(need >= start[k]) & (need < start[k + 1])] - start[k]
        if len(mine):
            out.add(*recorded(model, extra, lean.stream_view(p, s), s, mine))
    return out


class Drawing:
    """One stream's drawn rows of a part under one memory: their candidates (found before the stream is on the card), then their
    features, piece by piece in the coding order (drawn_rows)."""

    def __init__(self, head, places: Places, drawn: torch.Tensor, view, frame: tuple):
        self.head, self.view = head, view
        pos = positions(head, places, places.cum, view, frame)
        found = pos.near(drawn.numpy(), NEAR)
        self.has = torch.from_numpy(found["valid"])
        assert view is None or self.has.all(), places.cum
        assert bool((self.has[1:] >= self.has[:-1]).all())              # the rows without candidates come first
        self.without = int((~self.has).sum())
        self.found = {k: v[self.without:] for k, v in found.items()}
        self.offsets = pos.offsets(drawn[self.without:].numpy(), self.found)
        i = self.found["i"]
        self.own, self.before = (np.unique(i), i[:0, 0]) if view is None else (np.unique(i[~self.found["bank"]]), np.unique(i[self.found["bank"]]))
        self.pieces, self.xs, self.fm0, self.sums = [], [], 0.0, []

    def piece(self, st: Stream, r: dict, comps: list, ys: list, rows: torch.Tensor, at: int, kept: Kept, earlier: KeptScene | None,
              makers: list, bare: bool) -> None:
        """The drawn rows `rows` (on the card; from place `at` of the drawn ones on) of one stage, with FM's components of them."""
        cut = min(max(self.without - at, 0), len(rows))
        for sl, none in ((slice(0, cut), True), (slice(cut, len(rows)), False)):
            if sl.start < sl.stop:
                self._some(st, {k: r[k][sl] for k in ("x", "q")}, [tuple(t[sl] for t in c) for c in comps], [y[sl] for y in ys], rows[sl],
                           at + sl.start, none, kept, earlier, makers, bare)

    def _some(self, st, r, comps, ys, rows, at, none, kept, earlier, makers, bare) -> None:
        col, s, x = st.col, st.s, st.steps(r)
        if none and not bare:
            m, ls, lw = in_steps(comps, st.q, col.live)
            self.fm0 += mixture_bits(x, m, ls.exp(), lw.exp()).double().sum().item()
            return
        if none:                                                        # the memory's own mixture there is FM's
            f, mem = bare_features(col, self.head, comps, ys, st.q), [None] * len(ys)
            cues = told(makers, rows, None)
        else:
            here = slice(at - self.without, at - self.without + len(rows))
            found = {k: v[here] for k, v in self.found.items()}
            f, mem = features(s, col, self.head, comps, ys, st.x_all, st.q, found, self.offsets[here], kept, self.view, earlier)
            cues = {**told(makers, rows, found), **({"bare": torch.zeros(len(x), device=st.dev)} if bare else {})}
        for j, c in enumerate(group_slices(s)):                         # FM's and the memory's own bits on every channel, for the check
            sub = [(m[:, c], v[:, c], l[:, c]) for m, v, l in comps]
            two = [group_bits(r["x"][:, c], r["q"][:, c], sub, mm).double() for mm in ((None, mem[j]) if mem[j] is not None else (None,))]
            self.sums.append(torch.stack([v for b in (two * 2)[:2] for v in (b.sum(), b[:, col.own[j]].sum())]))
        self.pieces.append(pack({**f, **cues}))
        self.xs.append(x.to(torch.int16).cpu())

    def record(self, n: int, drawn: int) -> dict:
        return {"f": {k: torch.cat([pc[k] for pc in self.pieces]) for k in self.pieces[0]}, "x": torch.cat(self.xs), "fm0": self.fm0,
                "part_rows": n, "drawn": drawn, "e084_bits": dict(zip(("fm_all", "fm_live", "m_all", "m_live"), torch.stack(self.sums).sum(0).tolist()))}


def cue_makers(s: str, parts: list, around: list | None, colour: bool, device) -> list:
    """What gives the rows of a stream of the last of `parts` (prepared parts of a scene, parked) their cues: the decoded colours (`colour`; geo
    only) and the lie of the decoded positions (`around`: per part fcgs_sites.sites)."""
    out = []
    if colour and s == "geo":
        out.append(Tints(in_colour_steps(parts[-1]["fe_final"], device), [in_colour_steps(p["fe_final"], "cpu") for p in parts[:-1]]))
    if around is not None:
        out.append(Around(around, [None if s == "geo" else p["mask_" + s].cpu() for p in parts], device))
    return out


def part_sites(xyz: torch.Tensor) -> dict:
    """fcgs_sites.sites of a part from its original positions, before FCGS's networks have seen it (E074's voxels: prepare's order)."""
    return sites(voxels(xyz)[1])


def same_places(around: dict, frame: tuple) -> None:
    """The sites are those of the part's decoded positions, row by row."""
    assert np.array_equal(around["world"].numpy(), frame[0]), "the sites are not of the part's positions"


@torch.no_grad()
def drawn_rows(model, extras: dict, heads: dict, parts: list, frames: list, part: int, rows: int, generator: torch.Generator,
               bare: bool = False, colour: bool = False, around: list | None = None) -> dict:
    """fcgs_error_train.drawn_rows with the candidates of the heads' memory. parts, frames: the scene's parts 0 .. part, parked, and
    each one's (positions, lower, upper) (fcgs_scene_memory.part_frame). The rows without candidates (in part 0 those of stage 0; for
    W those of its first sub-stage) give FM's bits only, or, with `bare`, their `bare_features` like the others. `colour`: geo's rows
    keep what the decoded colours say of them (fcgs_colours.Tints.cues). `around`: per part the lie of its positions (fcgs_sites.sites),
    of which every stream's rows keep what they can read (fcgs_sites.Around). With `heads` {memory: its heads} the same rows under each of the
    memories, {memory: its record}: the grids are built, and FM is asked for the rows and for all memories' candidates, once."""
    several = heads if "geo" not in heads else {"": heads}
    out = {name: {} for name in several}
    banks = {s: SM.Bank() for s in STREAMS}
    scene = any(of_scene(h["geo"]) for h in several.values())
    for k in range(part) if scene else ():                              # (M reads the part's rows only)
        SM.add_part(banks, parts[k], frames[k][0])
    for s in STREAMS:
        views = {}                                                      # one of the bank per space
        for h in several.values():
            if of_scene(h[s]) and in_real(h[s]) not in views:
                views[in_real(h[s])] = bank_view(h[s], banks[s], frames[part])
        places = Places(parts[part], s)
        drawn = torch.randperm(places.n, generator=generator)[:rows].sort().values
        drawings = {name: Drawing(h[s], places, drawn, views[in_real(h[s])] if of_scene(h[s]) else None, frames[part]) for name, h in several.items()}
        # the earlier parts first, one at a time, then this one: two parts' inputs and grids are never on the card together
        need = np.unique(np.concatenate([d.before for d in drawings.values()]))
        earlier = earlier_record(model, extras[s], [(p, len(w)) for p, w in zip(parts, banks[s].world)], s, need)
        torch.cuda.empty_cache()
        st = Stream(model, lean.stream_view(parts[part], s), s)
        assert st.cum == places.cum and st.grids.n == places.n
        kept = Kept(max(read_rows(h[s], st.cum) for h in several.values()), len(st.col.live), st.dev)
        own = torch.from_numpy(np.unique(np.concatenate([d.own for d in drawings.values()])))
        upto = range(0 if scene else part, part + 1)                    # the parts whose rows may be candidates (a memory of the part only asks for none before it)
        makers = cue_makers(s, [parts[k] for k in upto], [around[k] for k in upto] if around else None, colour, st.dev)
        for g in range(4):
            cand = own[(own >= st.cum[g]) & (own < st.cum[g + 1])]
            record_rows(st, extras[s], g, cand, lambda at, x, mu, ls: kept.write(cand[at].to(st.dev), slice(None), x, mu, ls))
            first, last = int((drawn < st.cum[g]).sum()), int((drawn < st.cum[g + 1]).sum())
            for i in range(first, last, ET.PIECE):
                here = drawn[i: min(i + ET.PIECE, last)].to(st.dev)
                r = st.rows(g, here)
                comps, ys = T.base_components(model, extras[s], s, r)
                for d in drawings.values():
                    d.piece(st, r, comps, ys, here, i, kept, earlier, makers, bare)
                del r, comps, ys
        for name, d in drawings.items():
            out[name][s] = d.record(st.grids.n, len(drawn))
        del st, kept, drawings, views, makers, d
        torch.cuda.empty_cache()
    return out if several is heads else out[""]


# ---------------------------------------------------------------- whole scenes, as the decoder goes

class BlockFiles:
    """The coder's bits of the readers that code a stream block by block (`blocked`): per channel group one file for `rows` rows of a
    stage (the codec's piece), in it the coder's runs of the channels that never move, under the memory's own mixture, then those
    of every block (fcgs_posterior.GroupWriter's files; `rows` more than a piece of the measurement, or a block of one channel
    would pay for a run every 2,048 symbols). A reader without a mixture of its own for these rows codes the group at once under the
    memory's. The integers the coder reads depend on the file's lowest and highest level, so the CDF at the symbols' edges waits
    here until the file is full."""

    def __init__(self, sizes: Sizes, stream: str, col: Columns, q: torch.Tensor, readers: dict, rows: int):
        assert rows % ET.PIECE == 0, rows
        self.sizes, self.col, self.q, self.rows = sizes, col, q, rows
        every, places = torch.arange(len(q), device=q.device), torch.arange(len(col.live), device=q.device)
        self.groups = [every[c] for c in group_slices(stream)]
        self.still = []                                                 # per group, the places in it of the channels that never move
        for own, c in zip(col.own, self.groups):
            still = torch.ones(len(c), dtype=torch.bool, device=q.device)
            still[own] = False
            self.still.append(still.nonzero()[:, 0])
        self.blocks = {}                                                # per reader and group, its blocks of each width [blocks, width]: places among the live channels
        for a, r in readers.items():
            widths = [{} for _ in self.groups]
            for b, j in enumerate(r.by_block.group.tolist()):
                here = places[r.by_block.here[b]]
                widths[j].setdefault(len(here), []).append(here)
            self.blocks[a] = [[torch.stack(v) for v in w.values()] for w in widths]
        self.stage, self.of_file, self.held, self.n = None, None, [], 0

    @torch.no_grad()
    def add(self, stage: int, x: torch.Tensor, comps: list, mem: list, edges: dict, asked: tuple | None = None, into: tuple = ("",)) -> None:
        """A piece's rows, of one stage (the end of a stage ends its file): their symbols x [n, all channels], the memory's mixture, and
        the CDF at the symbols' edges [2, n, live channels] under the mixtures of the readers that have one (gsclab.fcgs_passes.answer).
        The bits of the readers `asked` (None: of all) are counted under the names (t, reader), t of `into`; a file has one of both."""
        if stage != self.stage:
            self.write()
            self.stage = stage
        asked = tuple(self.blocks if asked is None else asked)
        assert not self.held or self.of_file == (asked, into), (self.of_file, asked, into)
        self.of_file, n, v = (asked, into), len(x), torch.round(x / self.q)
        need = [len(still) > 0 or any(a not in edges for a in asked) for still in self.still]

        def under(c, one: tuple | None) -> torch.Tensor:                # [2, n, the channels c] under the memory's mixture (None: FM's)
            lists = T.mixture_lists([(m[:, c], s[:, c], w[:, c]) for m, s, w in comps], one)
            return at_edges(v[:, c], self.q[c], *(torch.stack(t, -1).view(n, len(self.q[c]), -1) for t in lists))

        if any(need) and all(m is None for m in mem):                   # (all groups at once)
            whole = under(slice(None), None)
            whole = [whole[:, :, c] for c in self.groups]
        else:
            whole = [under(c, m) if wanted else None for c, m, wanted in zip(self.groups, mem, need)]
        self.held.append((v, edges, whole))
        self.n += n
        if self.n >= self.rows:
            self.write()

    @torch.no_grad()
    def write(self) -> None:
        if not self.held:
            return
        (asked, into), live = self.of_file, self.col.live
        v = torch.cat([h[0] for h in self.held])
        of = {a: torch.cat([h[1][a] for h in self.held], 1) for a in asked if a in self.held[0][1]}
        plain = [a for a in asked if a not in of]

        def files(symbols: int) -> int:
            return -(-symbols // self.sizes.chunk)

        def count(arms: list, low: torch.Tensor, high: torch.Tensor) -> None:
            self.sizes.add([(t, a) for t in into for a in arms], low, high)

        for j, c in enumerate(self.groups):
            (lo, hi), still = v[:, c].aminmax(), self.still[j]
            under = torch.cat([h[2][j] for h in self.held], 1) if self.held[0][2][j] is not None else None
            heads = dict.fromkeys(plain, files(len(v) * len(c)))        # the coder's files of the group: they share one head
            if plain:
                count(plain, *bounds(under.reshape(2, -1), v[:, c].reshape(-1), lo, hi))
            if of and len(still):
                count(list(of), *bounds(under[:, :, still].reshape(2, -1), v[:, c[still]].reshape(-1), lo, hi))
            for a, edges in of.items():
                heads[a] = files(len(v) * len(still))
                for i in self.blocks[a][j]:                             # [blocks, width]
                    count([a], *(e.transpose(0, 1).reshape(len(i), -1) for e in bounds(edges[:, :, i], v[:, live[i]], lo, hi)))
                    heads[a] += len(i) * files(len(v) * i.shape[1])
            for a, n in heads.items():
                for t in into:
                    self.sizes.bits[t, a] -= 96 * (n - 1)
        self.held, self.n = [], 0


class Share:
    """The files of a scene on which the arms that only answer what a part of the head is worth are measured: one of every `every` files
    (`rows` rows of a stage each) from a place drawn per part, stream and stage; the same ones for every arm and seed."""

    def __init__(self, scene: str, every: int, rows: int):
        self.scene, self.every, self.rows = scene, every, rows

    def takes(self, part: int, stream: str, stage: int, row: int) -> bool:
        """Whether the file with this row of the stage (counted from its start) is one of them."""
        first = int(hashlib.sha256(f"E092/{self.scene}/{part}/{stream}/{stage}".encode()).hexdigest()[:12], 16) % self.every
        return row // self.rows % self.every == first


class Tally:
    """The bits of one stream's names over the rows given to it: FM's, the memory's own (`base`) and the `readers`', ideal and, for those in
    `coded`, the coder's, which `sizes` counts under (`key`, name)."""

    def __init__(self, key: str, base: str, readers: dict, coded: list[str], sizes: Sizes, device):
        self.key, self.readers, self.sizes, self.rows = key, readers, sizes, 0
        self.names = ["FM", base, *readers]
        self.ideal = torch.zeros(len(self.names), dtype=torch.float64, device=device)
        self.coded = [k for k in coded if k in self.names]

    def add(self, bits: dict, rows: int) -> None:
        self.ideal += torch.stack([bits[k] for k in self.names])
        self.rows += rows

    def done(self, first: dict, arms: list[str], names: list[str]) -> dict:
        """The record of all `arms` (first: the arm whose reader an arm shares) and of the coder's `names`."""
        ideal = dict(zip(self.names, self.ideal.tolist()))
        of = {k: first.get(k, k) for k in (*(k for k in self.names if k not in arms), *arms)}
        return {"ideal": {k: ideal[a] for k, a in of.items() if a in ideal},
                "coded": {k: self.sizes.bits.get((self.key, first.get(k, k)), 0) for k in names if first.get(k, k) in self.coded}, "rows": self.rows}


def group_intervals(col: Columns, j: int, xg: torch.Tensor, qg: torch.Tensor, m_lists: tuple, edges: dict) -> tuple:
    """fcgs_error_train.coded_intervals from the readers' CDF at the edges [2, n, live channels] in place of their mixtures."""
    n, width = xg.shape
    v, lo, hi = spans(xg.reshape(-1), qg.reshape(-1), CODER_CHUNK)
    m = intervals(v, lo, hi, qg.reshape(-1), *(torch.stack(t, -1) for t in m_lists))
    at = (torch.arange(n, device=v.device)[:, None] * width + col.own[j]).view(-1)
    return m, {a: tuple(under.index_copy(0, at, own) for under, own in zip(m, bounds(e[:, :, col.here[j]].reshape(2, -1), v[at], lo[at], hi[at])))
               for a, e in edges.items()}


@torch.no_grad()
def stream_bits(model, extra, head, readers: dict, p: dict, s: str, coded: list[str], base: str, view=None,
                earlier: KeptScene | None = None, keep: bool = False, file_rows: int = ET.PIECE, makers: list = (),
                share: Share | None = None, on_share: tuple = (), part: int = 0, frame: tuple | None = None, answers: Answers | None = None) -> tuple[dict, Kept]:
    """fcgs_error_train.stream_bits over any of the memories: FM's, the memory's own (`base`: its name) and every reader's bits of
    one stream of a part, ideal and, for the names in `coded`, as FCGS's coder writes them (the readers that go block by block in
    files of `file_rows` rows, BlockFiles); and the record of its rows (`keep`: of all, for the later parts). `makers`: what gives
    the rows the cues the readers may ask (cue_makers). With `share` the arms `on_share` are measured on its files only, and "on_share" holds the bits of
    all names on these files (`part`: the part's place in the scene); if these are all the arms, over a memory without a head of its own, the other
    files are passed over but for what the memory keeps of their rows, and the record of all rows is empty. `frame`: the part's (`positions`). `answers`: how the readers are asked
    (gsclab.fcgs_passes.Answers; its captured graphs serve all streams, parts and scenes). A reader that goes on learning while the rows are decoded has two
    methods: `begin_stream` is told the part's place in the scene and the steps of the live channels, `follow` is
    shown every piece of rows after its bits were taken: (its features, None where the reader has no mixture of its own; the symbols; the
    piece's first row and the number of rows of the stage)."""
    st, answers = Stream(model, p, s), answers or Answers(False)
    col, cum = st.col, st.cum
    arms, names = list(readers), coded                                  # arms that share this stream's reader are measured once, as the first
    first = {a: next(b for b in arms if readers[b][s] is readers[a][s]) for a in arms}
    everywhere = {first[a] for a in arms if share is None or a not in on_share}                    # (the readers asked at every row)
    readers, coded = {a: readers[a][s] for a in arms if first[a] == a}, list(dict.fromkeys(first.get(k, k) for k in names))
    kept, sizes = Kept(read_rows(head, cum, keep), len(col.live), st.dev), Sizes(CODER_CHUNK)
    whole = Tally("all", base, {a: r for a, r in readers.items() if a in everywhere}, coded, sizes, st.dev)
    some = Tally("share", base, readers, coded, sizes, st.dev) if share is not None else None
    blocked = {a: r for a, r in readers.items() if a in coded and r.blocked}
    files = BlockFiles(sizes, s, col, st.q, blocked, file_rows) if blocked else None

    def shared(g: int, row: int) -> bool:
        return some is not None and share.takes(part, s, g, row - cum[g])

    for reader in readers.values():
        if hasattr(reader, "begin_stream"):
            reader.begin_stream(part, st.ql)
    passes = some is not None and not whole.readers and isinstance(head, Reach)                    # (over all files but the share's)
    for g, rows, found, offsets in ET.searched(positions(head, st.grids, cum, view, frame), cum, wanted=shared if passes else None):
        r = x = f = comps = ys = mem = got = fm = own = under = sub = m = theirs = None            # (nothing of the piece before stays: a stage's grids need the room)
        if found is None and rows[-1] >= len(kept.e):
            continue
        idx = torch.from_numpy(rows).to(st.dev)
        r = st.rows(g, idx)
        comps, ys = T.base_components(model, extra, s, r)
        x = st.steps(r)
        if rows[-1] < len(kept.e):
            kept.write(slice(int(rows[0]), int(rows[-1]) + 1), slice(None), x, *moments(*in_steps(comps, st.q, col.live)))
        if found is None:
            continue
        has = bool(found["valid"].all())
        assert has or not found["valid"].any(), (s, g, int(rows[0]))
        into = [some] if passes else [whole, some] if shared(g, int(rows[0])) else [whole]
        asked, f = into[-1].readers, None
        if has:
            f, mem = features(s, col, head, comps, ys, st.x_all, st.q, found, offsets, kept, view, earlier)
            f = ET.rounded({**f, **told(makers, idx, found)})
        else:                                                           # the memory's own mixture is FM's; the readers' too, or their own
            mem = [None] * len(ys) if isinstance(head, Reach) else head(ys, read(head, st.x_all, st.q, found, offsets, st.dev, view), st.q)
            if any(reader.bare for reader in asked.values()):
                f = ET.rounded({**bare_features(col, head, comps, ys, st.q), **told(makers, idx, None)})
        got = answers({a: reader for a, reader in asked.items() if has or reader.bare}, f, x, st.ql) if f is not None else {}
        fm = group_bits(r["x"], r["q"], comps, None).double()           # [n, all channels]
        under = [(j, c, [(a[:, c], b[:, c], l[:, c]) for a, b, l in comps]) for j, c in enumerate(group_slices(s))]
        own = fm if all(m is None for m in mem) else torch.cat([group_bits(r["x"][:, c], r["q"][:, c], sub, mem[j]).double() for j, c, sub in under], 1)
        bits = {"FM": fm.sum(), base: own.sum()}
        still = bits[base] - own[:, col.live].sum()                     # (the channels that never move: the memory's mixture for every arm)
        bits.update({a: still + got[a][0].double().sum() if a in got else bits[base] for a in asked})
        for sums in into:
            sums.add(bits, len(rows))
        grouped = [a for a in into[-1].coded if a not in blocked]       # a coder call takes the group, a piece of rows a file
        for j, c, sub in under if grouped else ():
            m, theirs = group_intervals(col, j, r["x"][:, c], r["q"][:, c], T.mixture_lists(sub, mem[j]), {a: got[a][1] for a in grouped if a in got})
            for a in grouped:                                           # (an arm without a mixture of its own here codes the memory's)
                sizes.add([(sums.key, a) for sums in into if a in sums.coded], *theirs.get(a, m))
        if files is not None:
            mine = tuple(a for a in asked if a in blocked)
            files.add(g, r["x"], comps, mem, {a: got[a][1] for a in mine if a in got}, mine, tuple(sums.key for sums in into))
        for reader in asked.values():                                   # (the rows are decoded now)
            if hasattr(reader, "follow"):
                reader.follow(f if has or reader.bare else None, x, int(rows[0]) - cum[g], cum[g + 1] - cum[g])
    if files is not None:
        files.write()
    sizes.flush()
    out = {"ideal": {}, "coded": {}, "rows": 0} if passes else whole.done(first, arms, names)
    assert passes or out["rows"] == st.grids.n
    return {**out, **({"on_share": some.done(first, arms, names)} if some is not None else {})}, kept


@torch.no_grad()
def scene_record(model, extras: dict, heads: dict, readers: dict, ply: Path, coded: list[str], base: str, file_rows: int = ET.PIECE,
                 share: int = 0, on_share: tuple = (), answers: Answers | None = None) -> dict:
    """A scene's bits, its parts in turn; with S's or W's heads each part's rows, symbols and predictions join the later parts' memory.
    `share` n: the arms `on_share` on one file in n only (Share). `answers`: of `stream_bits`."""
    xyz, fea, count = parts_of(ply, device="cpu")
    torch.cuda.reset_peak_memory_stats()
    scene, parts, t0 = of_scene(heads["geo"]), [], time.time()
    banks, records = {s: SM.Bank() for s in STREAMS}, {s: KeptScene() for s in STREAMS}
    colour, seen = any(getattr(per["geo"], "colour", False) for per in readers.values()), []       # (seen: what the earlier parts leave for the cues)
    lies = any(getattr(r, "around", False) for per in readers.values() for r in per.values())
    ahead = ThreadPoolExecutor(1)                                       # the lie of the positions, part after part beside the card's work
    around = [ahead.submit(part_sites, xyz[k * fb.STEP: (k + 1) * fb.STEP]) for k in range(count)] if lies else None
    for part in range(count):
        sl, last = slice(part * fb.STEP, (part + 1) * fb.STEP), part == count - 1
        p = lean.prepared(model, xyz[sl], fea[sl])
        frame = SM.part_frame(model, p) if scene or in_real(heads["geo"]) or lies else None
        if lies:
            around[part] = around[part].result()
            same_places(around[part], frame)
        whole = lean.parked(p)
        del p
        torch.cuda.empty_cache()
        out, kept = {}, {}
        for s in STREAMS:
            view = bank_view(heads[s], banks[s], frame) if scene else None
            before = seen if view is not None else []
            makers = cue_makers(s, [*before, whole], around[part - len(before): part + 1] if lies else None, colour, "cuda")
            out[s], k = stream_bits(model, extras[s], heads[s], readers, lean.stream_view(whole, s), s, coded, base, view, records[s],
                                    keep=scene and not last, file_rows=file_rows, makers=makers, part=part,
                                    share=Share(scene_id(ply), share, file_rows) if share else None, on_share=on_share, frame=frame, answers=answers)
            if scene and not last:
                kept[s] = (k.e.cpu(), k.lk.cpu())
            del k, view, makers
            torch.cuda.empty_cache()
        parts.append(out)
        if scene and not last:
            SM.add_part(banks, whole, frame[0])
            seen.append({k: whole[k] for k in ("fe_final", "mask_fea", "mask_feq")})
            for s in STREAMS:
                records[s].add(*kept[s])
                assert len(records[s].e) == len(banks[s])
        del whole

    def summed(records: list) -> dict:
        return {"rows": sum(r["rows"] for r in records), **{kind: {k: sum(r[kind][k] for r in records) for k in records[0][kind]} for kind in ("ideal", "coded")}}

    rec = {s: {**summed([p[s] for p in parts]), **({"on_share": summed([p[s]["on_share"] for p in parts])} if share else {})} for s in STREAMS}
    rec["gaussians"], rec["parts"] = int(xyz.shape[0]), count
    rec["peak_gib"], rec["seconds"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3), round(time.time() - t0)
    return rec
