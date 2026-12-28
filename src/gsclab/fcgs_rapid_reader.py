"""The trained head asked channel by channel through the kernels of fcgs_rapid.cu: what gsclab.fcgs_quick_codec's Steps do with several hundred small kernels a channel, in about seven.

    Program     the kernels for one set of sizes, on the card (NVRTC) or, for the tests, on the CPU (g++; the same text);
    Packed      a head's numbers as the kernels read them: those of each channel in a row (in the coding order), those of the stream in one list. Two inputs that are the same number in a head that reads
                symbols only (V: the errors are the likenesses) share one weight; layers without a bend between them are multiplied out;
    Asked       a file of rows: `show` (what the candidates show), `group` (FM's answers on a channel group, the first pass), `channel` (the coded mixture's table), `take` (the symbols join);
    Alone       the same questions without a head: the tables are those of FM's own mixture.

Heads: V, with the updates by the row's symbols (P, A), the lie of the positions (G), the local regression (L), without the memory's own head (D), for geo with the colours (K), form `att`; of the refined
letters A and T. The answers are the trained head's up to rounding; a writer and a reader both come this way, so their bits agree."""
from __future__ import annotations

import ctypes
import hashlib
import re
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import torch
from torch.nn import functional as nnf

from .fcgs_colours import SCALE
from .fcgs_error_memory import LIVE, Columns
from .fcgs_third_stage import inner

HEAD, SOURCE = (Path(__file__).with_name(f"fcgs_rapid.{end}") for end in ("h", "cu"))
CAP, BITS, LANES = 1024, 20, 512                     # levels a table holds; the probabilities' precision; the coder's lanes
THREADS = {"lanes": LANES, "pack": LANES, "codes": 256}          # threads a block (the others: 64, one a candidate)
KEY_COLUMNS = [*range(9), *range(10, 22)]            # (the 9th and the 10th are the same number)


@cache
def _on_cpu(text: str):
    folder = Path(tempfile.gettempdir()) / f"gsclab_rapid_{hashlib.sha256(text.encode()).hexdigest()[:16]}"
    folder.mkdir(exist_ok=True)
    (folder / "k.cpp").write_text(text)
    if not (folder / "k.so").exists():
        subprocess.run(["g++", "-O2", "-shared", "-fPIC", "-w", "-o", str(folder / "k.tmp"), str(folder / "k.cpp")], check=True)
        (folder / "k.tmp").replace(folder / "k.so")
    return ctypes.CDLL(str(folder / "k.so"))


@cache
def _on_card(head: str, body: str):
    from torch.cuda._utils import _cuda_load_module, _nvrtc_compile

    return _cuda_load_module(_nvrtc_compile('extern "C" {}\n' + body, "rapid", header_code="#define CARD\n" + head))


class Program:
    def __init__(self, macros: dict, device, source: Path = SOURCE):
        head, body = "".join(f"#define {k} {v}\n" for k, v in macros.items()) + HEAD.read_text(), source.read_text()
        self.card = torch.device(device).type == "cuda"
        self.kernels = _on_card(head, body) if self.card else _on_cpu(head + body)
        self.takes = {name: len(re.sub(r"//.*", "", args).split(",")) for name, args in re.findall(r"KERNEL (\w+)\(([^{]*)\) \{", body)}

    def __call__(self, name: str, blocks: int, *args) -> None:
        """`blocks` blocks of the kernel's threads (the CPU does all of the rows itself)."""
        assert len(args) == self.takes[name], (name, len(args), self.takes[name])
        assert all(a.is_contiguous() for a in args if torch.is_tensor(a)), name
        if self.card:
            getattr(self.kernels, name)(grid=(blocks, 1, 1), block=(THREADS.get(name, 64), 1, 1), args=list(args))
        else:
            getattr(self.kernels, name)(*(ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_int(a) for a in args))


def _laid(parts: dict, prefix: str, device, rows: int | None = None) -> tuple:
    """(the parts one after the other, [size] or [rows, size]; the macros that say where each one begins)."""
    macros, at, flat = {}, 0, []
    for name, t in parts.items():
        t = t.detach().float().reshape(*(() if rows is None else (rows,)), -1)
        macros[f"{prefix}_{name}"], at = at, at + t.shape[-1]
        flat.append(t)
    return torch.cat(flat, -1).contiguous().to(device), {**macros, prefix: at}


class Packed:
    def __init__(self, reader):
        r = inner(reader)
        letters = getattr(r, "letters", "")
        assert (r.form == "att" and r.post and r.past and r.alone and r.around and r.local and r.copies and r.bare and not (r.own or r.pick or r.blind) and r.gaps == 5
                and set(letters) <= {"A", "T"} and all(u.stop - u.start == 1 for u in r.by_block.here) and r.colour == (r.stream == "geo")), "a head that these kernels do not know"
        rel, C, device = r.relations, r.C, r.bias.device
        self.C, self.D, self.front, self.letters, self.stream = C, rel.D, rel.front, letters, r.stream
        self.order = [u.start for u in r.by_block.here]                  # turn -> live channel
        self.tables = torch.tensor(self.order, device=device), torch.tril_indices(rel.D, rel.D, device=device), 1 / torch.tensor(SCALE, device=device)
        self.pc, self.ps, self.rep, self.ask, self.still, self.second, self.last, more = self._numbers(r)
        self.macros = {"C": C, "D": rel.D, "FRONT": rel.front, "HID": r.net[0].out_features, "O": r.O, "KNOWN": (4 if "A" in letters else 2) * C, "COLOUR": int(r.colour), "THIRD": int("T" in letters),
                       "AGAIN": int("A" in letters), **more}
        # per channel group: the first live channel, the step to the next, how many, the first turn, how many up to it
        self.groups, at = [], 0
        for u in r.by_group.here:
            of = list(range(C))[u]
            self.groups.append((of[0], of[1] - of[0] if len(of) > 1 else 1, len(of), at, at + len(of)))
            at += len(of)

    @torch.no_grad()
    def refresh(self, reader) -> None:
        """The numbers of the head as it is now, in the same places (nothing here comes from the processor: a piece of a CUDA graph)."""
        for old, new in zip((self.pc, self.ps, self.rep, self.ask, self.still, self.second, self.last), self._numbers(inner(reader))):
            for a, b in zip(*((v,) if torch.is_tensor(v) else v for v in (old, new))):
                if a.data_ptr() != b.data_ptr():                        # (a layer that the kernels read as it stands is the head's own)
                    a.copy_(b)

    def _numbers(self, r) -> tuple:
        rel, C, device, letters, (turns, low, tint) = r.relations, r.C, r.bias.device, self.letters, self.tables
        w1, b1 = r.net[0].weight.detach(), r.net[0].bias.detach()
        sizes = {"rep": r.rep.out_features, "emb": r.emb.shape[1], "per": 6, "D": r.R, "Y": r.R, "l": r.R, "m": r.R, "rows": 2, "stats": 7, "own": 4, "past": r.read_past.out_features,
                 **({"hue": r.read_hue.out_features} if r.colour else {}), "lay": r.read_lay.out_features, "near": 2 * rel.H}
        assert sum(sizes.values()) == w1.shape[1] and (r.R, r.H, r.key_dim, rel.H, rel.front, r.O) == (7, 4, 16, 2, 9, 27), (sizes, w1.shape)
        w = dict(zip(sizes, w1.split(list(sizes.values()), 1)))
        zero = torch.zeros(C, 0, device=device)
        lin, third = r.lin.detach(), "T" in letters
        channel = {"BIAS": r.bias, "LOCAL": r.bias_local, "LIN": torch.cat([lin[..., :3] + lin[..., 3:6], (lin[..., 6] + lin[..., 7])[..., None]], -1), "OWN": r.lin_own, "NEAR": r.lin_local,
                   "AT": r.lin_at, "PAST": r.lin_past, "EMB": r.emb @ w["emb"].T, **({"THIRD": r.lin_third, "DEEP": r.emb_third @ r.third[0].weight[:, -r.emb_third.shape[1]:].T + r.third[0].bias} if third else {})}
        channel = {k: v[turns] for k, v in channel.items()}
        channel |= {"TEMPER": r.temper[:, :, turns].permute(1, 2, 0), "APART": r.lin_apart.transpose(0, 1), "LIKE": r.lin_like.transpose(0, 1) if r.colour else zero, "WIDTH": rel.log_width.T}         # (by turn already)
        pc, by_channel = _laid(channel, "PC", device, C)
        tri = torch.tril(rel.tri)
        psi = rel.log_nu.exp()[:, None, None] * (tri @ tri.transpose(-1, -2))
        stream = {"TINT": tint, "MOVE": r.lin_move if r.colour else zero, "WEIGHT": rel.log_weight, "LENGTH": torch.exp(-rel.log_length), "POWER": rel.power, "GAP": rel.lin_gap,
                  "APART": rel.lin_apart, "LIKE": rel.lin_like if r.colour else zero, "KEYB": r.key[0].bias,
                  "KEY1": torch.cat([(k := r.key[0].weight)[:, :8], k[:, 8:9] + k[:, 9:10], k[:, 10:]], 1).T, "KEY2": r.key[2].weight.T, "BETA": r.beta, "ROWS": w["rows"].sum(1),
                  "PSI": psi[:, low[0], low[1]], "KAPPA": rel.log_kappa.exp(), "NU": rel.log_nu.exp(), "AT0": rel.at0,
                  "FIRST": torch.cat([w["per"], w["D"] + w["Y"], w["l"] + w["m"], w["own"], w["near"]], 1).T, "KNOWN": (w["past"] @ r.read_past.weight).T,
                  **({"OUTB": r.third[2].bias, "OUT": r.third[2].weight, "THIRD": (r.third[0].weight[:, : r.read_third.out_features] @ r.read_third.weight).T} if third else {})}
        ps, by_stream = _laid(stream, "PS", device)
        # what torch multiplies: y -> the queries and the first layer; the static cues -> the first layer; the two other layers
        rep = (r.rep.weight.detach(), r.rep.bias.detach())
        ask = (torch.cat([r.query.weight, w["rep"]]).detach(), torch.cat([r.query.bias, torch.zeros_like(b1)]).detach())
        still = (torch.cat([w["stats"], w["lay"] @ r.read_lay.weight, *([w["hue"] @ r.read_hue.weight] if r.colour else [])], 1).detach(), b1)
        second = (r.net[2].weight.detach(), r.net[2].bias.detach())
        last = (torch.cat([r.net[4].weight, r.net_local.weight]).detach(), torch.cat([r.net[4].bias, r.net_local.weight.new_zeros(4)]).detach())
        return pc, ps, rep, ask, still, second, last, {**by_channel, **by_stream}


class File:
    """What the coder needs of a file of at most `rows` rows, whoever makes the tables; `p`: the stream's channels (`C` of them, `order`: turn -> live channel, `groups` as Packed's)."""

    def __init__(self, p, rows: int, components: int, macros: dict, device, zeros=None, cap: int = CAP, lanes: int = LANES):
        self.p, self.rows, self.F, self.cap, self.lanes, self.device = p, rows, components, cap, lanes, device
        assert not (torch.device(device).type == "cuda" and lanes != LANES)
        self.run = Program({**macros, "F": components, "CAP": cap, "BITS": BITS, "LANES": lanes}, device)
        self.z = z = zeros or (lambda shape, dtype=torch.float32: torch.zeros(shape, dtype=dtype, device=device))
        n, C, i32 = rows, p.C, torch.int32
        self.ctl, self.order = z((8 + 2 * C,), i32), torch.tensor(p.order, dtype=i32, device=device)
        self.fm, self.table, self.value = z((n, C, 3 * components)), z((n, cap + 1), i32), z((n,))
        self.X, self.fix, self.none = z((n, C)), z((n, C), i32), torch.zeros(1, dtype=i32, device=device)

    def one(self, rows: int, lo: int, levels: int) -> torch.Tensor:
        """A `ctl` for a block of the coder by itself: `rows` symbols from `lo` on, of `levels` levels (as the first channel's)."""
        ctl = [0] * len(self.ctl)
        ctl[0], ctl[8], ctl[8 + self.p.C] = rows, lo, levels
        return torch.tensor(ctl, dtype=torch.int32, device=self.device)

    def mixture(self, j: int, m: torch.Tensor, ls: torch.Tensor, lw: torch.Tensor) -> None:
        """FM's components on group j's channels [n, count, F], in steps."""
        c0, dc, count, _, _ = self.p.groups[j]
        self.fm[:, c0: c0 + dc * count: dc].copy_(torch.cat([m, ls, lw], -1))


class Channels:
    """A stream's live channels as Packed gives them, for the coder without a head: each channel group's one after the other."""

    def __init__(self, stream: str):
        self.stream, self.groups, self.order = stream, [], []
        for u in Columns(stream).here:
            of = list(range(len(LIVE[stream])))[u]
            self.groups.append((of[0], of[1] - of[0] if len(of) > 1 else 1, len(of), len(self.order), len(self.order) + len(of)))
            self.order += of
        self.C = len(self.order)


class Alone(File):
    """FM's own mixture codes the symbols."""

    def __init__(self, stream: str, rows: int, components: int, device, **more):
        p = Channels(stream)
        super().__init__(p, rows, components, {"C": p.C}, device, **more)

    def start(self, lay, hue) -> None:
        pass

    def group(self, j: int, m: torch.Tensor, ls: torch.Tensor, lw: torch.Tensor, y: torch.Tensor) -> None:
        self.mixture(j, m, ls, lw)

    def channel(self, t: int) -> None:
        self.run("alone", self.rows, self.ctl, self.fm, self.table, self.p.order[t], self.rows)

    def take(self, t: int) -> None:
        self.X[:, self.p.order[t]].copy_(self.value)


class Asked(File):
    """A file of at most `rows` rows. `components`: FM's (3 for geo, else 4)."""

    def __init__(self, packed: Packed, rows: int, components: int, zeros=None, cap: int = CAP, lanes: int = LANES):
        super().__init__(packed, rows, components, packed.macros, packed.pc.device, zeros, cap, lanes)
        p, n, C, D, hid, self.N, z = packed, rows, packed.C, packed.D, packed.macros["HID"], components + 23, self.z
        low, wide, known = D * (D + 1) // 2, max(g[2] for g in p.groups), p.macros["KNOWN"]
        # once a file
        self.V, self.logd, self.logw, self.off, self.gap, self.apart = z((n, C, 64)), z((n, 64)), z((n, 16)), z((n, 3, 64)), z((n, 64), torch.uint8), z((n, 10, 64), torch.float16)
        self.like, self.regw, self.cols, self.stats = z((n, 4, 64), torch.float16), z((n, 2, 64)), z((n, 9, 64)), z((n, 7))
        self.static = z((n, hid))
        # once a group
        self.mu, self.lp, self.seen, self.a0, self.base, self.rowsnum = z((n, C)), z((n, C)), z((n, 64)), z((n, 4, 64)), z((n, hid)), z((n,))
        self.mean, self.total, self.L, self.q, self.size = z((n, 2, D)), z((n, 2)), z((n, 2, low)), z((n, 2, D)), z((n, 2))
        self.wide1, self.mid1, self.h1, self.ones = z((n, 4, 64)), z((n, wide, 11)), z((n, wide, hid)), z((n, C, 2 * components + 22))
        # once a channel
        self.wide, self.mid, self.loc, self.deep = z((n, 4 * 64 + 32)), z((n, 11)), z((n, 4)), z((n, hid))
        self.mix = z((n, 3 * self.N))
        # what the row's symbols say so far
        self.Lk, self.past, self.acc, self.sums, self.third, self.acc3 = z((n, C, 64)), z((n, known)), z((n, hid)), z((n, 2)), z((n, 2 * C)), z((n, 64))

    def show(self, scale, ids, rows, who, pos, size, normal, along, symbols, tint) -> None:
        """What the candidates `ids` [., 64] of the table's `rows` show; ctl says how many rows there are and of which stage. (The table grows with the scene and moves: this is no piece of a graph.)"""
        n = self.rows
        self.run("candidates", n, self.ctl, scale, ids, rows, who, pos, size, normal, along, symbols, tint, self.p.ps, self.V, self.logd, self.logw, self.off, self.gap, self.apart, self.like,
                 self.regw, self.cols, self.stats, n)

    def start(self, lay, hue) -> None:
        """The rows' own numbers (lay [n, 24], for geo hue [n, 48]); no symbol of the file is known."""
        w, b = self.p.still
        self.static.copy_(nnf.linear(torch.cat([self.stats, lay, *([hue] if self.p.stream == "geo" else [])], -1), w, b))
        for t in (self.past, self.acc, self.sums, self.third, self.acc3):
            t.zero_()

    def _answers(self, h: torch.Tensor) -> torch.Tensor:
        return nnf.linear(nnf.gelu(nnf.linear(h, *self.p.second)), *self.p.last)

    def group(self, j: int, m: torch.Tensor, ls: torch.Tensor, lw: torch.Tensor, y: torch.Tensor) -> None:
        """FM's components on the group's channels [n, count, F] in steps, its representation y [n, 512] (content_value of it)."""
        c0, dc, count, t0, t1 = self.p.groups[j]
        n, run = self.rows, self.run
        self.mixture(j, m, ls, lw)
        said = nnf.linear(nnf.linear(y, *self.p.rep), *self.p.ask)
        query, shared = said[:, :64].contiguous(), said[:, 64:] + self.static
        run("grouped", n, self.ctl, self.p.ps, self.fm, query, shared, self.V, self.logd, self.off, self.gap, self.apart, self.mu, self.lp, self.seen, self.a0, self.base, self.rowsnum,
            c0, dc, count, t1, n)
        run("regression", 2 * n, self.p.ps, self.V, self.mu, self.lp, self.regw, self.cols, self.order, self.mean, self.total, self.L, self.q, self.size, t0, t1, n)
        h1, mid = self.h1.view(-1, self.h1.shape[-1])[: n * count], self.mid1.view(-1, 11)[: n * count]
        run("ask_first", n, self.ctl, self.p.pc, self.p.ps, self.V, self.mu, self.lp, self.logw, self.a0, self.base, self.rowsnum, self.wide1, mid, h1, c0, dc, count, t0, n)
        run("one", n, self.ctl, self.p.pc, self.V, self.mu, self.lp, self.fm, self.logw, self.wide1, mid, self._answers(h1), self.ones, c0, dc, count, t0, n)

    def channel(self, t: int) -> None:
        """The table of turn t's channel."""
        c, pc, n = self.p.order[t], self.p.pc[t], self.rows
        self.run("ask", n, self.ctl, pc, self.p.ps, self.V, self.mu, self.lp, self.logw, self.a0, self.apart, self.like, self.base, self.rowsnum, self.Lk, self.past, self.acc, self.sums, self.mean,
                 self.total, self.L, self.q, self.size, self.wide, self.mid, self.loc, self.deep, c, t, n)
        self.run("answer", n, self.ctl, pc, self.p.ps, self.V, self.mu, self.lp, self.fm, self.wide, self.mid, self.loc, self._answers(self.deep), self.third, self.acc3, self.mix, self.table, c, t, n)

    def take(self, t: int) -> None:
        """`value` joins the evidence."""
        c, pc, n = self.p.order[t], self.p.pc[t], self.rows
        self.run("taken", n, self.ctl, pc, self.p.ps, self.value, self.V, self.mu, self.lp, self.fm, self.logw, self.ones, self.mix, self.loc, self.L, self.Lk, self.past, self.acc, self.sums,
                 self.q, self.size, self.third, self.acc3, self.X, c, t, n)
