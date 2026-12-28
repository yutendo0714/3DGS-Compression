"""The coded parts of a scene in little main memory, their values unchanged (for the row files: gsclab.fcgs_rows).

A row file's rows may have their candidates in every part before the drawn one, and FM is asked for its predictions at them, part by part: `fcgs_lean.parked` keeps all of those parts as FCGS computes with
them, 4 bytes a number, 1.5 to 2 GB for a million Gaussians. On 2026-12-28 the scenes whose drawn part is the fifth or the seventh would have had to wait for 13 and 18 GB. Here a part that is put away
keeps

- the symbols as the whole numbers of steps that they are, in 1 or 2 bytes (the 240 channels of fea that never move are zeros), with one bit each for the zeros that carry a minus sign (what is rounded
  to zero from below; without them the values are the same, but not the bytes of the row files);
- steps that are the same in every row once;
- the decoded colours where FCGS's decoder made them (the fea path; on the feq path they are the symbols);
- not the frequencies: they come from the positions again, which stay on the card as before.

Every entry is read back when the part is put away and compared with what was given, bit by bit; one that does not come back the same stays as it was.

    p = Compact(model, fcgs_lean.parked(part))       a mapping with the part's keys: p["lat_q"] is made at every call
    xyz, fea = first_gaussians(ply, 3 * STEP)        the scene's first rows as fcgs_bridge.read_gaussians_cpu gives them, without its copies on the way (600 bytes a Gaussian at the peak), fea[a: b] read
                                                     when it is asked for
    Bank, bank_view, stream_view                     fcgs_scene_memory's, fcgs_scene_errors' and fcgs_lean's with nothing twice, or that is not asked for
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import torch

from . import fcgs_lean as lean
from . import fcgs_scene_errors as SE
from . import fcgs_scene_memory as SM
from .fcgs_entropy import _rows_apply
from .fcgs_memory import NEAR

LEAST = 1 << 20                                                        # bytes: smaller tensors stay as they are
PIECE = 1 << 16                                                        # rows


def same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32))


def back(k: torch.Tensor, step: torch.Tensor, minus: np.ndarray | None) -> torch.Tensor:
    """The rows' values: whole numbers times steps, the zeros named by `minus` (packed bits, a row's in whole bytes) with their sign."""
    out = k * step
    if minus is not None:
        raw = out.numpy().view(np.uint32)
        raw |= np.unpackbits(minus, axis=1, count=out.shape[1]).astype(np.uint32) << 31
    return out


def whole(x: torch.Tensor, step: torch.Tensor) -> tuple | None:
    """(x as whole numbers of `step` ([C] or [1]) in int8 or int16, step, the zeros with a minus sign or None): `back`'s arguments for the same bits; None if x is not such."""
    pieces, signs, top = [], [], 0.0
    for a in x.split(PIECE):
        k = torch.round(a / step)
        top = max(top, float(k.abs().max()) if k.numel() else 0.0)
        if not top <= 32767:                                            # (a NaN as well)
            return None
        k, minus = k.to(torch.int16), np.packbits(((a == 0) & torch.signbit(a)).numpy(), axis=1)
        if not same_bits(back(k, step, minus), a):
            return None
        pieces.append(k.to(torch.int8) if top <= 127 else k)
        signs.append(minus)
    if not pieces:
        return None
    signs = np.concatenate(signs)
    return torch.cat([k.to(torch.int8 if top <= 127 else torch.int16) for k in pieces]), step, signs if signs.any() else None


class Compact(Mapping):
    """A parked part (the module's text). `gb` is what its big entries take now, `before` what they took."""

    def __init__(self, model, p: dict):
        self.model, self.small, self.kept = model, {}, {}
        steps = {"lat_q": model.Q, "lat_hyp_q": model.Q, "fe_hyp_q": model.Q, "geo_hyp_q": model.Q}
        for k, by in (("fe_q", "q_fe"), ("geo_q", "q_geo")):
            if k in p and len(p[by]):
                steps[k] = p[by][0].clone()
        for k in sorted(p, key=lambda k: k == "freq"):                  # (the frequencies after the positions)
            v = p[k]
            big = torch.is_tensor(v) and v.device.type == "cpu" and v.dtype == torch.float32 and v.dim() == 2 and v.numel() * 4 > LEAST
            entry = self._entry(k, v, p, steps) if big and k != "fe_final" else None
            if entry is not None and (entry[0] == "steps" or same_bits(self._made(entry), v)):        # (`whole` has looked itself)
                self.kept[k] = entry
            else:
                self.small[k] = v
        v = p.get("fe_final")
        if v is not None and v.numel() * 4 > LEAST and "fe_q" in p:     # last: it is made from the feq symbols
            at = p["mask_fea"].cpu()
            entry = ("colours", (at, v[at].clone()))
            if same_bits(self._made(entry), v):
                self.kept["fe_final"] = entry
                self.small.pop("fe_final", None)
        self.order = list(p)
        self.before = sum(p[k].numel() * 4 for k in p if k in self.kept) / 1e9
        self.gb = sum(t.numel() * t.element_size() if torch.is_tensor(t) else t.nbytes for _, held in self.kept.values() for t in held if hasattr(t, "nbytes") or torch.is_tensor(t)) / 1e9

    def _entry(self, k: str, v: torch.Tensor, p: dict, steps: dict) -> tuple | None:
        if k == "freq":
            return "frequencies", ()
        if k in steps:
            step = torch.as_tensor(steps[k], dtype=torch.float32).reshape(-1)
            held = whole(v, step)
            return None if held is None else ("steps", held)
        if bool((v == v[:1]).all()):
            return "row", (v[:1].clone(), len(v))
        return None

    def _made(self, entry: tuple) -> torch.Tensor:
        kind, held = entry
        if kind == "steps":
            k, step, minus = held
            out = torch.empty(k.shape)
            for i in range(0, len(k), PIECE):
                out[i: i + PIECE] = back(k[i: i + PIECE], step, None if minus is None else minus[i: i + PIECE])
            return out
        if kind == "row":
            return held[0].expand(held[1], -1)
        if kind == "frequencies":
            with torch.no_grad():
                return _rows_apply(self.model.freq_enc, self["norm_xyz"]).cpu()
        at, values = held
        out = torch.empty(len(at), values.shape[1])
        out[at], out[~at] = values, self["fe_q"]
        return out

    def __getitem__(self, k: str):
        return self.small[k] if k in self.small else self._made(self.kept[k])

    def __iter__(self):
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)

    def __contains__(self, k) -> bool:
        return k in self.small or k in self.kept


COLOURS = [*(f"f_dc_{i}" for i in range(3)), *(f"f_rest_{15 * c + k}" for k in range(15) for c in range(3)), "opacity", *(f"scale_{i}" for i in range(3)), *(f"rot_{i}" for i in range(4))]


def columns(v: np.ndarray, names) -> torch.Tensor:
    """[rows, names] of a .ply's rows (mapped, not read yet), taken block by block straight to their places."""
    out = np.empty((len(v), len(names)), dtype=np.float32)
    for i in range(0, len(v), PIECE):
        here = np.array(v[i: i + PIECE])                                # (a copy: the file's own pages are let go)
        for j, c in enumerate(names):
            out[i: i + len(here), j] = here[c]
    return torch.from_numpy(out)


class Rows:
    """The attributes of a scene's first rows, as fcgs_bridge.read_gaussians_cpu orders them, read for the slice that is asked for: fcgs_combined_train.make_rows takes them part by part."""

    def __init__(self, v: np.ndarray):
        self.v = v

    def __len__(self) -> int:
        return len(self.v)

    def __getitem__(self, rows: slice) -> torch.Tensor:
        return columns(self.v[rows], COLOURS)


def first_gaussians(ply: Path, rows: int) -> tuple[torch.Tensor, Rows]:
    """read_gaussians_cpu(ply), the first `rows` rows of it: the positions, and the attributes a slice at a time."""
    from plyfile import PlyData

    v = PlyData.read(str(ply)).elements[0].data[:rows]
    return columns(v, "xyz"), Rows(v)


class Bank(SM.Bank):
    """fcgs_scene_memory.Bank whose symbols are there once: the table of all parts is filled part by part, and the parts' own are let go."""

    def table(self) -> torch.Tensor:
        sizes, at = [len(s) for s in self.steps], 0
        table = torch.empty(sum(sizes), self.steps[0].shape[1], dtype=torch.int16)
        while self.steps:
            s = self.steps.pop(0)
            table[at: at + len(s)] = s
            at += len(s)
        self.steps = list(table.split(sizes))
        return table


def bank_view(head, bank: Bank, frame: tuple) -> SM.BankView | None:
    """fcgs_scene_errors.bank_view over the bank's one table."""
    if len(bank) < NEAR:
        return None
    return SM.BankView((SE.real_frame if SE.in_real(head) else SM.to_frame)(np.concatenate(bank.world), *frame[1:]), bank.table())


def stream_view(p, stream: str, device="cuda") -> dict:
    """fcgs_lean.stream_view without the other streams' tables, which a view of this one is never asked for."""
    other = {k for s, keys in lean.T.STREAM_KEYS.items() if s != stream for k in keys} - set(lean.T.STREAM_KEYS[stream])
    return lean.stream_view({k: p[k] for k in p if k not in other}, stream, device)
