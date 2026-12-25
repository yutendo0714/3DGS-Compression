"""E085 (docs/experiments/E085_fcgs_scene_memory.md): E084's learnt memory (gsclab.fcgs_memory, arm M) with the
scene's earlier parts as candidates too: the scene memory.

FCGS codes a scene in parts of 1M Gaussians (the PLY's order), each on its own. E084's memory gives a row of stage
g >= 1 the 64 nearest rows (3D, in the part's normalised positions) of the part's stages 0 .. g-1; the rows of
stage 0 have none. A decoder that keeps the scene's decoded parts (it does: they are the scene) can also offer the
rows of parts 0 .. k-1 to every row of part k, the rows of stage 0 included. Here a row's candidates are the 64
nearest of the two sets:

  within  the part's rows of the earlier stages (E084's candidates);
  bank    the stream's rows of the scene's earlier parts: their positions as G-PCC decodes them (devoxelised), put
          in part k's frame (FCGS's normalize_xyz of part k: (x - lower) / (upper - lower), lower/upper = mean -/+
          3 std per axis, clamped to [0, 1] as FCGS clamps part k's own rows), and their symbols (in steps, int16).

The head is E084's MemoryHead (form "memory") with two more inputs: the candidate's stage gap gets a fourth value
(BANK_GAP: from an earlier part), the row's stage a fourth value (BANK_STAGE: a stage-0 row, whose candidates all
come from the bank). The new input columns start at 0, the rest as E084's M head of the same seed (the same head at
the start). The M head read with the scene's candidates (variant "MS", E084's checkpoint, no training) maps a bank
candidate to the gap 3 and a stage-0 row to stage 1 (the largest gap and the first stage it saw), as the hand probe
scripts/analysis/hand_probes/E084/e084_crosspart_probe.py did.

A bank is used for a part's stream only when it has at least `candidates` rows (always so in practice: the earlier
parts are whole 1M parts). Rows of part 0's stage 0 have no candidates (FM's bits). Every candidate's symbols and
position are known to the decoder before the row: the code path is E084's (FCGS's arithmetic coder with the longer
mixture), and decode_check codes and decodes a later part with the bank built from the decoded earlier parts.

    python -m gsclab.launch --exp E085 --name lmb0.0004/S_seed0 --module gsclab.fcgs_scene_memory \\
        --config <abs path>/configs/fcgs/e085.yaml --output outputs/E085/lmb0.0004/S_seed0 -- arm=S seed=0

Modes: train (arm S: the head on the training scenes with banks; the curve on part 1 of the first dev scenes with
more than one part; at the end every part of the 20 dev scenes), eval (a finished run's checkpoint on scenes, every
part, ideal bits and with `coded` the coder's bits; arm M reads E084's checkpoint and gives the variants M and MS in
one pass, arm S the variant S; FM's bits on the same rows always), decode_check.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import fcgs_bridge as fb
from . import fcgs_memory_train as T
from .fcgs_dict import STREAMS, _rows, _stream_tensors, channel_groups
from .fcgs_entropy import Grids, prepare
from .fcgs_memory import (EVAL_ROWS, STATS, MemoryHead, Positions, distance_features, group_bits, group_slices)
from .fcgs_train import parts_of, scene_id, splits
from .scene_store import SceneStore

BANK_GAP = 3               # gap index (stage gap - 1) of a candidate from an earlier part (0 .. 2: within the part)
BANK_STAGE = 3             # stage index of a stage-0 row with candidates (1 .. 3 -> 0 .. 2 as E084)
NORM_TOLERANCE = 1e-5      # the part's own positions put in its frame here vs prepare's norm_xyz
ROOT = Path(__file__).resolve().parents[2]
E084_OUT = ROOT / "outputs" / "E084" / "phase1" / "lmb0.0004"


# ---------------------------------------------------------------- positions of a part and the bank

def part_frame(model, p: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(world [n, 3] float64, lower [3], upper [3]) of a prepared part: its positions as G-PCC decodes them in
    prepare's row order (xyz_sorted through torch.manual_seed(1)'s permutation), and FCGS's normalize_xyz bounds
    (fp32 on the part's device, as FCGS computes them). Checks that the part's own positions put in the frame are
    prepare's norm_xyz."""
    xyz = p["xyz_sorted"]
    order = torch.randperm(xyz.shape[0], generator=torch.Generator().manual_seed(1))
    w = xyz[order.to(xyz.device)]
    mean, std = torch.mean(w, dim=0, keepdim=True), torch.std(w, dim=0, keepdim=True)
    lower, upper = mean - model.norm_radius * std, mean + model.norm_radius * std
    norm = torch.clamp((w - lower) / (upper - lower), 0, 1)
    gap = float((norm - p["norm_xyz"]).abs().max()) if len(w) else 0.0
    if gap > NORM_TOLERANCE:
        raise ValueError(f"the part's positions are not in prepare's order ({gap})")
    return (w.double().cpu().numpy(), lower[0].double().cpu().numpy(), upper[0].double().cpu().numpy())


def to_frame(world: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """World positions in a part's frame, clamped as FCGS clamps the part's rows (float64)."""
    return np.clip((world - lower) / (upper - lower), 0.0, 1.0)


class Bank:
    """One stream's rows of a scene's decoded parts: world positions (float64) and symbols in steps (int16), in
    the parts' order (each part's rows in prepare's order)."""

    def __init__(self):
        self.world: list[np.ndarray] = []
        self.steps: list[torch.Tensor] = []

    def __len__(self) -> int:
        return sum(len(w) for w in self.world)

    def add(self, world: np.ndarray, symbols: torch.Tensor, q: torch.Tensor):
        """A decoded part's rows of the stream: positions [m, 3] (prepare's order, the stream's rows) and symbols
        [m, C] (their values; q [C] the stream's steps)."""
        steps = torch.round(symbols.float().cpu() / q.float().cpu())
        if steps.numel() and steps.abs().max() > 32767:
            raise ValueError("symbols beyond int16 steps")
        self.world.append(np.asarray(world, dtype=np.float64))
        self.steps.append(steps.to(torch.int16))

    def view(self, lower: np.ndarray, upper: np.ndarray, workers: int = 4) -> "BankView":
        return BankView(to_frame(np.concatenate(self.world), lower, upper), torch.cat(self.steps), workers)


class BankView:
    """A bank in one part's frame: positions [N, 3] (float64), a KD-tree of them, the symbols in steps [N, C]."""

    def __init__(self, xyz: np.ndarray, steps: torch.Tensor, workers: int = 4):
        from scipy.spatial import cKDTree

        self.xyz, self.steps, self.workers = xyz, steps, workers
        self.tree = cKDTree(xyz)

    def __len__(self) -> int:
        return len(self.xyz)


def add_part(banks: dict, p: dict, world: np.ndarray, decoded: dict | None = None):
    """Every stream's rows of a coded (or decoded: `decoded` = {stream: symbols}) part into the scene's banks."""
    for s in STREAMS:
        sel = {"fea": p["mask_fea"], "feq": p["mask_feq"], "geo": None}[s]
        w = world if sel is None else world[sel.cpu().numpy()]
        _, x_all, q_all = _stream_tensors(p, s)
        x = x_all if decoded is None else decoded[s]
        q = torch.ones(x.shape[1]) if q_all is None else q_all[0]
        banks[s].add(w, x, q)


# ---------------------------------------------------------------- candidates

def scene_near(pos: Positions, rows: np.ndarray, k: int, view: BankView | None) -> dict:
    """Positions.near's fields for the k nearest of the part's earlier-stage rows and (if `view`) the bank's rows
    (ties: the part's first, then nearer index), plus "bank" bool [n, k] (candidate i is the bank's row). A row has
    candidates ("valid") if it has the part's (E084's rule) or the bank holds >= k rows. "gap" is 1 .. 3 within the
    part and BANK_GAP + 1 for the bank."""
    found = pos.near(rows, k)
    found["bank"] = np.zeros(found["i"].shape, dtype=bool)
    if view is None or len(view) < k:
        return found
    rows = np.asarray(rows, dtype=np.int64)
    d_b, i_b = view.tree.query(pos.xyz[rows], k=k, workers=view.workers)
    d_b, i_b = d_b.reshape(len(rows), k), i_b.reshape(len(rows), k)
    d2_w = np.where(found["valid"][:, None], found["d2"], np.inf)
    d2_all = np.concatenate([d2_w, d_b ** 2], 1)
    order = np.argsort(d2_all, axis=1, kind="stable")[:, :k]
    i_all = np.concatenate([found["i"], i_b], 1)
    gap_all = np.concatenate([found["gap"], np.full_like(found["gap"], BANK_GAP + 1)], 1)
    return {"i": np.take_along_axis(i_all, order, 1), "d2": np.take_along_axis(d2_all, order, 1),
            "valid": np.ones(len(rows), dtype=bool), "stage": found["stage"],
            "gap": np.take_along_axis(gap_all, order, 1), "bank": order >= k}


def scene_offsets(pos: Positions, rows: np.ndarray, found: dict, view: BankView | None) -> np.ndarray:
    """[n, k, 3] candidate position minus the row's, in the part's frame (zeros for rows without candidates)."""
    rows = np.asarray(rows, dtype=np.int64)
    i = np.where(found["i"] >= 0, found["i"], 0)
    bank = found["bank"]
    cand = pos.xyz[np.where(bank, 0, i)]
    if bank.any():
        cand[bank] = view.xyz[i[bank]]
    out = cand - pos.xyz[rows][:, None, :]
    out[~found["valid"]] = 0.0
    return out


def scene_features(symbols: torch.Tensor, q: torch.Tensor, found: dict, offsets: np.ndarray, device,
                   view: BankView | None, m_gaps: bool = False) -> dict:
    """gsclab.fcgs_memory.candidate_features for candidates that may come from the bank: the part's candidates read
    `symbols` (the stream's [rows, C] values), the bank's its steps x q. With `m_gaps` (E084's M head reading the
    scene's candidates), a bank candidate's gap index is E084's largest (2)."""
    i = np.where(found["i"] >= 0, found["i"], 0)
    bank = found["bank"]
    valid = torch.as_tensor(found["valid"], device=device)
    vals = symbols[torch.as_tensor(np.where(bank, 0, i), device=symbols.device)].to(device).float()
    if bank.any():
        b = torch.as_tensor(bank, device=device)
        vals[b] = (view.steps[torch.as_tensor(i[bank])].float() * q.float().cpu()).to(device)
    vals = torch.where(valid[:, None, None], vals, 0.0)
    d2 = torch.as_tensor(found["d2"], dtype=torch.float32, device=device)
    gap = found["gap"] - 1
    if m_gaps:
        gap = np.minimum(gap, 2)
    return {"values": vals, "steps": vals / q.to(device),
            **distance_features(d2, torch.as_tensor(offsets, dtype=torch.float32, device=device), valid),
            "gap": torch.as_tensor(gap, device=device), "valid": valid,
            "stage": torch.as_tensor(found["stage"], device=device)}


# ---------------------------------------------------------------- the head

def _widened(layer: nn.Linear, extra: int = 1) -> nn.Linear:
    """The layer with `extra` more input columns at the end, initialised at 0 (the outputs unchanged)."""
    out = nn.Linear(layer.in_features + extra, layer.out_features, device=layer.weight.device)
    with torch.no_grad():
        out.weight.zero_()
        out.weight[:, : layer.in_features] = layer.weight
        out.bias.copy_(layer.bias)
    return out


class SceneMemoryHead(MemoryHead):
    """E084's memory head (form "memory", near candidates, no content keys) with a fourth gap value (BANK_GAP) in
    the keys and a fourth stage value (BANK_STAGE) in the logit head's statistics; at the start the same head as
    E084's M of the same seed."""

    def __init__(self, stream: str, k: int, components: int, width: int, key_dim: int, heads: int, seed: int):
        super().__init__(stream, "memory", k=k, components=components, width=width, key_dim=key_dim, heads=heads,
                         seed=seed)
        self.key[0] = _widened(self.key[0])
        self.logit_head[0] = _widened(self.logit_head[0])

    def keys(self, feats: dict, j: int | None = None) -> torch.Tensor:
        n = feats["steps"].shape[0]
        gap = nn.functional.one_hot(feats["gap"].long(), 4).float()
        x = torch.cat([feats["steps"], feats["offsets"], feats["logd"][..., None], gap], -1)
        return self.key(x).view(n, self.k, self.heads, self.key_dim)

    def _forward(self, ys: list, feats: dict | None, q: torch.Tensor) -> list:
        out = []
        keys = self.keys(feats)
        valid = feats["valid"]
        st = feats["stage"].long()
        stage = nn.functional.one_hot(torch.where(st == 0, BANK_STAGE, (st - 1).clamp(0, 2)), 4).float()
        for j, cols in enumerate(self.groups):
            y = ys[j]
            c = len(cols)
            n = y.shape[0]
            sl = self.slices[j]
            qj = q[sl]
            w_all = self.attention(y, keys, feats["logd"])
            w, top = torch.topk(w_all, self.components, dim=1)
            w = w / w.sum(-1, keepdim=True)
            means = torch.gather(feats["values"][:, :, sl], 1, top[..., None].expand(n, self.components, c))
            ent = -(w_all * torch.log(w_all.clamp_min(1e-30))).sum(-1, keepdim=True)
            stats = torch.cat([ent, w_all.max(-1, keepdim=True).values, feats["log_d2_1"][:, None] / 10.0, stage],
                              -1)
            width = (nn.functional.softplus(self.width_head(y)[:, :c]) + 1e-3) * qj
            logit = self.logit_head(torch.cat([y, stats], -1))[:, :c]
            logit = torch.where(valid[:, None], logit, torch.full_like(logit, -1e9))
            out.append((means, width, logit, torch.log(w.clamp_min(1e-30))))
        return out


assert STATS == 6, "SceneMemoryHead's statistics follow E084's (entropy, max weight, log d2, 3 stages)"


def scene_heads(seed: int, cfg: dict) -> dict:
    return {s: SceneMemoryHead(s, k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
                               key_dim=cfg["key_dim"], heads=cfg["heads"], seed=seed * 1000 + 17 * i).cuda()
            for i, s in enumerate(STREAMS)}


# ---------------------------------------------------------------- the training buffer

@torch.no_grad()
def scene_banks(model, xyz, fea, upto: int) -> dict:
    """The banks of a scene's parts 0 .. upto-1 (each prepared in turn; only the CPU's banks stay)."""
    banks = {s: Bank() for s in STREAMS}
    for j in range(upto):
        rows = slice(j * fb.STEP, (j + 1) * fb.STEP)
        p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
        world, _, _ = part_frame(model, p)
        add_part(banks, p, world)
        del p
        torch.cuda.empty_cache()
    return banks


@torch.no_grad()
def kept_part_scene(model, xyz, fea, part: int, keep: float, generator: torch.Generator, k: int) -> dict:
    """gsclab.fcgs_memory_train.kept_part for arm S: a random share `keep` of the part's coded rows per stream with
    their candidates among the part's earlier-stage rows and the scene's earlier parts (the banks of parts
    0 .. part-1). The candidates' store: the part's rows of stages 0-2, then the bank rows some kept row reads
    (symbols in steps int16, positions in the part's frame float32); "rxyz" the kept rows' own positions."""
    banks = scene_banks(model, xyz, fea, part)
    rows = slice(part * fb.STEP, (part + 1) * fb.STEP)
    p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
    _, lower, upper = part_frame(model, p)
    out = {"gaussians": 0}
    for s in STREAMS:
        grids = Grids(model, p, s)
        n = grids.n
        idx = torch.randperm(n, generator=generator)[: int(round(keep * n))]
        idx_dev = idx.to(grids.xyz.device)
        r = _rows(p, s, grids, idx_dev, grids.context(idx_dev))
        _, x_all, q_all = _stream_tensors(p, s)
        q = torch.ones(x_all.shape[1]) if q_all is None else q_all[0].float().cpu()
        d = {"ctx": r["ctx"].cpu(), "hyper": r["hyper"].cpu(), "x": r["x"].float().cpu(), "q": q}
        view = banks[s].view(lower, upper) if len(banks[s]) >= k else None
        found = scene_near(Positions(grids.xyz, grids.cum), idx.numpy(), k, view)
        cand_rows = T.candidate_rows(grids.cum)
        store_i = found["i"].copy()
        bank = found["bank"]
        b_steps = torch.zeros(0, x_all.shape[1], dtype=torch.int16)
        b_xyz = torch.zeros(0, 3)
        if bank.any():
            uniq, inv = np.unique(found["i"][bank], return_inverse=True)
            store_i[bank] = cand_rows + inv
            b_steps = view.steps[torch.as_tensor(uniq)]
            b_xyz = torch.as_tensor(view.xyz[uniq], dtype=torch.float32)
        own = torch.round(x_all[:cand_rows].float().cpu() / q).to(torch.int16)
        d.update(symbols=torch.cat([own, b_steps]), cxyz=torch.cat([grids.xyz[:cand_rows].float().cpu(), b_xyz]),
                 rxyz=grids.xyz[idx_dev].float().cpu(), cand=torch.from_numpy(store_i.astype(np.int32)),
                 d2=torch.from_numpy(np.where(np.isfinite(found["d2"]), found["d2"], 0.0).astype(np.float32)),
                 valid=torch.from_numpy(found["valid"]), stage=torch.from_numpy(found["stage"].astype(np.int8)),
                 gap=torch.from_numpy(found["gap"].astype(np.int8)),
                 from_bank=torch.from_numpy(bank.mean(1).astype(np.float32)))
        out[s] = d
        del grids, r
    out["gaussians"] = int(round(keep * p["n"]))
    out["part"] = part
    del p, banks
    return out


def gather_scene(d: dict, sel: torch.Tensor) -> dict:
    """gsclab.fcgs_memory_train.gather for kept_part_scene's store (the rows' own positions in "rxyz")."""
    out = {k: d[k][sel] for k in ("ctx", "hyper", "x")}
    ci = d["cand"][sel].long()
    ci0 = ci.clamp_min(0)
    valid = d["valid"][sel]
    diff = d["cxyz"][ci0] - d["rxyz"][sel][:, None, :]
    csteps = torch.where(valid[:, None, None], d["symbols"][ci0], torch.zeros((), dtype=d["symbols"].dtype))
    out.update(csteps=csteps, **distance_features(d["d2"][sel], diff, valid),
               gap=(d["gap"][sel].long() - 1), valid=valid, stage=d["stage"][sel].long())
    return out


class SceneBuffer(T.MemoryBuffer):
    """E084's buffer (the same scenes, parts and rows for the same seed) with kept_part_scene's parts."""

    def refresh(self, model, extras: dict):
        ply, xyz, fea, part = self._get(self.loaded)
        new = kept_part_scene(model, xyz, fea, part, self.keep, self.generator, self.k)
        torch.cuda.empty_cache()
        with self.lock:
            self.parts.append(new)
            if len(self.parts) > self.size:
                self.parts.pop(0)

    def batch(self, gaussians: int, generator: torch.Generator) -> tuple[dict, int]:
        with self.lock:
            total = sum(p["gaussians"] for p in self.parts)
            out = {}
            for s in STREAMS:
                pieces = []
                for p in self.parts:
                    n = p[s]["x"].shape[0]
                    take = int(round(gaussians * n / total))
                    if take and n:
                        pieces.append(gather_scene(p[s], torch.randint(n, (take,), generator=generator)))
                out[s] = {k: torch.cat([pc[k] for pc in pieces]) for k in pieces[0]}
                out[s]["q"] = self.parts[0][s]["q"]
        return out, gaussians

    def bank_share(self) -> dict:
        """Per stream, the buffer's share of candidates from earlier parts (the kept rows' mean)."""
        with self.lock:
            return {s: float(torch.cat([p[s]["from_bank"] for p in self.parts]).mean()) for s in STREAMS}


# ---------------------------------------------------------------- evaluation of whole scenes

def _variant_features(kind: str, x_all, q, pos: Positions, rows_np: np.ndarray, cfg: dict, view, part_key: str,
                      g: int, i: int, s: str, device):
    """(found, features) of a piece's rows for one variant: "within" (E084's M: gsclab.fcgs_memory_train.find and
    candidate_features), "scene" (S's) or "scene_m" (the scene's candidates read by E084's M head)."""
    if kind == "within":
        found = T.find(pos, rows_np, "M", cfg["candidates"], None)
        return found, T.candidate_features(x_all, q, found, pos.offsets(rows_np, found), device, None)
    found = scene_near(pos, rows_np, cfg["candidates"], view)
    return found, scene_features(x_all, q, found, scene_offsets(pos, rows_np, found, view), device, view,
                                 m_gaps=(kind == "scene_m"))


@torch.no_grad()
def stream_bits_scene(model, extra, variants: dict, p: dict, s: str, cfg: dict, view: BankView | None,
                      part_key: str, coded: bool) -> dict:
    """Per stream of one part (its stream_view) and stage: FM's ideal bits and each variant's {name: (head, kind)}
    (ideal; with `coded`, the coder's bits), the rows, and the share of candidates from the bank (scene kinds)."""
    grids = Grids(model, p, s)
    pos = Positions(grids.xyz, grids.cum)
    _, x_all, _ = _stream_tensors(p, s)
    stages = []
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        acc = {"fm": torch.zeros((), dtype=torch.float64, device=x_all.device)}
        acc.update({v: torch.zeros_like(acc["fm"]) for v in variants})
        coded_bits = {v: 0 for v in variants}
        share = {v: 0.0 for v in variants}
        search = {v: 0.0 for v in variants}          # seconds finding the candidates and making their features
        if hi > lo:
            built = grids.build(g) if g > 0 else None
            for i in range(lo, hi, cfg["eval_chunk"]):
                idx = torch.arange(i, min(i + cfg["eval_chunk"], hi), device=grids.xyz.device)
                ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                       else grids.xyz.new_zeros(len(idx), 12 * grids.width))
                r = _rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
                rows_np = idx.cpu().numpy()
                q = r["q"][0]
                comps, ys = T.base_components(model, extra, s, r)
                for j, sl in enumerate(group_slices(s)):
                    sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                    acc["fm"] += group_bits(r["x"][:, sl], r["q"][:, sl], sub, None).double().sum()
                for v, (head, kind) in variants.items():
                    t0 = time.perf_counter()
                    found, feats = _variant_features(kind, x_all, q, pos, rows_np, cfg, view, part_key, g, i, s,
                                                     x_all.device)
                    search[v] += time.perf_counter() - t0
                    if "bank" in found:
                        share[v] += float(found["bank"].mean(1).sum())
                    mem = head(ys, feats, q)
                    for j, sl in enumerate(group_slices(s)):
                        sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                        acc[v] += group_bits(r["x"][:, sl], r["q"][:, sl], sub, mem[j]).double().sum()
                        if coded:
                            coded_bits[v] += T.code_group(r["x"][:, sl], r["q"][:, sl], sub, mem[j], s, g, i, j)
                    del feats, mem
                del ctx, r, comps, ys
            del built
        rec = {"rows": hi - lo, **{k: t.item() for k, t in acc.items()}}
        rec.update({f"{v}_bank": share[v] for v in variants if variants[v][1] != "within"})
        rec.update({f"{v}_search_s": round(search[v], 3) for v in variants})
        if coded:
            rec.update({f"{v}_coded": coded_bits[v] for v in variants})
        stages.append(rec)
    return {"stages": stages, "rows": grids.n, "bank_rows": 0 if view is None else len(view)}


@torch.no_grad()
def scene_bits(model, extras: dict, variants: dict, ply: Path, cfg: dict, parts: list[int] | None = None,
               coded: bool = False, peaks: bool = False) -> dict:
    """{part index: per stream stream_bits_scene, "gaussians" (and "peak_gib")} for a scene's parts (all, or the
    indices `parts`; every earlier part is prepared for the banks either way). The banks hold the coded symbols:
    the decoder's equal them (decode_check)."""
    xyz, fea, count = parts_of(ply, device="cpu")
    want = list(range(count)) if parts is None else [k for k in parts if k < count]
    banks = {s: Bank() for s in STREAMS}
    out = {}
    for k in range(max(want) + 1 if want else 0):
        rows = slice(k * fb.STEP, (k + 1) * fb.STEP)
        if peaks:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
        world, lower, upper = part_frame(model, p)
        whole = T.parked(p)
        del p
        torch.cuda.empty_cache()
        if k in want:
            rec = {"gaussians": whole["n"]}
            for s in STREAMS:
                view = banks[s].view(lower, upper) if len(banks[s]) >= cfg["candidates"] else None
                rec[s] = stream_bits_scene(model, extras[s], {v: (heads[s], kind) for v, (heads, kind)
                                                              in variants.items()},
                                           T.stream_view(whole, s), s, cfg, view, f"{scene_id(ply)}/{k}", coded)
                del view
                torch.cuda.empty_cache()
            if peaks:
                rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            rec["seconds"] = round(time.time() - t0, 1)
            out[k] = rec
        if k < max(want):
            add_part(banks, whole, world)
        del whole
        torch.cuda.empty_cache()
    del xyz, fea, banks
    return out


def totals(parts: dict, keys: list[str]) -> dict:
    """Per stream, each key's bits summed over the parts and stages."""
    return {s: {key: sum(st[key] for rec in parts.values() for st in rec[s]["stages"]) for key in keys}
            for s in STREAMS}


def gaussians_in(ply: Path) -> int:
    """The PLY header's vertex count (without reading the body)."""
    with open(ply, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.startswith(b"end_header"):
                break
    raise ValueError(f"{ply}: no vertex count in the header")


def multi_part(scenes: list[Path], count: int) -> list[Path]:
    """The first `count` scenes with more than one part (the training curve's scenes: their part 1)."""
    return [ply for ply in scenes if gaussians_in(ply) > fb.STEP][:count]


# ---------------------------------------------------------------- training (arm S)

def train_scene(cfg: dict, model, extras: dict, heads: dict, scenes: dict, out: Path, chunk: int) -> int:
    """gsclab.fcgs_memory_train.train with SceneBuffer's parts; the curve on part 1 of the first `dev_scenes` dev
    scenes with more than one part (its bank: part 0). Everything it puts on the GPU is gone when it returns."""
    seed = int(cfg["seed"])
    trainable = [p for h in heads.values() for p in h.parameters()]
    optimiser = torch.optim.Adam(trainable, lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg["steps"], eta_min=cfg["lr"] * 0.01)
    resume = T.Resume(out, cfg, cfg.get("resume_every", T.RESUME_EVERY))      # off by default: T.RESUME_EVERY
    start, before = resume.restore(resume.begin(), heads, optimiser, schedule)
    metrics = (out / "metrics.jsonl").open("a")

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    buffer = SceneBuffer(scenes["train"], cfg["buffer_parts"], T.resume_seed(seed, start), cfg["keep"], "M",
                         cfg["candidates"])
    generator = torch.Generator().manual_seed(T.resume_seed(seed, start))
    curve = multi_part(scenes["dev"], cfg["dev_scenes"])
    while len(buffer.parts) < cfg["buffer_parts"]:
        buffer.refresh(model, extras)
    buffer.start(cfg["batch"], generator, pin=True)
    t0 = time.time() - before
    for step in range(start, cfg["steps"] + 1):
        if step % cfg["refresh_every"] == 0:
            buffer.refresh(model, extras)
        rows, gaussians = buffer.next()
        optimiser.zero_grad(set_to_none=True)
        sums = torch.zeros(2, len(STREAMS), dtype=torch.float64, device="cuda")
        for si, s in enumerate(STREAMS):
            rb = rows[s]
            n = rb["x"].shape[0]
            if n == 0:
                continue
            r_all = T.rows_of(rb, slice(0, n), "cuda")
            comps_all, ys_all = T.base_components(model, extras[s], s, r_all)
            for a in range(0, n, chunk):
                sl = slice(a, min(a + chunk, n))
                r = {k: v[sl] for k, v in r_all.items()}
                fm_part = ([tuple(t[sl] for t in c) for c in comps_all], [y[sl] for y in ys_all])
                f = T.feats_of(rb, sl, "cuda")
                b = T.rows_bits(model, extras[s], heads[s], s, r, f, base=fm_part).sum() / gaussians
                b.backward()
                sums[0, si] += b.detach().double() * gaussians
                if step % cfg["log_every"] == 0:
                    with torch.no_grad():
                        sums[1, si] += T.rows_bits(model, extras[s], heads[s], s, r, None, memory=False,
                                                   base=fm_part).double().sum()
            del r_all, comps_all, ys_all
        step_sums = sums.cpu()
        if not torch.isfinite(step_sums[0]).all():
            raise FloatingPointError(f"step {step}: non-finite bits {step_sums[0].tolist()}")
        bits = {s: float(step_sums[0, si]) for si, s in enumerate(STREAMS)}
        fm_bits = {s: float(step_sums[1, si]) for si, s in enumerate(STREAMS)}
        torch.nn.utils.clip_grad_norm_(trainable, cfg["clip"], error_if_nonfinite=True)
        optimiser.step()
        schedule.step()
        if step % cfg["log_every"] == 0:
            record = {"iteration": step, "bits_per_gaussian": sum(bits.values()) / gaussians,
                      "fm_bits_per_gaussian": sum(fm_bits.values()) / gaussians, "lr": schedule.get_last_lr()[0],
                      "seconds": round(time.time() - t0),
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
            record.update({f"bits_{s}": bits[s] / gaussians for s in STREAMS})
            record.update({f"saving_{s}": 100.0 * (1 - bits[s] / fm_bits[s]) for s in STREAMS if fm_bits[s] > 0})
            record.update({f"bank_share_{s}": v for s, v in buffer.bank_share().items()})
            log(record)
        if step % cfg["dev_every"] == 0 or step == cfg["steps"]:
            ideal = fm = 0.0
            for ply in curve:
                t = totals(scene_bits(model, extras, {"S": (heads, "scene")}, ply, cfg, parts=[1]), ["S", "fm"])
                ideal += sum(t[s]["S"] for s in STREAMS)
                fm += sum(t[s]["fm"] for s in STREAMS)
            log({"iteration": step, "test_dev_bits": ideal, "test_dev_fm_bits": fm,
                 "test_dev_saving": 100.0 * (1 - ideal / fm)})
        resume.save(step, heads, optimiser, schedule, round(time.time() - t0))
    seconds = round(time.time() - t0)
    torch.save({"heads": {s: h.state_dict() for s, h in heads.items()}, "cfg": cfg, "train_seconds": seconds},
               out / "checkpoint.pt")
    resume.done()
    buffer.close()
    metrics.close()
    for prm in trainable:
        prm.grad = None
    return seconds


# ---------------------------------------------------------------- the decoder's view

def _lazy_scene_features(symbols, q, found: dict, offsets, device, view):
    def make(a: int, b: int) -> dict:
        return scene_features(symbols, q, {k: v[a:b] for k, v in found.items()}, offsets[a:b], device, view)
    return make


@torch.no_grad()
def decode_part(model, extras: dict, heads: dict, p: dict, cfg: dict, views: dict) -> tuple[dict, dict]:
    """gsclab.fcgs_memory_train.decode_check for one part with S's candidates: views = {stream: (the encoder's
    bank view, the decoder's) or None}, the decoder's built from its own decoded symbols of the earlier parts. Per
    stream the checks and bytes, and the decoded symbols {stream: [rows, C]} (the decoder's next bank)."""
    import tempfile

    from model.encodings_cuda import decoder_gaussian_mixed_chunk, encoder_gaussian_mixed_chunk

    from .fcgs_dict import CODER_CHUNK, _decode_fea_colours

    dec = dict(p)
    dec["lat_q"], dec["fe_q"], dec["geo_q"] = (torch.zeros_like(p[k]) for k in ("lat_q", "fe_q", "geo_q"))
    dec["fe_final"] = torch.zeros_like(p["fe_final"])
    feq_rows = p["mask_feq"].nonzero()[:, 0]
    out, decoded = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        for s in STREAMS:
            hyper, x, q = _stream_tensors(p, s)
            q = torch.ones_like(x) if q is None else q
            xdec = torch.zeros_like(x)
            dec[{"fea": "lat_q", "feq": "fe_q", "geo": "geo_q"}[s]] = xdec
            enc_grids, dec_grids = Grids(model, p, s), Grids(model, dec, s)
            pos = Positions(enc_grids.xyz, enc_grids.cum)
            pair = views.get(s)
            view_enc, view_dec = pair if pair is not None else (None, None)
            bank_equal = pair is None or bool(np.array_equal(view_enc.xyz, view_dec.xyz))
            groups = channel_groups(s)
            written, ctx_equal, feats_equal, n_files = 0, True, True, 0
            for g in range(4):
                lo, hi = enc_grids.cum[g], enc_grids.cum[g + 1]
                if hi <= lo:
                    continue
                built = (enc_grids.build(g), dec_grids.build(g)) if g > 0 else (None, None)
                for i in range(lo, hi, cfg["eval_chunk"]):
                    rows = torch.arange(i, min(i + cfg["eval_chunk"], hi), device=x.device)
                    ctx = []
                    for grids, b in zip((enc_grids, dec_grids), built):
                        part = grids.read(b, grids.xyz[rows]) if b is not None else \
                            grids.xyz.new_zeros(len(rows), 12 * grids.width)
                        ctx.append(torch.cat([part, grids.freq[rows]], -1))
                    ctx_equal &= torch.equal(ctx[0], ctx[1])
                    rows_np = rows.cpu().numpy()
                    found = scene_near(pos, rows_np, cfg["candidates"], view_enc)
                    offsets = scene_offsets(pos, rows_np, found, view_enc)
                    feats = [_lazy_scene_features(v, q[0], found, offsets, x.device, vw)
                             for v, vw in ((x, view_enc), (xdec, view_dec))]
                    for a in range(0, len(rows), EVAL_ROWS):
                        f0, f1 = (f(a, min(a + EVAL_ROWS, len(rows))) for f in feats)
                        feats_equal &= all(torch.equal(f0[k], f1[k]) for k in f0)
                        del f0, f1
                    for j, cols in enumerate(groups):
                        cols_t = torch.tensor(cols, device=x.device)
                        views_r = ({"ctx": ctx[0], "hyper": hyper[rows], "x": x[rows], "q": q[rows]},
                                   {"ctx": ctx[1], "hyper": hyper[rows], "x": xdec[rows], "q": q[rows]})
                        lists = []
                        for r, f in zip(views_r, feats):
                            comps, ys = T.base_components(model, extras[s], s, r)
                            mem = heads[s](ys, f, r["q"][0])[j]
                            sub = [(m[:, cols_t], sc[:, cols_t], lg[:, cols_t]) for m, sc, lg in comps]
                            lists.append(T.mixture_lists(sub, mem))
                        name = str(Path(folder) / f"{s}_{g}_{i}_{j}.b")
                        qc = q[rows][:, cols_t].contiguous().view(-1)
                        written += encoder_gaussian_mixed_chunk(x=x[rows][:, cols_t].contiguous().view(-1),
                                                                mean_list=lists[0][0], scale_list=lists[0][1],
                                                                prob_list=lists[0][2], Q=qc, file_name=name,
                                                                chunk_size=CODER_CHUNK)
                        values = decoder_gaussian_mixed_chunk(mean_list=lists[1][0], scale_list=lists[1][1],
                                                              prob_list=lists[1][2], Q=qc, file_name=name,
                                                              chunk_size=CODER_CHUNK)
                        xdec[rows[:, None], cols_t[None, :]] = values.view(len(rows), len(cols))
                        n_files += 1
                    if s == "feq":
                        dec["fe_final"][feq_rows[rows]] = xdec[rows]
                del built
            if s == "fea":
                dec["fe_final"][p["mask_fea"]] = _decode_fea_colours(model, xdec)
            elif s == "feq":
                dec["fe_final"][p["mask_feq"]] = xdec
            out[s] = {"symbols_equal": bool(torch.equal(xdec, x)), "context_equal": bool(ctx_equal),
                      "memory_equal": bool(feats_equal), "bank_positions_equal": bank_equal,
                      "bytes": written / 8, "files": n_files}
            decoded[s] = xdec
    out["colours_equal"] = bool(torch.equal(dec["fe_final"], p["fe_final"]))
    return out, decoded


@torch.no_grad()
def decode_check_scene(model, extras: dict, heads: dict, ply: Path, cfg: dict, parts: int = 2,
                       rows_cap: int | None = None) -> dict:
    """Code and decode a scene's first `parts` parts in order (each part's first `rows_cap` rows only, if given:
    the trial's small check), the decoder's banks from its own decoded symbols."""
    xyz, fea, count = parts_of(ply, device="cpu")
    banks = {"enc": {s: Bank() for s in STREAMS}, "dec": {s: Bank() for s in STREAMS}}
    out = {}
    for k in range(min(parts, count)):
        lo = k * fb.STEP
        hi = min((k + 1) * fb.STEP, xyz.shape[0]) if rows_cap is None else min(lo + rows_cap, xyz.shape[0])
        p = prepare(model, xyz[lo:hi].cuda(), fea[lo:hi].cuda())
        world, lower, upper = part_frame(model, p)
        views = {s: (banks["enc"][s].view(lower, upper), banks["dec"][s].view(lower, upper))
                 for s in STREAMS if len(banks["enc"][s]) >= cfg["candidates"]}
        out[k], decoded = decode_part(model, extras, heads, p, cfg, views)
        add_part(banks["enc"], p, world)
        add_part(banks["dec"], p, world, {s: v.cpu() for s, v in decoded.items()})
        del p, views, decoded
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- one run

def loaded_heads(cfg: dict) -> tuple:
    """(model, extras, variants) of a finished run: arm S (this experiment's checkpoint; variant S) or arm M
    (E084's checkpoint; variants M: its own candidates, MS: the scene's), frozen."""
    seed = int(cfg["seed"])
    model, extras = T.base(seed)
    if cfg["arm"] == "S":
        heads = scene_heads(seed, cfg)
        variants = {"S": (heads, "scene")}
    elif cfg["arm"] == "M":
        heads = T.heads_of("M", seed, cfg)
        variants = {"M": (heads, "within"), "MS": (heads, "scene_m")}
    else:
        raise ValueError(cfg["arm"])
    state = torch.load(cfg["checkpoint"], map_location="cuda", weights_only=False)
    for s, h in heads.items():
        h.load_state_dict(state["heads"][s])
        h.eval()
        for prm in h.parameters():
            prm.requires_grad_(False)
    return model, extras, variants


def scenes_of(name: str) -> list[Path]:
    if name in ("dev", "train"):
        return splits()[name]
    from .dl3dv_gs_heldout_more import plys
    return plys(name)


def run(cfg: dict) -> dict:
    """mode=train: arm S's head trained; at the end every part of the dev scenes (ideal bits, variant S)."""
    if cfg["arm"] != "S":
        raise ValueError("only arm S trains here (arm M is E084's)")
    seed, out = int(cfg["seed"]), Path(cfg["data.model_path"])
    torch.manual_seed(seed)
    model, extras = T.base(seed)
    heads = scene_heads(seed, cfg)
    scenes = splits()
    info = {"arm": "S", "lam": 0.0004, "seed": seed,
            "head_parameters": {s: sum(p.numel() for p in h.parameters()) for s, h in heads.items()}}
    state = T.finished(out, cfg)
    if state is None:
        info["train_seconds"] = train_scene(cfg, model, extras, heads, scenes, out, cfg["train_chunk"])
    else:
        for s, h in heads.items():
            h.load_state_dict(state["heads"][s])
        info.update(resumed=True, train_seconds=state["train_seconds"])
        del state
    for h in heads.values():
        h.eval()
    torch.cuda.empty_cache()
    if cfg["final_eval"]:
        info["dev"] = {scene_id(ply): scene_bits(model, extras, {"S": (heads, "scene")}, ply, cfg, peaks=True)
                       for ply in scenes["dev"]}
    return info


def evaluate_run(cfg: dict) -> dict:
    """mode=eval: a finished run's variants on the scenes `scenes` (dev or a held-out set), every part; with
    `coded`, the coder's bits too."""
    model, extras, variants = loaded_heads(cfg)
    coded = bool(cfg.get("coded", False))
    result = {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "checkpoint": cfg["checkpoint"],
              "scenes_name": cfg["scenes"], "coded": coded, "scenes": {}}
    scenes = scenes_of(cfg["scenes"])
    if cfg.get("multi_part_only"):                 # the trial's: scenes whose later parts read a bank
        scenes = [ply for ply in scenes if gaussians_in(ply) > fb.STEP]
    if cfg.get("max_scenes"):
        scenes = scenes[: int(cfg["max_scenes"])]
    missing = [str(ply) for ply in scenes if not ply.exists()]
    assert not missing, f"missing scenes {missing[:3]}"
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]])
    for ply in scenes:
        if not store.has(ply):
            store.keep(ply, scene_bits(model, extras, variants, ply, cfg, coded=coded, peaks=True))
    result["scenes"] = store.records_of(scenes)
    result["scenes_kept_from_earlier_attempts"] = store.reused
    return result


def decode_checks(cfg: dict) -> dict:
    """mode=decode_check: arm S's head; the first `decode_scenes` dev scenes with more than one part, their first
    two parts coded and decoded in order (`decode_rows`: each part's first rows only, the trial's small check)."""
    model, extras, variants = loaded_heads(cfg)
    heads = variants["S"][0]
    cap = cfg.get("decode_rows")
    out = {}
    for ply in multi_part(splits()["dev"], int(cfg.get("decode_scenes", 1))):
        out[scene_id(ply)] = decode_check_scene(model, extras, heads, ply, cfg, 2, None if cap is None else int(cap))
    ok = all(v[s][key] for parts in out.values() for v in parts.values() for s in STREAMS
             for key in ("symbols_equal", "context_equal", "memory_equal", "bank_positions_equal")) and \
        all(v["colours_equal"] for parts in out.values() for v in parts.values())
    return {"arm": "S", "seed": int(cfg["seed"]), "all_equal": ok, "rows": cap, "dev": out}


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues)."""
    import os

    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = T.load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    mode = cfg.get("mode", "train")
    info = {"train": run, "eval": evaluate_run, "decode_check": decode_checks}[mode](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
