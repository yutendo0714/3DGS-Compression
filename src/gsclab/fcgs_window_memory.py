"""The decoder's whole window as the memory's candidates (E084's hand probes 3 and 5; a note is written before any run
that reads this module).

E084's memory (gsclab.fcgs_memory, arm M) gives a row of stage g >= 1 of a part the 64 nearest rows (3D, the part's
normalised positions) of the part's stages 0 .. g-1. E085's scene memory (gsclab.fcgs_scene_memory, arm S) adds the
stream's rows of the scene's earlier parts (the bank). The decoder decodes a stage's pieces of 2,048 rows in order, so
a piece can also read the rows of its own stage decoded before it. Here each stage is cut into `sub_stages`
sub-stages at piece boundaries, and a row's candidates are the 64 nearest of

  within  the part's rows before the row's sub-stage (the earlier stages and the earlier sub-stages of its own);
  bank    (arm W; not arm Q) the stream's rows of the scene's earlier parts (E085's bank: positions as G-PCC decodes
          them, put in the part's frame; symbols in steps).

Rows of the first sub-stage of a part's stage 0 have no candidates within the part (part 0's have none at all: FM's
bits). FCGS's spatial context is unchanged (it reads the earlier stages only).

The head (WindowMemoryHead) is E085's SceneMemoryHead (E084's MemoryHead with a fourth gap value, the bank, and a
fourth stage value, a stage-0 row with candidates) with a fifth gap value, OWN_GAP: a candidate of the row's own
stage. The new input columns start at 0, the rest as E084's M head of the same seed, so that at the start W's and Q's
heads are M's and S's. E084's M head reads the window's candidates as the hand probes did (kind "window_m"): a
candidate of the row's own stage the gap 1, a bank candidate the gap 3, a stage-0 row the stage 1.

Every candidate's position and symbols are known to the decoder before the row's sub-stage, so the codec is E084's
(FCGS's arithmetic coder with the longer mixture) and, with a posterior plan (E086's gsclab.fcgs_posterior: the
weights over the head's components updated block by block from the row's decoded symbols), E086's group files.
decode_check codes and decodes a scene's first parts in order, the decoder's banks and candidates from its own
decoded symbols.

Modes: train (arm W or Q), eval (variants of finished runs on dev or a held-out set, every part: this run's, and the
references given, E084's M and E085's S of the same seed; ideal bits, with `coded` the coder's bits, and with a
posterior plan each variant also under the posterior, named <variant>P), decode_check (arm W or Q).
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import fcgs_bridge as fb
from . import fcgs_memory_train as T
from . import fcgs_posterior as PO
from . import fcgs_scene_memory as SM
from .fcgs_dict import CODER_CHUNK, STREAMS, _decode_fea_colours, _rows, _stream_tensors, channel_groups
from .fcgs_entropy import Grids, prepare
from .fcgs_memory import EVAL_ROWS, NEAR, Positions, candidate_features, group_bits, group_slices
from .fcgs_train import parts_of, scene_id, splits
from .scene_store import SceneStore

OWN_GAP = 4                # gap index of a candidate of the row's own stage (0 .. 2: earlier stages, 3: the bank)
GAPS = 5
ARMS = {"W": True, "Q": False}            # arm -> whether its candidates include the bank
KINDS = ("within", "scene", "scene_m", "window", "window_nobank", "window_m")


# ---------------------------------------------------------------- candidates

def sub_stage_starts(cum: list[int], sub: int, chunk: int) -> np.ndarray:
    """The first rows of the sub-stages: each stage [cum[g], cum[g+1]) cut at cum[g] + floor(floor((cum[g+1] -
    cum[g]) * s / sub) / chunk) * chunk for s = 0 .. sub-1 (boundaries of the decoder's pieces of `chunk` rows);
    repeated starts (stages shorter than sub pieces, empty stages) once."""
    starts = []
    for g in range(4):
        lo, hi = int(cum[g]), int(cum[g + 1])
        starts += [lo + ((hi - lo) * s // sub) // chunk * chunk for s in range(sub)]
    return np.unique(np.asarray(starts, dtype=np.int64))


class WindowPositions(Positions):
    """Positions whose candidates are the part's rows before the row's sub-stage (sub_stage_starts). near's fields
    are Positions.near's: "stage" the row's stage (0 .. 3; a stage-0 row may have candidates), "gap" the row's stage
    minus the candidate's (1 .. 3), OWN_GAP + 1 for a candidate of the row's own stage (1 for rows without)."""

    def __init__(self, xyz, cum: list[int], sub: int, chunk: int, workers: int = 4):
        super().__init__(xyz, cum, workers)
        self.starts = sub_stage_starts(self.cum, sub, chunk)
        self.subtrees = {}

    def sub_stages(self, rows: np.ndarray) -> np.ndarray:
        return np.searchsorted(self.starts, np.asarray(rows, dtype=np.int64), side="right") - 1

    def subtree(self, u: int):
        from scipy.spatial import cKDTree

        if u not in self.subtrees:
            self.subtrees[u] = cKDTree(self.xyz[: self.starts[u]])
        return self.subtrees[u]

    def near(self, rows: np.ndarray, k: int = NEAR) -> dict:
        rows = np.asarray(rows, dtype=np.int64)
        n = rows.shape[0]
        st = self.stages(rows)
        u = self.sub_stages(rows)
        out = {"i": np.full((n, k), -1, dtype=np.int64), "d2": np.zeros((n, k)), "valid": np.zeros(n, dtype=bool),
               "stage": st}
        for uu in np.unique(u):
            if self.starts[uu] < k:
                continue
            sel = np.nonzero(u == uu)[0]
            d, i = self.subtree(int(uu)).query(self.xyz[rows[sel]], k=k, workers=self.workers)
            out["i"][sel], out["d2"][sel], out["valid"][sel] = i, d ** 2, True
        cand = self.stages(np.where(out["i"] >= 0, out["i"], 0))
        gap = st[:, None] - cand
        out["gap"] = np.where(out["valid"][:, None], np.where(gap == 0, OWN_GAP + 1, gap), 1)
        return out

    def random(self, rows, generator, k: int = NEAR):
        raise NotImplementedError("the window has near candidates only")


def window_features(symbols: torch.Tensor, q: torch.Tensor, found: dict, offsets: np.ndarray, device,
                    view: "SM.BankView | None", m_view: bool = False) -> dict:
    """gsclab.fcgs_scene_memory.scene_features for the window's candidates (scene_near over WindowPositions): gap
    indices 0 .. 2 (earlier stages), SM.BANK_GAP (the bank), OWN_GAP (the row's own stage). With `m_view` (E084's M
    head reading the window, as the hand probes did): a candidate of the row's own stage reads the gap 1 (index 0),
    a bank candidate the gap 3 (index 2)."""
    if m_view:
        found = dict(found)
        found["gap"] = np.where(found["gap"] == OWN_GAP + 1, 1, found["gap"])
    return SM.scene_features(symbols, q, found, offsets, device, view, m_gaps=m_view)


def lazy_window_features(symbols, q, found: dict, offsets, device, view):
    def make(a: int, b: int) -> dict:
        return window_features(symbols, q, {key: v[a:b] for key, v in found.items()}, offsets[a:b], device, view)
    return make


def kind_features(kind: str, symbols: torch.Tensor, q: torch.Tensor, pos: Positions, wpos: WindowPositions,
                  rows: np.ndarray, k: int, view, device) -> tuple[dict, dict]:
    """(found, features) of rows for a variant's kind: "within" (E084's M), "scene" (E085's S), "scene_m" (E085's
    MS: the scene's candidates read by M's head), "window" (W), "window_nobank" (Q), "window_m" (the window read by
    M's head). `view` the stream's bank in the part's frame or None (part 0)."""
    if kind == "within":
        found = T.find(pos, rows, "M", k, None)
        return found, candidate_features(symbols, q, found, pos.offsets(rows, found), device, None)
    if kind in ("scene", "scene_m"):
        found = SM.scene_near(pos, rows, k, view)
        return found, SM.scene_features(symbols, q, found, SM.scene_offsets(pos, rows, found, view), device, view,
                                        m_gaps=(kind == "scene_m"))
    if kind not in ("window", "window_nobank", "window_m"):
        raise ValueError(kind)
    v = None if kind == "window_nobank" else view
    found = SM.scene_near(wpos, rows, k, v)
    return found, window_features(symbols, q, found, SM.scene_offsets(wpos, rows, found, v), device, v,
                                  m_view=(kind == "window_m"))


def uses_bank(kind: str) -> bool:
    return kind in ("scene", "scene_m", "window", "window_m")


# ---------------------------------------------------------------- the head

class WindowMemoryHead(SM.SceneMemoryHead):
    """E085's SceneMemoryHead with a fifth gap value (OWN_GAP) in the keys; at the start the same head as E084's M
    and E085's S of the same seed (the new input column is 0)."""

    def __init__(self, stream: str, k: int, components: int, width: int, key_dim: int, heads: int, seed: int):
        super().__init__(stream, k=k, components=components, width=width, key_dim=key_dim, heads=heads, seed=seed)
        self.key[0] = SM._widened(self.key[0])

    def keys(self, feats: dict, j: int | None = None) -> torch.Tensor:
        n = feats["steps"].shape[0]
        gap = nn.functional.one_hot(feats["gap"].long(), GAPS).float()
        x = torch.cat([feats["steps"], feats["offsets"], feats["logd"][..., None], gap], -1)
        return self.key(x).view(n, self.k, self.heads, self.key_dim)


def window_heads(seed: int, cfg: dict) -> dict:
    return {s: WindowMemoryHead(s, k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
                                key_dim=cfg["key_dim"], heads=cfg["heads"], seed=seed * 1000 + 17 * i).cuda()
            for i, s in enumerate(STREAMS)}


# ---------------------------------------------------------------- the training buffer

@torch.no_grad()
def kept_part_window(model, xyz, fea, part: int, keep: float, generator: torch.Generator, k: int, sub: int,
                     chunk: int, bank: bool) -> dict:
    """gsclab.fcgs_scene_memory.kept_part_scene with the window's candidates: a random share `keep` of the part's
    coded rows per stream (the same draws as E084's and E085's buffers for the same seed) with their candidates among
    the part's rows before their sub-stage and (with `bank`) the scene's earlier parts. The candidates' store: every
    row of the part (a row of the last sub-stage can read up to its start), then the bank rows some kept row reads."""
    banks = SM.scene_banks(model, xyz, fea, part) if bank else {s: SM.Bank() for s in STREAMS}
    rows = slice(part * fb.STEP, (part + 1) * fb.STEP)
    p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
    _, lower, upper = SM.part_frame(model, p)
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
        found = SM.scene_near(WindowPositions(grids.xyz, grids.cum, sub, chunk), idx.numpy(), k, view)
        store_i = found["i"].copy()
        from_bank = found["bank"]
        b_steps = torch.zeros(0, x_all.shape[1], dtype=torch.int16)
        b_xyz = torch.zeros(0, 3)
        if from_bank.any():
            uniq, inv = np.unique(found["i"][from_bank], return_inverse=True)
            store_i[from_bank] = n + inv
            b_steps = view.steps[torch.as_tensor(uniq)]
            b_xyz = torch.as_tensor(view.xyz[uniq], dtype=torch.float32)
        own = torch.round(x_all.float().cpu() / q).to(torch.int16)
        d.update(symbols=torch.cat([own, b_steps]), cxyz=torch.cat([grids.xyz.float().cpu(), b_xyz]),
                 rxyz=grids.xyz[idx_dev].float().cpu(), cand=torch.from_numpy(store_i.astype(np.int32)),
                 d2=torch.from_numpy(np.where(np.isfinite(found["d2"]), found["d2"], 0.0).astype(np.float32)),
                 valid=torch.from_numpy(found["valid"]), stage=torch.from_numpy(found["stage"].astype(np.int8)),
                 gap=torch.from_numpy(found["gap"].astype(np.int8)),
                 from_bank=torch.from_numpy(from_bank.mean(1).astype(np.float32)))
        out[s] = d
        del grids, r
    out["gaussians"] = int(round(keep * p["n"]))
    out["part"] = part
    del p, banks
    return out


class WindowBuffer(SM.SceneBuffer):
    """E084's buffer (the same scenes, parts and rows for the same seed) with kept_part_window's parts."""

    def __init__(self, scenes: list[Path], size: int, seed: int, keep: float, k: int, sub: int, chunk: int,
                 bank: bool):
        self.sub, self.chunk, self.use_bank = sub, chunk, bank
        super().__init__(scenes, size, seed, keep, "M", k)

    def refresh(self, model, extras: dict):
        ply, xyz, fea, part = self._get(self.loaded)
        new = kept_part_window(model, xyz, fea, part, self.keep, self.generator, self.k, self.sub, self.chunk,
                               self.use_bank)
        torch.cuda.empty_cache()
        with self.lock:
            self.parts.append(new)
            if len(self.parts) > self.size:
                self.parts.pop(0)

    def own_share(self) -> dict:
        """Per stream, the buffer's share of candidates from the row's own stage (the kept rows' mean)."""
        with self.lock:
            return {s: float(torch.cat([(p[s]["gap"] == OWN_GAP + 1).float().mean(1) for p in self.parts]).mean())
                    for s in STREAMS}


# ---------------------------------------------------------------- evaluation of whole scenes

@torch.no_grad()
def stream_bits_window(model, extra, variants: dict, p: dict, s: str, cfg: dict, view, coded: bool,
                       post: "PO.Posterior | None") -> dict:
    """Per stream of one part (its stream_view) and stage: FM's ideal bits and each variant's {name: (head, kind)}
    (ideal; with `coded`, the coder's bits; with `post`, also under the posterior as <name>P), the rows, the rows
    with candidates, the share of candidates from the bank and from the row's own stage, and the seconds finding the
    candidates and making their features."""
    if post is not None and post.beta:
        raise ValueError("the window's evaluation has no colour lift (E086's plan has beta 0)")
    grids = Grids(model, p, s)
    pos = Positions(grids.xyz, grids.cum)
    wpos = WindowPositions(grids.xyz, grids.cum, int(cfg["sub_stages"]), int(cfg["eval_chunk"]))
    _, x_all, _ = _stream_tensors(p, s)
    names = list(variants) + ([f"{v}P" for v in variants] if post is not None else [])
    stages = []
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        acc = {"fm": torch.zeros((), dtype=torch.float64, device=x_all.device)}
        acc.update({v: torch.zeros_like(acc["fm"]) for v in names})
        coded_bits = {v: 0 for v in names}
        extra_sums = {f"{key}_{v}": 0.0 for v in variants for key in ("rows", "bank", "own", "search_s")}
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
                slices = group_slices(s)
                subs = [[(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps] for sl in slices]
                for j, sl in enumerate(slices):
                    acc["fm"] += group_bits(r["x"][:, sl], r["q"][:, sl], subs[j], None).double().sum()
                for v, (head, kind) in variants.items():
                    t0 = time.perf_counter()
                    found, feats = kind_features(kind, x_all, q, pos, wpos, rows_np, cfg["candidates"], view,
                                                 x_all.device)
                    extra_sums[f"search_s_{v}"] += time.perf_counter() - t0
                    extra_sums[f"rows_{v}"] += float(found["valid"].sum())
                    if "bank" in found:
                        extra_sums[f"bank_{v}"] += float(found["bank"].mean(1).sum())
                    extra_sums[f"own_{v}"] += float((found["valid"][:, None] & (found["gap"] == OWN_GAP + 1)
                                                     ).mean(1).sum())
                    mem = head(ys, feats, q)
                    if post is not None:
                        tops = PO.piece_tops(head, ys, feats, range(len(slices)))
                        state = PO.zero_state(len(idx), feats["values"].shape[1], idx.device)
                    for j, sl in enumerate(slices):
                        x, qq = r["x"][:, sl], r["q"][:, sl]
                        acc[v] += group_bits(x, qq, subs[j], mem[j]).double().sum()
                        if coded:
                            coded_bits[v] += T.code_group(x, qq, subs[j], mem[j], s, g, i, j)
                        if post is None:
                            continue
                        writer = PO.GroupCounter(x, qq) if coded else None
                        bits, state, _ = PO.group_posterior(post, x, qq, subs[j], mem[j], feats["values"][:, :, sl],
                                                            tops[j], state, None, writer.block if coded else None)
                        acc[f"{v}P"] += bits.sum()
                        if coded:
                            coded_bits[f"{v}P"] += writer.bits
                    del found, feats, mem
                    if post is not None:
                        del tops, state
                del ctx, r, comps, ys, subs
            del built
        rec = {"rows": hi - lo, **{key: t.item() for key, t in acc.items()}}
        rec.update({key: (round(v, 3) if key.startswith("search_s_") else v) for key, v in extra_sums.items()})
        if coded:
            rec.update({f"{v}_coded": coded_bits[v] for v in names})
        stages.append(rec)
    return {"stages": stages, "rows": grids.n, "bank_rows": 0 if view is None else len(view)}


def mixture_as_posterior(stages: list[dict], variants: list[str], coded: bool) -> None:
    """A stream the plan keeps as the mixture (E086's fea) while another stream has a posterior: each stage's
    <v>P (and <v>P_coded) set to <v>'s, the bits that stream's coder writes under the plan."""
    for st in stages:
        st.update({f"{v}P": st[v] for v in variants})
        if coded:
            st.update({f"{v}P_coded": st[f"{v}_coded"] for v in variants})


@torch.no_grad()
def scene_bits_window(model, extras: dict, variants: dict, ply: Path, cfg: dict, parts: list[int] | None = None,
                      coded: bool = False, peaks: bool = False, plan: dict | None = None) -> dict:
    """{part index: per stream stream_bits_window, "gaussians" (and "peak_gib", "seconds")} for a scene's parts (all,
    or the indices `parts`; every earlier part is prepared for the banks when a variant reads them). variants =
    {name: ({stream: head}, kind)}; plan = {stream: Posterior or None}: when the plan gives any stream a posterior,
    a stream it keeps as the mixture records <name>P (and <name>P_coded) equal to <name>, so that a variant's
    <name>P sums over all streams. The banks hold the coded symbols: the decoder's equal them (decode_check)."""
    xyz, fea, count = parts_of(ply, device="cpu")
    want = list(range(count)) if parts is None else [k for k in parts if k < count]
    bank_needed = any(uses_bank(kind) for _, kind in variants.values())
    banks = {s: SM.Bank() for s in STREAMS}
    plan = plan or {}
    out = {}
    last = max(want) if want else -1
    for k in range(last + 1):
        if k not in want and not bank_needed:
            continue
        rows = slice(k * fb.STEP, (k + 1) * fb.STEP)
        if peaks:
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
        world, lower, upper = SM.part_frame(model, p)
        whole = T.parked(p)
        del p
        torch.cuda.empty_cache()
        if k in want:
            rec = {"gaussians": whole["n"]}
            for s in STREAMS:
                view = banks[s].view(lower, upper) if bank_needed and len(banks[s]) >= cfg["candidates"] else None
                rec[s] = stream_bits_window(model, extras[s], {v: (heads[s], kind) for v, (heads, kind)
                                                               in variants.items()},
                                            T.stream_view(whole, s), s, cfg, view, coded, plan.get(s))
                if plan.get(s) is None and any(plan.get(t) is not None for t in STREAMS):
                    mixture_as_posterior(rec[s]["stages"], list(variants), coded)
                del view
                torch.cuda.empty_cache()
            if peaks:
                rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            rec["seconds"] = round(time.time() - t0, 1)
            out[k] = rec
        if bank_needed and k < last:
            SM.add_part(banks, whole, world)
        del whole
        torch.cuda.empty_cache()
    del xyz, fea, banks
    return out


def totals(parts: dict, keys: list[str]) -> dict:
    """{stream: {key: sum over parts and stages}}."""
    return {s: {key: sum(st[key] for rec in parts.values() for st in rec[s]["stages"]) for key in keys}
            for s in STREAMS}


# ---------------------------------------------------------------- training

def train_window(cfg: dict, model, extras: dict, heads: dict, scenes: dict, out: Path, chunk: int) -> int:
    """gsclab.fcgs_scene_memory.train_scene with WindowBuffer's parts (arm W: with the bank; Q: without); the curve on
    part 1 of the first `dev_scenes` dev scenes with more than one part (W's bank: part 0). Everything it puts on the
    GPU is gone when it returns."""
    seed = int(cfg["seed"])
    arm = cfg["arm"]
    kind = "window" if ARMS[arm] else "window_nobank"
    trainable = [p for h in heads.values() for p in h.parameters()]
    optimiser = torch.optim.Adam(trainable, lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg["steps"], eta_min=cfg["lr"] * 0.01)
    resume = T.Resume(out, cfg, cfg.get("resume_every", T.RESUME_EVERY))      # off by default: T.RESUME_EVERY
    start, before = resume.restore(resume.begin(), heads, optimiser, schedule)
    metrics = (out / "metrics.jsonl").open("a")

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    buffer = WindowBuffer(scenes["train"], cfg["buffer_parts"], T.resume_seed(seed, start), cfg["keep"],
                          cfg["candidates"], int(cfg["sub_stages"]), int(cfg["eval_chunk"]), ARMS[arm])
    generator = torch.Generator().manual_seed(T.resume_seed(seed, start))
    curve = SM.multi_part(scenes["dev"], cfg["dev_scenes"])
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
                r = {key: v[sl] for key, v in r_all.items()}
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
            record.update({f"own_share_{s}": v for s, v in buffer.own_share().items()})
            log(record)
        if step % cfg["dev_every"] == 0 or step == cfg["steps"]:
            ideal = fm = 0.0
            for ply in curve:
                t = totals(scene_bits_window(model, extras, {arm: (heads, kind)}, ply, cfg, parts=[1]), [arm, "fm"])
                ideal += sum(t[s][arm] for s in STREAMS)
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

@torch.no_grad()
def decode_part_window(model, extras: dict, heads: dict, p: dict, cfg: dict, views: dict, plan: dict) -> tuple:
    """One part coded and decoded as a decoder can with the window's candidates (E084's order: fea, feq, geo;
    stages; pieces; channel groups; with a posterior, blocks of channels in E086's group files): views = {stream:
    (the encoder's bank view, the decoder's) or None}, the decoder's built from its own decoded symbols of the
    earlier parts; the decoder's candidates and features read its own decoded symbols (a piece's candidates are rows
    before its sub-stage: decoded before it). Per stream the checks and bytes, and the decoded symbols (the decoder's
    next bank)."""
    dec = dict(p)
    dec["lat_q"], dec["fe_q"], dec["geo_q"] = (torch.zeros_like(p[key]) for key in ("lat_q", "fe_q", "geo_q"))
    dec["fe_final"] = torch.zeros_like(p["fe_final"])
    feq_rows = p["mask_feq"].nonzero()[:, 0]
    out, decoded = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        for s in STREAMS:
            post = plan.get(s)
            if post is not None and post.beta:
                raise ValueError("no colour lift in the window's codec")
            hyper, x, q = _stream_tensors(p, s)
            q = torch.ones_like(x) if q is None else q
            xdec = torch.zeros_like(x)
            dec[{"fea": "lat_q", "feq": "fe_q", "geo": "geo_q"}[s]] = xdec
            enc_grids, dec_grids = Grids(model, p, s), Grids(model, dec, s)
            wpos = WindowPositions(enc_grids.xyz, enc_grids.cum, int(cfg["sub_stages"]), int(cfg["eval_chunk"]))
            pair = views.get(s)
            view_enc, view_dec = pair if pair is not None else (None, None)
            bank_equal = pair is None or bool(np.array_equal(view_enc.xyz, view_dec.xyz))
            groups = channel_groups(s)
            slices = group_slices(s)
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
                    found = SM.scene_near(wpos, rows_np, cfg["candidates"], view_enc)
                    offsets = SM.scene_offsets(wpos, rows_np, found, view_enc)
                    if post is None:          # made pass by pass (fea's two views of a piece: E085's decode check)
                        feats = [lazy_window_features(v, q[0], found, offsets, x.device, vw)
                                 for v, vw in ((x, view_enc), (xdec, view_dec))]
                        for a in range(0, len(rows), EVAL_ROWS):
                            f0, f1 = (f(a, min(a + EVAL_ROWS, len(rows))) for f in feats)
                            feats_equal &= all(torch.equal(f0[key], f1[key]) for key in f0)
                            del f0, f1
                    else:
                        feats = [window_features(v, q[0], found, offsets, x.device, vw)
                                 for v, vw in ((x, view_enc), (xdec, view_dec))]
                        feats_equal &= all(torch.equal(feats[0][key], feats[1][key]) for key in feats[0])
                        states = [PO.zero_state(len(rows), feats[0]["values"].shape[1], x.device) for _ in range(2)]
                    for j, cols in enumerate(groups):
                        sl = slices[j]
                        cols_t = torch.tensor(cols, device=x.device)
                        views_r = ({"ctx": ctx[0], "hyper": hyper[rows], "x": x[rows], "q": q[rows]},
                                   {"ctx": ctx[1], "hyper": hyper[rows], "x": xdec[rows], "q": q[rows]})
                        made = []
                        for r, f in zip(views_r, feats):
                            comps, ys = T.base_components(model, extras[s], s, r)
                            mem_j = heads[s](ys, f, r["q"][0])[j]
                            sub = [(m[:, cols_t], sc[:, cols_t], lg[:, cols_t]) for m, sc, lg in comps]
                            top = PO.piece_tops(heads[s], ys, f, (j,))[j] if post is not None else None
                            made.append((sub, mem_j, top))
                        name = str(Path(folder) / f"{s}_{g}_{i}_{j}.b")
                        qc = q[rows][:, cols_t]
                        if post is None:
                            lists = [T.mixture_lists(sub, mem_j) for sub, mem_j, _ in made]
                            written += PO.code_file(x[rows][:, cols_t], qc, lists[0], name)
                            xdec[rows[:, None], cols_t[None, :]] = PO.decode_file(qc, lists[1], name)
                            n_files += 1
                            continue
                        (sub0, mem0, top0), (sub1, mem1, top1) = made
                        writer = PO.GroupWriter(x[rows][:, cols_t], qc)
                        _, states[0], _ = PO.group_posterior(post, x[rows][:, cols_t], qc, sub0, mem0,
                                                             feats[0]["values"][:, :, sl], top0, states[0], None,
                                                             writer.block)
                        writer.write(name)
                        written += writer.bits
                        n_files += 1
                        reader = PO.GroupReader(name, device=x.device)
                        _, states[1], xo = PO.group_posterior(post, torch.zeros_like(x[rows][:, cols_t]), qc, sub1,
                                                              mem1, feats[1]["values"][:, :, sl], top1, states[1],
                                                              None, reader.block)
                        xdec[rows[:, None], cols_t[None, :]] = xo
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
def decode_check_scene_window(model, extras: dict, heads: dict, ply: Path, cfg: dict, plan: dict, bank: bool,
                              parts: int = 2, rows_cap: int | None = None) -> dict:
    """Code and decode a scene's first `parts` parts in order (each part's first `rows_cap` rows only, if given: a
    trial's small check), the decoder's banks (with `bank`) from its own decoded symbols."""
    xyz, fea, count = parts_of(ply, device="cpu")
    banks = {"enc": {s: SM.Bank() for s in STREAMS}, "dec": {s: SM.Bank() for s in STREAMS}}
    out = {}
    for k in range(min(parts, count)):
        lo = k * fb.STEP
        hi = min((k + 1) * fb.STEP, xyz.shape[0]) if rows_cap is None else min(lo + rows_cap, xyz.shape[0])
        p = prepare(model, xyz[lo:hi].cuda(), fea[lo:hi].cuda())
        world, lower, upper = SM.part_frame(model, p)
        views = ({s: (banks["enc"][s].view(lower, upper), banks["dec"][s].view(lower, upper))
                  for s in STREAMS if len(banks["enc"][s]) >= cfg["candidates"]} if bank else {})
        out[k], decoded = decode_part_window(model, extras, heads, p, cfg, views, plan)
        if bank:
            SM.add_part(banks["enc"], p, world)
            SM.add_part(banks["dec"], p, world, {s: v.cpu() for s, v in decoded.items()})
        del p, views, decoded
        torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- one run

def frozen(heads: dict, state: dict) -> dict:
    for s, h in heads.items():
        h.load_state_dict(state["heads"][s])
        h.eval()
        for prm in h.parameters():
            prm.requires_grad_(False)
    return heads


def loaded_variants(cfg: dict) -> tuple:
    """(model, extras, variants) for mode=eval: this run's arm (W or Q: its checkpoint `checkpoint`; variant named
    after the arm), and the references given: `ref_m` (E084's M checkpoint of the same seed: variant M, and MW, the
    window read by M's head, when `ref_m_window`), `ref_s` (E085's S checkpoint of the same seed: variant S)."""
    seed = int(cfg["seed"])
    model, extras = T.base(seed)
    variants = {}
    arm = cfg["arm"]
    if arm not in ARMS:
        raise ValueError(arm)
    state = torch.load(cfg["checkpoint"], map_location="cuda", weights_only=False)
    variants[arm] = (frozen(window_heads(seed, cfg), state), "window" if ARMS[arm] else "window_nobank")
    del state
    if cfg.get("ref_m"):
        heads = frozen(T.heads_of("M", seed, cfg), torch.load(cfg["ref_m"], map_location="cuda", weights_only=False))
        variants["M"] = (heads, "within")
        if cfg.get("ref_m_window"):
            variants["MW"] = (heads, "window_m")
    if cfg.get("ref_s"):
        variants["S"] = (frozen(SM.scene_heads(seed, cfg), torch.load(cfg["ref_s"], map_location="cuda",
                                                                       weights_only=False)), "scene")
    return model, extras, variants


def run(cfg: dict) -> dict:
    """mode=train: arm W's or Q's head trained; at the end every part of the dev scenes (ideal bits)."""
    arm = cfg["arm"]
    if arm not in ARMS:
        raise ValueError(f"arm {arm}: W or Q trains here")
    seed, out = int(cfg["seed"]), Path(cfg["data.model_path"])
    torch.manual_seed(seed)
    model, extras = T.base(seed)
    heads = window_heads(seed, cfg)
    scenes = splits()
    info = {"arm": arm, "lam": 0.0004, "seed": seed, "sub_stages": int(cfg["sub_stages"]), "bank": ARMS[arm],
            "head_parameters": {s: sum(p.numel() for p in h.parameters()) for s, h in heads.items()}}
    state = T.finished(out, cfg)
    if state is None:
        info["train_seconds"] = train_window(cfg, model, extras, heads, scenes, out, cfg["train_chunk"])
    else:
        for s, h in heads.items():
            h.load_state_dict(state["heads"][s])
        info.update(resumed=True, train_seconds=state["train_seconds"])
        del state
    for h in heads.values():
        h.eval()
    torch.cuda.empty_cache()
    if cfg["final_eval"]:
        kind = "window" if ARMS[arm] else "window_nobank"
        info["dev"] = {scene_id(ply): scene_bits_window(model, extras, {arm: (heads, kind)}, ply, cfg, peaks=True)
                       for ply in scenes["dev"]}
    return info


def scenes_of(name: str) -> list[Path]:
    """dev or train (E069's split), or a held-out draw's scenes in its list's order (configs/fcgs/<name>.json, which
    the draw's note writes before any evaluation reads it)."""
    if name in ("dev", "train"):
        return splits()[name]
    from .dl3dv_gs import ply_path
    from .paths import ROOT

    record = json.loads((ROOT / "configs" / "fcgs" / f"{name}.json").read_text())
    return [ply_path(r["subset"], r["scene_id"]) for r in record["scenes"]]


def evaluate_run(cfg: dict) -> dict:
    """mode=eval: a finished run's variants (loaded_variants) on the scenes `scenes` (dev or a held-out set), every
    part; with `coded`, the coder's bits too; with post_fea / post_feq / post_geo (E086's plan), each variant also
    under the posterior."""
    model, extras, variants = loaded_variants(cfg)
    coded = bool(cfg.get("coded", False))
    plan = PO.plan_of(cfg)
    result = {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "checkpoint": cfg["checkpoint"],
              "references": {key: cfg.get(key) for key in ("ref_m", "ref_s")}, "variants": list(variants),
              "plan": PO.plan_record(plan), "sub_stages": int(cfg["sub_stages"]), "scenes_name": cfg["scenes"],
              "coded": coded, "scenes": {}}
    scenes = scenes_of(cfg["scenes"])
    if cfg.get("max_scenes"):
        scenes = scenes[: int(cfg["max_scenes"])]
    missing = [str(ply) for ply in scenes if not ply.exists()]
    assert not missing, f"missing scenes {missing[:3]}"
    store = SceneStore(cfg["data.model_path"], cfg, scenes,
                       [cfg[key] for key in ("checkpoint", "ref_m", "ref_s") if cfg.get(key)])
    for ply in scenes:
        if not store.has(ply):
            store.keep(ply, scene_bits_window(model, extras, variants, ply, cfg, coded=coded, peaks=True, plan=plan))
    result["scenes"] = store.records_of(scenes)
    result["scenes_kept_from_earlier_attempts"] = store.reused
    return result


def decode_checks(cfg: dict) -> dict:
    """mode=decode_check: arm W's or Q's head (its checkpoint) with the plan; the first `decode_scenes` dev scenes
    with more than one part, their first two parts coded and decoded in order (`decode_rows`: each part's first rows
    only, a trial's small check)."""
    seed = int(cfg["seed"])
    arm = cfg["arm"]
    model, extras = T.base(seed)
    heads = frozen(window_heads(seed, cfg), torch.load(cfg["checkpoint"], map_location="cuda", weights_only=False))
    plan = PO.plan_of(cfg)
    cap = cfg.get("decode_rows")
    out = {}
    for ply in SM.multi_part(splits()["dev"], int(cfg.get("decode_scenes", 1))):
        out[scene_id(ply)] = decode_check_scene_window(model, extras, heads, ply, cfg, plan, ARMS[arm], 2,
                                                       None if cap is None else int(cap))
    ok = all(v[s][key] for parts in out.values() for v in parts.values() for s in STREAMS
             for key in ("symbols_equal", "context_equal", "memory_equal", "bank_positions_equal")) and \
        all(v["colours_equal"] for parts in out.values() for v in parts.values())
    return {"arm": arm, "seed": seed, "plan": PO.plan_record(plan), "all_equal": ok, "rows": cap, "dev": out}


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
