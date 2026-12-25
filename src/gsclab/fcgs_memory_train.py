"""Training and evaluation of one arm of the learnt memory of the part's earlier-stage rows (gsclab.fcgs_memory) on
E069's FM (lambda 4e-4, its seed's 80,000-step checkpoint, frozen: FCGS's retrained modules and the fourth
component); only the memory head learns. E084 (docs/experiments/E084_fcgs_memory_form.md; the values in
configs/fcgs/e084.yaml). Runs under gsclab.launch (W&B, docs/experiments/runs.jsonl):

    python -m gsclab.launch --exp E084 --name lmb0.0004/M_seed0 --module gsclab.fcgs_memory_train \\
        --config <abs path>/configs/fcgs/e084.yaml --output outputs/E084/lmb0.0004/M_seed0 --no-ledger \\
        -- arm=M seed=0

Arms: M (the memory head over the 64 nearest earlier-stage rows in 3D), MC (M's head whose keys also read the
candidates' FM representation: E083's comparison form), R (M's head over 64 earlier-stage rows drawn at random: the
RS-type control; the draws fixed per part, stage piece and stream, the same at the decoder), L (the control of the
same parameter count without a memory: the components from FM's representation alone). Every arm codes the same symbols (FCGS's transform and quantisation as released),
so only the bits differ; each evaluation also gives FM's own bits on the same rows (the paired base).
Scenes: E069's split (train 480, dev 20, test 100). Parts as FCGS's encoder script cuts a scene (<= 1M Gaussians).
Outputs (mode=train): metrics.jsonl, results.json (dev: every part, ideal bits with and without the memory, and
each scene's peak of GPU memory), checkpoint.pt (the head; a run whose checkpoint.pt exists has finished its
training and only evaluates: `finished`); with resume_every set, resume.pt while it trains (`Resume`, since
2026-12-20; off by default). mode=test: the test scenes, ideal and coded bits. mode=decode_check: the
arm's mixture coded and decoded on dev's first parts, the decoder rebuilding every candidate from what it has
decoded.
"""
import json
import math
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import fcgs_bridge as fb
from .fcgs_dict import CODER_CHUNK, STREAMS, _rows, _stream_tensors, channel_groups, fcgs_components
from .fcgs_entropy import Grids, prepare
from .fcgs_memory import (EVAL_ROWS, NEAR, MemoryHead, Positions, candidate_features, content_projection,
                          content_value, distance_features, extra_with_y, group_bits, group_slices)
from .fcgs_train import parts_of, scene_id, splits, trained

ARMS = {"M": ("memory", "near", False), "MC": ("memory", "near", True), "R": ("memory", "random", False),
        "L": ("mlp", None, False)}           # (the head's form, its candidates, whether it reads their content)
E069 = Path(__file__).resolve().parents[2] / "outputs" / "E069" / "lmb0.0004"
E069_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "fcgs" / "e069.yaml"
EVAL_CHUNK = 2048                       # rows per piece in the evaluation (64 candidates x 256 channels each)
CONTENT_DIM = 64
PROJECTION_CHUNK = 8192                 # rows per piece of all_projections (32,768 did not fit in 4 GB: 2026-12-15)


def candidate_rows(cum: list[int]) -> int:
    """How many rows of a part's stream can be a candidate: those of stages 0-2 (a row of stage g >= 1 draws its
    candidates from stages 0 .. g-1, so the last stage's rows never are). The stores of the candidates' symbols and
    content keep only these rows (at least 1, for the index 0 that rows without candidates point to)."""
    return max(int(cum[3]), 1)


# ---------------------------------------------------------------- the frozen base and the heads

def base(seed: int):
    """E069's FM at lambda 4e-4 (the seed's 80,000-step checkpoint): (model, extras), frozen."""
    cfg = yaml.safe_load(E069_CONFIG.read_text())
    cfg.update(arm="FM", lam=0.0004, seed=seed, checkpoint=str(E069 / f"FM_seed{seed}_80k" / "checkpoint.pt"))
    return trained(cfg)


def heads_of(arm: str, seed: int, cfg: dict) -> dict:
    form, _, content = ARMS[arm]
    return {s: MemoryHead(s, form, k=cfg["candidates"], components=cfg["components"], width=cfg["width"],
                          key_dim=cfg["key_dim"], heads=cfg["heads"], seed=seed * 1000 + 17 * i, content=content).cuda()
            for i, s in enumerate(STREAMS)}


def project(stream: str, ys: list) -> torch.Tensor:
    """[n, groups, CONTENT] the content form's fixed projections of FM's representations ys (rounded to fp16, as
    the store keeps them)."""
    out = [y @ content_projection(stream, j).to(y.device) for j, y in enumerate(ys)]
    return content_value(torch.stack(out, 1))


@torch.no_grad()
def all_projections(model, extra, p: dict, stream: str, grids: Grids) -> torch.Tensor:
    """[candidate_rows, groups, CONTENT] fp16 on the CPU: the projections of the FM representations of every row
    that can be a candidate (stages 0-2), stage by stage in pieces (each stage's grids built once)."""
    out = torch.zeros(candidate_rows(grids.cum), len(channel_groups(stream)), CONTENT_DIM, dtype=torch.float16)
    for g in range(3):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        if hi <= lo:
            continue
        built = grids.build(g) if g > 0 else None
        for i in range(lo, hi, PROJECTION_CHUNK):
            rows = torch.arange(i, min(i + PROJECTION_CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                   else grids.xyz.new_zeros(len(rows), 12 * grids.width))
            r = _rows(p, stream, grids, rows, torch.cat([ctx, grids.freq[rows]], -1))
            _, ys = extra_with_y(extra, r)
            out[i: i + len(rows)] = project(stream, ys).cpu()
            del ctx, r, ys
        del built
    return out


def candidates_rng(seed: int, part_key: str, stream: str) -> np.random.Generator:
    """The R arm's draws for one part and stream: the same on both sides of the codec."""
    import hashlib

    h = int(hashlib.sha256(f"{seed}/{part_key}/{stream}".encode()).hexdigest()[:16], 16)
    return np.random.default_rng(h)


def find(pos: Positions, rows: np.ndarray, arm: str, k: int, rng: np.random.Generator | None) -> dict | None:
    if ARMS[arm][1] is None:
        return None
    return pos.near(rows, k) if ARMS[arm][1] == "near" else pos.random(rows, rng, k)


def content_of(arm: str) -> bool:
    return ARMS[arm][2]


# ---------------------------------------------------------------- the training buffer

@torch.no_grad()
def kept_part(model, extras: dict, xyz, fea, part: int, keep: float, generator: torch.Generator, arm: str, k: int,
              rng: np.random.Generator) -> dict:
    """A random share `keep` of a part's coded rows per stream (spatial context, hyperprior symbols, symbols on the
    CPU in fp32), their coded indices and candidates; the stream's symbols of every row that can be a candidate
    (int16, in steps; stages 0-2), its steps and the positions of every row (float32), for the candidates'
    features."""
    rows = slice(part * fb.STEP, (part + 1) * fb.STEP)
    p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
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
        found = find(Positions(grids.xyz, grids.cum), idx.numpy(), arm, k, rng)
        if found is not None:
            cand_x = x_all[: candidate_rows(grids.cum)].float().cpu()
            d.update(idx=idx, symbols=torch.round(cand_x / q).to(torch.int16),
                     xyz=grids.xyz.float().cpu(), cand=torch.from_numpy(found["i"].astype(np.int32)),
                     d2=torch.from_numpy(found["d2"].astype(np.float32)), valid=torch.from_numpy(found["valid"]),
                     stage=torch.from_numpy(found["stage"].astype(np.int8)),
                     gap=torch.from_numpy(found["gap"].astype(np.int8)))
            if content_of(arm):
                d["content"] = all_projections(model, extras[s], p, s, grids)
        out[s] = d
        del grids, r
    out["gaussians"] = int(round(keep * p["n"]))
    del p
    return out


def gather(d: dict, sel: torch.Tensor) -> dict:
    """The rows `sel` of one buffered part's stream, with their candidates' features (on the CPU)."""
    out = {k: d[k][sel] for k in ("ctx", "hyper", "x")}
    if "cand" in d:
        ci = d["cand"][sel].long()
        ci0 = ci.clamp_min(0)
        valid = d["valid"][sel]
        diff = d["xyz"][ci0] - d["xyz"][d["idx"][sel]][:, None, :]
        # rows without memory read 0, as candidate_features (their memory weight is exactly 0)
        csteps = torch.where(valid[:, None, None], d["symbols"][ci0], torch.zeros((), dtype=d["symbols"].dtype))
        out.update(csteps=csteps, **distance_features(d["d2"][sel], diff, valid),
                   gap=(d["gap"][sel].long() - 1), valid=valid, stage=d["stage"][sel].long())
        if "content" in d:                                              # [take, k, groups, CONTENT] fp16
            out["ccontent"] = torch.where(valid[:, None, None, None], d["content"][ci0],
                                          torch.zeros((), dtype=d["content"].dtype))
    return out


PIN_REFUSED = [0]                       # batches this process left in pageable memory (pinned)


def pinned(rows: dict) -> dict:
    """rows {stream: {key: tensor}} in pinned memory, for the asynchronous copies to the GPU. If the driver refuses
    (WSL2 caps the pinned memory of all processes together: on 2026-12-20 E085's S seed 0 was refused at step
    39,400 of 40,000 and stopped, while E084's MC held 7.3 GB of pinned batches), this process's unused cached
    pinned blocks are released and the batch is tried once more; refused again, it stays in pageable memory. The
    values are the same either way: only the copies wait."""
    for attempt in range(2):
        try:
            return {s: {k: v.pin_memory() for k, v in r.items()} for s, r in rows.items()}
        except RuntimeError as e:               # torch.AcceleratorError: "CUDA error: out of memory"
            if "out of memory" not in str(e):
                raise
            if attempt == 0:
                torch._C._host_emptyCache()
    PIN_REFUSED[0] += 1
    n = PIN_REFUSED[0]
    if n == 10 ** int(math.log10(n)):           # the 1st, 10th, 100th ... time
        print(f"[{time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime())}] pinned memory refused twice: batch {n} "
              f"left in pageable memory", file=sys.stderr, flush=True)
    return rows


class MemoryBuffer:
    """Prepared parts of training scenes on the CPU (a reader thread loads the next scenes' Gaussians); batches are
    assembled by a second thread while the GPU trains on the last one."""

    def __init__(self, scenes: list[Path], size: int, seed: int, keep: float, arm: str, k: int):
        self.scenes, self.size, self.rng, self.keep, self.arm, self.k = scenes, size, random.Random(seed), keep, arm, k
        self.generator = torch.Generator().manual_seed(seed + 1)
        self.np_rng = np.random.default_rng(seed + 2)
        self.parts: list[dict] = []
        self.lock = threading.Lock()
        self.stopped = threading.Event()          # before the reader starts: its loop reads it at once
        self.error: BaseException | None = None   # a thread's exception, raised in the main thread by _get
        self.loaded: queue.Queue = queue.Queue(maxsize=2)
        self.batches: queue.Queue = queue.Queue(maxsize=2)
        self.batcher = None
        self.reader = threading.Thread(target=self._guarded(self.read), daemon=True)
        self.reader.start()

    def _guarded(self, fn):
        """fn for a thread: an exception stops both threads and is kept for the main thread (which would otherwise
        wait for the next part or batch for ever)."""
        def run():
            try:
                fn()
            except BaseException as e:            # noqa: BLE001 - handed over, raised by _get
                self.error = e
                self.stopped.set()
        return run

    def _get(self, q: queue.Queue):
        while True:
            if self.error is not None:
                raise RuntimeError(f"a MemoryBuffer thread failed: {self.error!r}") from self.error
            try:
                return q.get(timeout=1.0)
            except queue.Empty:
                continue

    def _put(self, q: queue.Queue, item) -> bool:
        while not self.stopped.is_set():
            try:
                q.put(item, timeout=1.0)
                return True
            except queue.Full:
                continue
        return False

    def read(self):
        while not self.stopped.is_set():
            ply = self.rng.choice(self.scenes)
            xyz, fea, count = parts_of(ply, device="cpu")
            if not self._put(self.loaded, (ply, xyz, fea, self.rng.randrange(count))):
                return

    def refresh(self, model, extras: dict):
        ply, xyz, fea, part = self._get(self.loaded)
        new = kept_part(model, extras, xyz, fea, part, self.keep, self.generator, self.arm, self.k, self.np_rng)
        torch.cuda.empty_cache()
        with self.lock:
            self.parts.append(new)
            if len(self.parts) > self.size:
                self.parts.pop(0)

    def batch(self, gaussians: int, generator: torch.Generator) -> tuple[dict, int]:
        """Rows of `gaussians` Gaussians drawn uniformly over the buffer (each stream in proportion to its rows),
        with their candidates' features, on the CPU."""
        with self.lock:
            total = sum(p["gaussians"] for p in self.parts)
            out = {}
            for s in STREAMS:
                pieces = []
                for p in self.parts:
                    n = p[s]["x"].shape[0]
                    take = int(round(gaussians * n / total))
                    if take and n:
                        pieces.append(gather(p[s], torch.randint(n, (take,), generator=generator)))
                out[s] = {k: torch.cat([pc[k] for pc in pieces]) for k in pieces[0]}
                out[s]["q"] = self.parts[0][s]["q"]
        return out, gaussians

    def start(self, gaussians: int, generator: torch.Generator, pin: bool = False):
        """The batcher thread; with `pin`, each batch is put in pinned memory (its pieces then move to the GPU
        asynchronously, one piece at a time: the whole batch of the content form is more than 1.6 GB), or left in
        pageable memory where the driver refuses (`pinned`)."""
        def work():
            while not self.stopped.is_set():
                rows, n = self.batch(gaussians, generator)
                if pin:
                    rows = pinned(rows)
                if not self._put(self.batches, (rows, n)):
                    return

        self.batcher = threading.Thread(target=self._guarded(work), daemon=True)
        self.batcher.start()

    def close(self):
        """Stops both threads and lets the buffered parts go (before the final evaluation)."""
        self.stopped.set()
        for q in (self.loaded, self.batches):
            while not q.empty():
                q.get_nowait()
        for th in (self.reader, self.batcher):
            if th is not None:
                th.join(timeout=60)
        self.parts.clear()

    def next(self) -> tuple[dict, int]:
        """The next batch, on the CPU (pinned if started so): feats_of and rows_of move one piece at a time."""
        return self._get(self.batches)


# ---------------------------------------------------------------- bits of rows

def base_components(model, extra, stream: str, r: dict) -> tuple[list, list]:
    """FCGS's components and FM's fourth (frozen) for rows r, and FM's representations y_j."""
    with torch.no_grad():
        comps = [tuple(c) for c in fcgs_components(model, stream, r)]
        fm, ys = extra_with_y(extra, r)
    return comps + [fm], ys


def rows_bits(model, extra, head, stream: str, r: dict, feats: dict | None, memory: bool = True,
              base: tuple | None = None) -> torch.Tensor:
    """[n] bits of rows r (summed over their symbols) under FM's mixture plus the head's components (if `memory`);
    `base` = base_components of these rows if already computed (the trainer computes them once per batch)."""
    comps, ys = base if base is not None else base_components(model, extra, stream, r)
    mem = head(ys, feats, r["q"][0]) if memory else None
    total = 0
    for j, sl in enumerate(group_slices(stream)):
        b = group_bits(r["x"][:, sl], r["q"][:, sl], [(m[:, sl], s[:, sl], l[:, sl]) for m, s, l in comps],
                       mem[j] if mem is not None else None)
        total = total + b.sum(-1)
    return total


def _to(t: torch.Tensor, device) -> torch.Tensor:
    return t if device is None else t.to(device, non_blocking=True)


def rows_of(rows: dict, sl: slice, device=None) -> dict:
    """One piece's rows (spatial context, hyperprior, symbols, steps), on `device` (None: where they are)."""
    out = {k: _to(rows[k][sl], device) for k in ("ctx", "hyper", "x")}
    out["q"] = _to(rows["q"], device).expand(sl.stop - sl.start, -1)
    return out


def feats_of(rows: dict, sl: slice, device=None) -> dict | None:
    """One piece's candidate features (the candidates' symbols in steps arrive as int16: floats piece by piece), on
    `device` (None: where they are)."""
    if "csteps" not in rows:
        return None
    out = {k: _to(rows[k][sl], device) for k in ("offsets", "logd", "log_d2_1", "gap", "valid", "stage")}
    out["steps"] = _to(rows["csteps"][sl], device).float()
    out["values"] = out["steps"] * _to(rows["q"], device)
    if "ccontent" in rows:
        out["content"] = _to(rows["ccontent"][sl], device).float()
    return out


# ---------------------------------------------------------------- evaluation of whole parts

# The tensors of `prepare` that one stream's evaluation reads (Grids, _stream_tensors, _rows): while a stream is
# evaluated, the other streams' wait on the CPU (the values are the same). 2026-12-16: M seed 0's final evaluation
# ran out of its 4 GB after its 20,000 steps (the training curve's evaluations of whole parts had peaked at 3.705
# GiB; a 1M part's fea symbols alone are up to 1 GiB in fp32, and every stream's stayed on the GPU through the three
# streams).
STREAM_KEYS = {"fea": ("lat_q", "lat_hyp_q"), "feq": ("fe_final", "fe_q", "fe_hyp_q", "q_fe"),
               "geo": ("geo_q", "geo_hyp_q", "q_geo")}
SHARED_KEYS = ("norm_xyz", "freq", "mask_fea", "mask_feq")


def parked(p: dict) -> dict:
    """`prepare`'s part with every tensor but the shared ones (SHARED_KEYS) moved to the CPU."""
    return {k: (v.cpu() if torch.is_tensor(v) and k not in SHARED_KEYS else v) for k, v in p.items()}


def stream_view(p: dict, stream: str, device="cuda") -> dict:
    """The parked part with the stream's own tensors (STREAM_KEYS) on `device`: a new dict, so that letting it go
    frees them."""
    return {**p, **{k: p[k].to(device) for k in STREAM_KEYS[stream]}}


@torch.no_grad()
def part_bits(model, extras: dict, heads: dict, xyz, fea, part: int, arm: str, cfg: dict, part_key: str,
              coded: bool = False, peaks: bool = False) -> dict:
    """Per stream of one part: ideal bits with the head's components ("ideal") and FM's own ("fm"), stage by stage
    in pieces (each stage's grids built once; every row's candidates among the earlier stages' rows); with `coded`,
    the bits FCGS's arithmetic coder writes for the arm's mixture. One stream at a time on the GPU (stream_view);
    with `peaks`, the part's peak of allocated GPU memory ("peak_gib"; it resets the peak, so the training curve's
    evaluations do not ask for it)."""
    rows = slice(part * fb.STEP, (part + 1) * fb.STEP)
    if peaks:
        torch.cuda.reset_peak_memory_stats()
    whole = parked(prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
    torch.cuda.empty_cache()
    out = {"gaussians": whole["n"]}
    for s in STREAMS:
        out[s] = stream_bits(model, extras[s], heads[s], stream_view(whole, s), s, arm, cfg, part_key, coded)
        torch.cuda.empty_cache()
    if peaks:
        out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    return out


@torch.no_grad()
def stream_bits(model, extra, head, p: dict, s: str, arm: str, cfg: dict, part_key: str, coded: bool) -> dict:
    """part_bits for one stream of the part p (its stream_view); every GPU tensor it makes is gone when it returns."""
    grids = Grids(model, p, s)
    pos = Positions(grids.xyz, grids.cum)
    _, x_all, q_all = _stream_tensors(p, s)
    # MC's store of the candidates' content, on the CPU (on the GPU it took MC's evaluation to 3.8 of 4 GiB)
    store = (torch.zeros(candidate_rows(grids.cum), len(channel_groups(s)), CONTENT_DIM, dtype=torch.float16)
             if content_of(arm) else None)
    ideal = torch.zeros((), dtype=torch.float64, device=x_all.device)   # summed on the GPU: no wait per piece
    fm = torch.zeros_like(ideal)
    written = 0
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        if hi <= lo:
            continue
        built = grids.build(g) if g > 0 else None
        for i in range(lo, hi, cfg["eval_chunk"]):
            idx = torch.arange(i, min(i + cfg["eval_chunk"], hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                   else grids.xyz.new_zeros(len(idx), 12 * grids.width))
            r = _rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
            found = find(pos, idx.cpu().numpy(), arm, cfg["candidates"],
                         candidates_rng(int(cfg["seed"]), f"{part_key}/{g}/{i}", s))
            feats = None
            if found is not None:
                feats = candidate_features(x_all, r["q"][0], found, pos.offsets(idx.cpu().numpy(), found),
                                           x_all.device, store)
            comps, ys = base_components(model, extra, s, r)
            if store is not None and g < 3:        # the last stage's rows are nobody's candidates
                store[idx.cpu()] = project(s, ys).cpu()
            mem = head(ys, feats, r["q"][0])
            for j, sl in enumerate(group_slices(s)):
                sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                ideal += group_bits(r["x"][:, sl], r["q"][:, sl], sub, mem[j]).double().sum()
                fm += group_bits(r["x"][:, sl], r["q"][:, sl], sub, None).double().sum()
                if coded:
                    written += code_group(r["x"][:, sl], r["q"][:, sl], sub, mem[j], s, g, i, j)
            del ctx, r, feats, comps, ys, mem, sub
        del built
    return {"ideal": ideal.item(), "fm": fm.item(), "rows": grids.n, **({"coded": written} if coded else {})}


def mixture_lists(sub: list, mem: tuple | None) -> tuple[list, list, list]:
    """The coder's lists (means, scales, probabilities; each flattened) of one group's mixture: the base components
    and the memory's (the same weights as group_bits)."""
    logits = torch.stack([c[2] for c in sub], -1)
    means = [c[0] for c in sub]
    scales = [c[1] for c in sub]
    if mem is not None:
        m_means, width, logit, logw = mem
        logits = torch.cat([logits, logit[..., None] + logw[:, None, :]], -1)
        means += [m_means[:, k] for k in range(m_means.shape[1])]
        scales += [width] * m_means.shape[1]
    probs = torch.softmax(logits, -1)
    return ([m.contiguous().view(-1) for m in means], [s.contiguous().view(-1) for s in scales],
            [probs[..., k].contiguous().view(-1) for k in range(probs.shape[-1])])


def code_group(x, q, sub: list, mem: tuple | None, stream: str, g: int, i: int, j: int) -> int:
    """Bits FCGS's arithmetic coder writes for one group's symbols of a piece of rows (one file per piece).

    Written with gsclab.fcgs_dict.encode_mixed_chunks (2026-12-22, value-neutral): FCGS's encoder_gaussian_mixed_chunk
    byte for byte (the same files and bit counts, CODER_CHUNK symbols a file), with the CDF table built a group of the
    coder's runs at a time instead of a whole file's, up to four at once. FCGS's tables grow with the file's span of
    levels (E077's FM evaluation at lambda 1e-4 ran out of 3.5 GB on a 954-level file, 12-21); here a mixture with
    E084's 64 memory components holds the same at most about 160 MiB of table as one with FCGS's three."""
    import tempfile

    from .fcgs_dict import encode_mixed_chunks

    means, scales, probs = mixture_lists(sub, mem)
    with tempfile.TemporaryDirectory() as folder:
        return encode_mixed_chunks(x.contiguous().view(-1), means, scales, probs, q.contiguous().view(-1), folder,
                                   f"{stream}_{g}_{i}_{j}", CODER_CHUNK)


def evaluate(model, extras: dict, heads: dict, scenes: list[Path], arm: str, cfg: dict, coded: bool = False,
             first_part_only: bool = False, peaks: bool = False, store=None) -> dict:
    """{scene: per stream the bits of part_bits summed over the scene's parts, "gaussians"; with `peaks`, the
    largest of its parts' peaks of GPU memory ("peak_gib")}. With `store` (gsclab.scene_store): the scenes it holds
    are not measured again, the others are kept in it."""
    out = {}
    for ply in scenes:
        if store is not None and store.has(ply):
            continue
        xyz, fea, count = parts_of(ply, device="cpu")
        parts = [part_bits(model, extras, heads, xyz, fea, k, arm, cfg, f"{scene_id(ply)}/{k}", coded, peaks)
                 for k in range(1 if first_part_only else count)]
        out[scene_id(ply)] = {s: {key: sum(p[s][key] for p in parts) for key in parts[0][s]} for s in STREAMS}
        out[scene_id(ply)]["gaussians"] = sum(p["gaussians"] for p in parts)
        if peaks:
            out[scene_id(ply)]["peak_gib"] = max(p["peak_gib"] for p in parts)
        if store is not None:
            store.keep(ply, out[scene_id(ply)])
        del xyz, fea
        torch.cuda.empty_cache()
    return out if store is None else store.records_of(scenes)


def _lazy_features(symbols, q, found: dict, offsets, device, store):
    """(a, b) -> candidate_features of rows a:b of a piece (for MemoryHead's passes)."""
    def make(a: int, b: int) -> dict:
        return candidate_features(symbols, q, {k: v[a:b] for k, v in found.items()}, offsets[a:b], device, store)
    return make


@torch.no_grad()
def decode_check(model, extras: dict, heads: dict, p: dict, arm: str, cfg: dict, part_key: str) -> dict:
    """Code every stream of one prepared part with the arm's mixture and decode it as a decoder can (gsclab.fcgs_dict.
    decode_check's order: fea, feq, geo; stages; pieces of rows; channel groups), the decoder rebuilding every
    context from what it has decoded: the grids, the channel prefix, FM's query and the memory's candidates (their
    positions are known before the attributes; their symbols are the decoded ones of the earlier stages). Per
    stream: whether the decoded symbols equal the coded ones, whether the decoder's memory features equalled the
    encoder's, and the bytes written."""
    import tempfile

    from model.encodings_cuda import decoder_gaussian_mixed_chunk, encoder_gaussian_mixed_chunk

    from .fcgs_dict import _decode_fea_colours

    dec = dict(p)
    dec["lat_q"], dec["fe_q"], dec["geo_q"] = (torch.zeros_like(p[k]) for k in ("lat_q", "fe_q", "geo_q"))
    dec["fe_final"] = torch.zeros_like(p["fe_final"])
    feq_rows = p["mask_feq"].nonzero()[:, 0]
    out = {}
    with tempfile.TemporaryDirectory() as folder:
        for s in STREAMS:
            hyper, x, q = _stream_tensors(p, s)
            q = torch.ones_like(x) if q is None else q
            xdec = torch.zeros_like(x)
            dec[{"fea": "lat_q", "feq": "fe_q", "geo": "geo_q"}[s]] = xdec
            enc_grids, dec_grids = Grids(model, p, s), Grids(model, dec, s)
            pos = Positions(enc_grids.xyz, enc_grids.cum)
            groups = channel_groups(s)
            stores = [torch.zeros(candidate_rows(enc_grids.cum), len(groups), CONTENT_DIM, dtype=torch.float16)
                      for _ in range(2)] if content_of(arm) else [None, None]           # on the CPU, as part_bits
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
                    rng = candidates_rng(int(cfg["seed"]), f"{part_key}/{g}/{i}", s)
                    found = find(pos, rows.cpu().numpy(), arm, cfg["candidates"], rng)
                    feats = [None, None]
                    if found is not None:
                        offsets = pos.offsets(rows.cpu().numpy(), found)
                        # each view's features made pass by pass (two views of a whole piece's features did not
                        # fit in 4 GB): the same features; compared pass by pass
                        feats = [_lazy_features(v, q[0], found, offsets, x.device, st)
                                 for v, st in zip((x, xdec), stores)]
                        for a in range(0, len(rows), EVAL_ROWS):
                            f0, f1 = (f(a, min(a + EVAL_ROWS, len(rows))) for f in feats)
                            feats_equal &= all(torch.equal(f0[k], f1[k]) for k in f0)
                            del f0, f1
                    for j, cols in enumerate(groups):
                        cols_t = torch.tensor(cols, device=x.device)
                        views = ({"ctx": ctx[0], "hyper": hyper[rows], "x": x[rows], "q": q[rows]},
                                 {"ctx": ctx[1], "hyper": hyper[rows], "x": xdec[rows], "q": q[rows]})
                        lists = []
                        for view, (r, f) in enumerate(zip(views, feats)):
                            comps, ys = base_components(model, extras[s], s, r)
                            if stores[view] is not None and g < 3:      # group j's projection (this view's prefix)
                                proj = ys[j] @ content_projection(s, j).to(ys[j].device)
                                stores[view][rows.cpu(), j] = content_value(proj).cpu()
                            mem = heads[s](ys, f, r["q"][0])[j]
                            sub = [(m[:, cols_t], sc[:, cols_t], lg[:, cols_t]) for m, sc, lg in comps]
                            lists.append(mixture_lists(sub, mem))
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
                      "memory_equal": bool(feats_equal), "bytes": written / 8, "files": n_files}
    out["colours_equal"] = bool(torch.equal(dec["fe_final"], p["fe_final"]))
    return out


# ---------------------------------------------------------------- one run

def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    return cfg


CHECKPOINT_FREE = ("final_eval", "mode")    # config keys a finished training's checkpoint may differ in


def finished(out: Path, cfg: dict, device="cuda") -> dict | None:
    """The run's checkpoint if its training ended before (checkpoint.pt is written once, after the last step), so
    that a run stopped in its final evaluation evaluates again without training again (2026-12-16: M seed 0's ran
    out of memory after its 20,000 steps). Its config must be the run's (but CHECKPOINT_FREE)."""
    path = out / "checkpoint.pt"
    if not path.exists():
        return None
    state = torch.load(path, map_location=device, weights_only=False)
    differ = sorted(k for k in set(cfg) | set(state["cfg"])
                    if k not in CHECKPOINT_FREE and cfg.get(k) != state["cfg"].get(k))
    if differ:
        raise ValueError(f"{path}: its config differs from this run's in {differ}")
    return state


# Steps between two saves of a training's state (resume.pt); 0: off. Off unless a run's config sets resume_every:
# the plan's 12-19 rule puts resuming only into new loops where a continued and a stopped-and-resumed run are shown
# to give bit-identical weights, never into running or registered experiments (E084-E089 restart a stopped run from
# step 1, as registered). This loop's resume draws anew after the resume point, so it cannot pass that check; and
# E085's S is paired with E084's M by its draws (the same rows in the same order for the same seed).
RESUME_EVERY = 0


def resume_seed(seed: int, start: int) -> int:
    """The seed of the buffer's draws and of the batches of a training that starts at step `start` (from step 1:
    the run's own seed, as before resuming existed)."""
    return seed if start == 1 else seed * 1_000_003 + start


def _iteration(line: str) -> int | None:
    """A metrics.jsonl line's iteration (0 without one), None if it is not a whole record."""
    if not line.endswith("\n"):
        return None
    try:
        record = json.loads(line)
        return int(record.get("iteration", 0))
    except (ValueError, TypeError, AttributeError):
        return None


class Resume:
    """A training's state, saved every `every` steps to out/resume.pt, so that a training the machine stops (E085's
    S seed 0 on 2026-12-20: refused pinned memory at step 39,400 of 40,000, 27.6 h of training lost; a reboot stops
    every queue) goes on from its last save when its queue tries it again, instead of from step 1. resume.pt goes
    once checkpoint.pt is written (the last step is never saved here). Off by default (RESUME_EVERY: the plan's rule);
    with it off, the training only sets aside an earlier attempt's metrics.jsonl and resume.pt.

    Restored exactly: the heads, the optimiser, the schedule and the training's seconds. Not restored: the buffer's
    parts and the draws, which start again from resume_seed(seed, step + 1): after a resume the rows are new draws
    from the same distribution, so the run is not bit-identical to an uninterrupted one. metrics.jsonl keeps its
    records up to the saved step (the stopped attempt's whole file stays beside it as
    metrics.stopped_<step>_<unix time>.jsonl; so does an earlier attempt's, step 0, when a run starts from step 1
    over it). Each resume is listed in resumes.json."""

    def __init__(self, out: Path, cfg: dict, every: int = RESUME_EVERY):
        self.out, self.cfg, self.every = Path(out), cfg, int(every)
        self.path = self.out / "resume.pt"

    def begin(self) -> dict | None:
        """The saved state (its config must be this run's but CHECKPOINT_FREE), or None; metrics.jsonl cut to it.
        Before the training opens metrics.jsonl. With resuming off (every 0), a resume.pt left by an earlier attempt
        is set aside (resume.unused_<unix time>.pt) and the training starts from step 1."""
        state = None
        if self.path.exists() and self.every <= 0:
            aside = self.out / f"resume.unused_{int(time.time())}.pt"
            os.replace(self.path, aside)
            print(f"[resume] {self.path}: resuming is off for this run (resume_every 0); set aside as {aside.name}, "
                  f"the training starts from step 1", flush=True)
        if self.path.exists():
            state = torch.load(self.path, map_location="cpu", weights_only=False)
            differ = sorted(k for k in set(self.cfg) | set(state["cfg"])
                            if k not in CHECKPOINT_FREE and self.cfg.get(k) != state["cfg"].get(k))
            if differ:
                raise ValueError(f"{self.path}: its config differs from this run's in {differ}")
        step = int(state["step"]) if state is not None else 0
        metrics = self.out / "metrics.jsonl"
        if metrics.exists():
            text = metrics.read_text()
            lines = text.splitlines(keepends=True)
            keep = [line for line in lines if (it := _iteration(line)) is not None and it <= step]
            if len(keep) != len(lines):
                (self.out / f"metrics.stopped_{step}_{int(time.time())}.jsonl").write_text(text)
                tmp = self.out / "metrics.jsonl.tmp"
                tmp.write_text("".join(keep))
                os.replace(tmp, metrics)
        if state is not None:
            log = self.out / "resumes.json"
            past = json.loads(log.read_text()) if log.exists() else []
            past.append({"step": step, "seconds": int(state["seconds"]),
                         "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime())})
            log.write_text(json.dumps(past, indent=1) + "\n")
            print(f"[resume] {self.out}: from step {step} ({int(state['seconds'])} s of training)", flush=True)
        return state

    @staticmethod
    def restore(state: dict | None, heads: dict, optimiser, schedule) -> tuple[int, int]:
        """(the first step to train, the seconds trained before it); the state into the heads and the optimiser."""
        if state is None:
            return 1, 0
        for s, h in heads.items():
            h.load_state_dict(state["heads"][s])
        optimiser.load_state_dict(state["optimiser"])
        schedule.load_state_dict(state["schedule"])
        return int(state["step"]) + 1, int(state["seconds"])

    def save(self, step: int, heads: dict, optimiser, schedule, seconds: int):
        """After step `step` (its records logged): every `every` steps, but not the last (checkpoint.pt's); never
        with resuming off."""
        if self.every <= 0 or step % self.every or step >= int(self.cfg["steps"]):
            return
        tmp = self.out / "resume.pt.tmp"
        torch.save({"cfg": self.cfg, "step": step, "seconds": int(seconds),
                    "heads": {s: h.state_dict() for s, h in heads.items()},
                    "optimiser": optimiser.state_dict(), "schedule": schedule.state_dict()}, tmp)
        os.replace(tmp, self.path)

    def done(self):
        """After checkpoint.pt."""
        self.path.unlink(missing_ok=True)


def last_seconds(out: Path) -> int:
    """The training's seconds as its metrics.jsonl's last training record has them (the checkpoints written before
    2026-12-16 do not keep them; the last record comes before the last step's curve evaluation)."""
    lines = (out / "metrics.jsonl").read_text().splitlines()
    return max(json.loads(line)["seconds"] for line in lines if line.strip() and '"seconds"' in line)


def run(cfg: dict) -> dict:
    arm, seed, out = cfg["arm"], int(cfg["seed"]), Path(cfg["data.model_path"])
    torch.manual_seed(seed)
    model, extras = base(seed)
    heads = heads_of(arm, seed, cfg)
    scenes = splits()
    info = {"arm": arm, "lam": 0.0004, "seed": seed,
            "head_parameters": {s: sum(p.numel() for p in h.parameters()) for s, h in heads.items()}}
    # rows per piece of the backward: the content form keeps a key MLP's activations per channel group (4 for fea),
    # so it takes smaller pieces; the gradients add up to the same total either way
    info["train_chunk"] = cfg.get("train_chunk_content", cfg["train_chunk"]) if content_of(arm) else cfg["train_chunk"]
    state = finished(out, cfg)
    if state is None:
        info["train_seconds"] = train(cfg, model, extras, heads, scenes, out, info["train_chunk"])
    else:
        for s, h in heads.items():
            h.load_state_dict(state["heads"][s])
        info.update(resumed=True,
                    train_seconds=state["train_seconds"] if "train_seconds" in state else last_seconds(out))
        del state
    for h in heads.values():
        h.eval()
    torch.cuda.empty_cache()
    if cfg["final_eval"]:                       # every dev scene, every part (ideal bits); never a test scene here
        info["dev"] = evaluate(model, extras, heads, scenes["dev"], arm, cfg, peaks=True)
    return info


def train(cfg: dict, model, extras: dict, heads: dict, scenes: dict, out: Path, chunk: int) -> int:
    """The heads' training (metrics.jsonl: the curve; resume.pt every resume_every steps if set, `Resume`; checkpoint.pt at
    the end); its seconds. Everything it puts on the GPU is gone when it returns (the final evaluation follows in
    the same process)."""
    arm, seed = cfg["arm"], int(cfg["seed"])
    trainable = [p for h in heads.values() for p in h.parameters()]
    optimiser = torch.optim.Adam(trainable, lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg["steps"], eta_min=cfg["lr"] * 0.01)
    resume = Resume(out, cfg, cfg.get("resume_every", RESUME_EVERY))
    start, before = resume.restore(resume.begin(), heads, optimiser, schedule)
    metrics = (out / "metrics.jsonl").open("a")

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    buffer = MemoryBuffer(scenes["train"], cfg["buffer_parts"], resume_seed(seed, start), cfg["keep"], arm,
                          cfg["candidates"])
    generator = torch.Generator().manual_seed(resume_seed(seed, start))
    while len(buffer.parts) < cfg["buffer_parts"]:
        buffer.refresh(model, extras)
    buffer.start(cfg["batch"], generator, pin=True)
    t0 = time.time() - before
    for step in range(start, cfg["steps"] + 1):
        if step % cfg["refresh_every"] == 0:
            buffer.refresh(model, extras)
        rows, gaussians = buffer.next()
        optimiser.zero_grad(set_to_none=True)
        sums = torch.zeros(2, len(STREAMS), dtype=torch.float64, device="cuda")     # bits, FM's bits (on the GPU)
        for si, s in enumerate(STREAMS):        # one piece's graph at a time; the gradients add up to the total's
            rb = rows[s]
            n = rb["x"].shape[0]
            if n == 0:
                continue
            # the stream's rows on the GPU, and FM's frozen components and representations of them, once for the
            # batch (the pieces slice them)
            r_all = rows_of(rb, slice(0, n), "cuda")
            comps_all, ys_all = base_components(model, extras[s], s, r_all)
            for a in range(0, n, chunk):
                sl = slice(a, min(a + chunk, n))
                r = {k: v[sl] for k, v in r_all.items()}
                fm_part = ([tuple(t[sl] for t in c) for c in comps_all], [y[sl] for y in ys_all])
                f = feats_of(rb, sl, "cuda")
                b = rows_bits(model, extras[s], heads[s], s, r, f, base=fm_part).sum() / gaussians
                b.backward()
                sums[0, si] += b.detach().double() * gaussians
                if step % cfg["log_every"] == 0:
                    with torch.no_grad():
                        sums[1, si] += rows_bits(model, extras[s], heads[s], s, r, None, memory=False,
                                                 base=fm_part).double().sum()
            del r_all, comps_all, ys_all
        step_sums = sums.cpu()                  # the step's one wait for the GPU (and its check)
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
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}     # since the start
            record.update({f"bits_{s}": bits[s] / gaussians for s in STREAMS})
            record.update({f"saving_{s}": 100.0 * (1 - bits[s] / fm_bits[s]) for s in STREAMS if fm_bits[s] > 0})
            log(record)
        if step % cfg["dev_every"] == 0 or step == cfg["steps"]:
            dev = evaluate(model, extras, heads, scenes["dev"][: cfg["dev_scenes"]], arm, cfg, first_part_only=True)
            ideal = sum(v[s]["ideal"] for v in dev.values() for s in STREAMS)
            fm = sum(v[s]["fm"] for v in dev.values() for s in STREAMS)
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


def trained_heads(cfg: dict) -> tuple:
    """(model, extras, heads) of a finished run (checkpoint=<its checkpoint.pt>), frozen."""
    model, extras = base(int(cfg["seed"]))
    heads = heads_of(cfg["arm"], int(cfg["seed"]), cfg)
    state = torch.load(cfg["checkpoint"], map_location="cuda", weights_only=False)
    for s, h in heads.items():
        h.load_state_dict(state["heads"][s])
        h.eval()
        for prm in h.parameters():
            prm.requires_grad_(False)
    return model, extras, heads


def test(cfg: dict) -> dict:
    """mode=test: the trained arm on the 100 test scenes, every part, ideal bits (with the memory and FM's own) and
    the bits FCGS's arithmetic coder writes for the arm's mixture."""
    model, extras, heads = trained_heads(cfg)
    scenes = splits()["test"]
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"test scenes missing: {missing}"
    return {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "checkpoint": cfg["checkpoint"],
            "test": evaluate(model, extras, heads, scenes, cfg["arm"], cfg, coded=True, peaks=True)}


def decode_checks(cfg: dict) -> dict:
    """mode=decode_check: the arm's mixture coded and decoded on the first part of the first `dev_scenes` dev
    scenes; before the test runs. `decode_rows` (default a whole part) takes the part's first rows only: the trial's
    small part (a whole 1M-Gaussian part holds the encoder's and the decoder's arrays and grids at once: E069's took
    5.26 GiB, so the phase-2 checks reserve 8 GB as E069's did)."""
    model, extras, heads = trained_heads(cfg)
    rows = min(int(cfg.get("decode_rows", fb.STEP)), fb.STEP)
    out = {}
    for ply in splits()["dev"][: cfg["dev_scenes"]]:
        xyz, fea, _ = parts_of(ply, device="cpu")
        p = prepare(model, xyz[:rows].cuda(), fea[:rows].cuda())
        out[scene_id(ply)] = decode_check(model, extras, heads, p, cfg["arm"], cfg, f"{scene_id(ply)}/0")
        del p
        torch.cuda.empty_cache()
    ok = all(v[s]["symbols_equal"] and v[s]["context_equal"] and v[s]["memory_equal"]
             for v in out.values() for s in STREAMS) and all(v["colours_equal"] for v in out.values())
    return {"arm": cfg["arm"], "lam": 0.0004, "seed": int(cfg["seed"]), "all_equal": ok, "rows": rows, "dev": out}


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues)."""
    import os

    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    mode = cfg.get("mode", "train")
    info = {"train": run, "test": test, "decode_check": decode_checks}[mode](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
