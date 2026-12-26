"""E091 (docs/experiments/E091_fcgs_error_memory.md): the readers of gsclab.fcgs_error_memory, trained and measured.

FM (E069, lambda 4e-4) and M (E084's head, 40,000 steps) are frozen, so what they give for a row never changes: it is computed
once and kept. One mode per stage (configs/fcgs/e091.yaml; the seed is FM's, M's and the readers'):

    mode=rows   split=train|dev: per scene (train: one part drawn per scene; dev: every part) a file of `rows` drawn rows per
                stream with everything a reader reads (fcgs_error_memory.features, packed) and their symbols; files that exist
                are kept, so a stopped run goes on;
    mode=train  every arm of `arms` (e.g. E.net, V.net) side by side on the same batches, Adam on the ideal bits; at the end the
                bits of FM, M and every arm on dev's row files (results.json) and the readers (checkpoint.pt). Stopped, it goes
                on from its last save with the same bits (gsclab.exact_resume);
    mode=scenes FM, M and the arms of a checkpoint on every row of every part of a scene set (dev, heldout100f), stage by stage
                as the decoder would (E084's pieces), ideal bits and, with coded=true, the bits FCGS's arithmetic coder writes.
"""
from __future__ import annotations

import hashlib
import io
import itertools
import json
import math
import os
import queue
import random
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

from . import fcgs_bridge as fb
from . import fcgs_memory_train as T
from .exact_resume import ExactResume
from .fcgs_coded_sizes import Sizes, intervals, spans
from .fcgs_dict import CODER_CHUNK, _rows, _stream_tensors, fcgs_components
from .fcgs_entropy import Grids, prepare
from .fcgs_error_memory import (KEEP, STREAMS, Columns, Kept, Reader, features, in_steps, mixture_bits, model_mixture,
                                moments, pack, unpack)
from .fcgs_memory import NEAR, Positions, candidate_features, group_bits, group_slices
from .fcgs_train import parts_of, scene_id, splits

ROOT = Path(__file__).resolve().parents[2]
E084 = ROOT / "outputs" / "E084" / "phase1" / "lmb0.0004"
PIECE = 2048                           # rows per piece: E084's eval_chunk (its pieces decide the coder's files)
MOMENT_CHUNK = 8192                    # rows per piece where only FM's components are needed
AGAIN = 75                             # the exit status of a run that gave way (ops/give_way.py)


def frozen(seed: int) -> tuple:
    """(model, extras, M's heads) of the seed, frozen (fcgs_memory_train.trained_heads)."""
    cfg = yaml.safe_load((ROOT / "configs" / "fcgs" / "e084.yaml").read_text())
    return T.trained_heads({**cfg, "arm": "M", "seed": seed, "checkpoint": str(E084 / f"M_seed{seed}_40k" / "checkpoint.pt")})


# ---------------------------------------------------------------- the row files

def draw_of(seed: int, sid: str, count: int) -> tuple[int, torch.Generator]:
    """The part a training scene gives (of `count`) and the generator of its rows, by the seed and the scene."""
    h = int(hashlib.sha256(f"E091/{seed}/{sid}".encode()).hexdigest()[:15], 16)
    return h % count, torch.Generator().manual_seed(h % (2 ** 62))


@torch.no_grad()
def drawn_rows(model, extras: dict, heads: dict, xyz, fea, part: int, rows: int, generator: torch.Generator) -> dict:
    """Per stream of one part, `rows` coded rows drawn uniformly: the packed features and symbols of those with a memory, and
    FM's bits on the live channels of the others (stage 0). FM runs on the drawn rows and on their candidates only."""
    sl = slice(part * fb.STEP, (part + 1) * fb.STEP)
    whole = T.parked(prepare(model, xyz[sl].cuda(), fea[sl].cuda()))
    torch.cuda.empty_cache()
    out = {}
    for s in STREAMS:
        p = T.stream_view(whole, s)
        grids = Grids(model, p, s)
        dev, cum = grids.xyz.device, [int(c) for c in grids.cum]
        col = Columns(s, dev)
        _, x_all, q_all = _stream_tensors(p, s)
        q = torch.ones(x_all.shape[1], device=dev) if q_all is None else q_all[0].float()
        ql = q[col.live]
        drawn = torch.randperm(grids.n, generator=generator)[:rows].sort().values                   # in the coding order
        pos = Positions(grids.xyz, cum)
        mem_rows = drawn[drawn >= cum[1]]
        found = pos.near(mem_rows.numpy(), NEAR)
        assert found["valid"].all(), (s, cum)
        offsets = pos.offsets(mem_rows.numpy(), found)
        need = torch.from_numpy(np.unique(found["i"]))
        kept = Kept(T.candidate_rows(cum), len(col.live), dev)
        pieces, xs, fm0, sums = [], [], torch.zeros((), dtype=torch.float64, device=dev), torch.zeros(4, dtype=torch.float64, device=dev)
        for g in range(4):
            lo, hi = cum[g], cum[g + 1]
            built = grids.build(g) if g > 0 and hi > lo else None

            def rows_r(idx: torch.Tensor) -> dict:
                ctx = grids.read(built, grids.xyz[idx]) if built is not None else grids.xyz.new_zeros(len(idx), 12 * grids.width)
                return _rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))

            mine = drawn[(drawn >= lo) & (drawn < hi)]
            for i in range(0, len(mine), PIECE):
                idx = mine[i: i + PIECE].to(dev)
                r = rows_r(idx)
                comps, ys = T.base_components(model, extras[s], s, r)
                x = torch.round(r["x"][:, col.live] / ql)
                if g == 0:
                    m, ls, lw = in_steps(comps, q, col.live)
                    fm0 += mixture_bits(x, m, ls.exp(), lw.exp()).double().sum()
                    continue
                at = slice(int((mem_rows < mine[i]).sum()), int((mem_rows <= mine[min(i + PIECE, len(mine)) - 1]).sum()))
                f, mem = features(s, col, heads[s], comps, ys, x_all, q, {k: v[at] for k, v in found.items()}, offsets[at], kept)
                for j, c in enumerate(group_slices(s)):                 # E084's own bits on every channel, for the check
                    sub = [(a[:, c], b[:, c], l[:, c]) for a, b, l in comps]
                    for t, mm in enumerate((None, mem[j])):
                        b = group_bits(r["x"][:, c], r["q"][:, c], sub, mm).double()
                        sums[2 * t] += b.sum()
                        sums[2 * t + 1] += b[:, col.own[j]].sum()
                pieces.append(pack(f))
                xs.append(x.to(torch.int16).cpu())
                del r, comps, ys, f, mem
            if g < 3:
                cand = need[(need >= lo) & (need < hi)]
                for i in range(0, len(cand), MOMENT_CHUNK):
                    idx = cand[i: i + MOMENT_CHUNK].to(dev)
                    r = rows_r(idx)
                    comps = [tuple(c) for c in fcgs_components(model, s, r)] + [extras[s](r)]
                    mu, ls = moments(*in_steps(comps, q, col.live))
                    kept.write(idx, slice(None), torch.round(r["x"][:, col.live] / ql), mu, ls)
                    del r, comps
            del built
        out[s] = {"f": {k: torch.cat([pc[k] for pc in pieces]) for k in pieces[0]}, "x": torch.cat(xs), "fm0": fm0.item(),
                  "part_rows": grids.n, "drawn": len(drawn),
                  "e084_bits": dict(zip(("fm_all", "fm_live", "m_all", "m_live"), sums.tolist()))}
        del p, grids, x_all, q_all, kept, pos
        torch.cuda.empty_cache()
    return out


def row_files(cfg: dict, split: str) -> list[tuple[Path, Path, int | None]]:
    """[(file, ply, part)] of a split for the config's seed: dev's files one per part (part None until its scene is read)."""
    folder = Path(cfg["rows_dir"]) / f"seed{int(cfg['seed'])}" / split
    return [(folder / scene_id(p), p, None) for p in splits()[split][: cfg.get("scenes") or None]]


def make_rows(cfg: dict) -> dict:
    model, extras, heads = frozen(int(cfg["seed"]))
    done, t0, way = 0, time.time(), guest(cfg)
    for base, ply, _ in row_files(cfg, cfg["split"]):
        mark = base.with_name(base.name + ".done")
        if mark.exists():
            continue
        if way is not None:
            way.check()
        t1, sid = time.time(), scene_id(ply)
        base.parent.mkdir(parents=True, exist_ok=True)
        xyz, fea, count = parts_of(ply, device="cpu")
        chosen, generator = draw_of(int(cfg["seed"]), sid, count)
        names = []
        for part in (range(count) if cfg["split"] == "dev" else [chosen]):
            res = drawn_rows(model, extras, heads, xyz, fea, part, int(cfg["rows"]), generator)
            f = base.with_name(f"{base.name}_{part}.pt")
            torch.save(res, f.with_suffix(".tmp"))
            f.with_suffix(".tmp").replace(f)
            names.append(f.name)
        mark.write_text(json.dumps({"files": names, "parts": count, "seconds": round(time.time() - t1, 1)}))
        done += 1
        off = max(abs(v["e084_bits"]["m_live"] - m_bits(v)) / v["e084_bits"]["m_live"] for v in res.values())
        print(f"[rows] {cfg['split']} {sid[:12]}: parts {names}, {time.time() - t1:.1f} s, M's bits off by {off:.1e}, "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        del res, xyz, fea
        torch.cuda.empty_cache()
    return {"split": cfg["split"], "seed": int(cfg["seed"]), "made": done, "seconds": round(time.time() - t0)}


@torch.no_grad()
def m_bits(v: dict, device="cuda", chunk: int = 4096) -> float:
    """M's bits on the live channels of one stream's packed rows (for the check against E084's group_bits)."""
    total, col = 0.0, None
    n = v["x"].shape[0]
    stream = {16: "fea", 48: "feq", 8: "geo"}[v["x"].shape[1]]
    col = Columns(stream, device)
    for i in range(0, n, chunk):
        f = unpack({k: t[i: i + chunk] for k, t in v["f"].items()}, device)
        x = v["x"][i: i + chunk].to(device).float()
        for j, here in enumerate(col.here):
            total += mixture_bits(x[:, here], *model_mixture(f, j, col)).double().sum().item()
    return total


# ---------------------------------------------------------------- training

BLOCK = 4 << 20                                                          # bytes of a file one thread moves at a time


def by_threads(move, size: int, threads: int, block: int) -> None:
    """move(at, end) of every `block` bytes of `size`, `threads` of them at once: the disk behind the 9p mount gives one reader 35-50 MB/s
    and four of them 130-140, one writer 30-45 and four 65-105 (2026-12-26), and the work on row files waits for little else."""
    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda at: move(at, min(at + block, size)), range(0, size, block)))


def loaded(path: Path, threads: int = 4, block: int = BLOCK) -> dict:
    """A row file, read by several threads."""
    size, fd = os.stat(path).st_size, os.open(path, os.O_RDONLY)
    held = bytearray(size)
    view = memoryview(held)

    def read(at: int, end: int) -> None:
        while at < end:
            got = os.preadv(fd, [view[at: end]], at)
            if not got:
                raise EOFError(f"{path} ends at {at}, not {size}")
            at += got

    try:
        by_threads(read, size, threads, block)
    finally:
        os.close(fd)
    return torch.load(io.BytesIO(held), weights_only=True, map_location="cpu")


def stored(item: dict, path: Path, threads: int = 4, block: int = BLOCK) -> None:
    """torch.save(item, path), written by several threads."""
    held = io.BytesIO()
    torch.save(item, held)
    view, fd = held.getbuffer(), os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)

    def write(at: int, end: int) -> None:
        while at < end:
            at += os.pwrite(fd, view[at: end], at)

    try:
        by_threads(write, len(view), threads, block)
    finally:
        os.close(fd)


def one_ahead(files: list[Path]):
    """The row files one after the other, the next one read while the last is worked on."""
    rest = iter(files)
    with ThreadPoolExecutor(1) as thread:
        waiting = deque(thread.submit(loaded, f) for f in itertools.islice(rest, 1))
        while waiting:
            item = waiting.popleft().result()
            waiting.extend(thread.submit(loaded, f) for f in itertools.islice(rest, 1))
            yield item


ALONE = threading.Lock()                                                # held while memory is pinned and while a CUDA graph is captured (gsclab.fcgs_passes.captured)


class RowBuffer:
    """The training rows of `size` scenes at a time; every `every` steps the oldest gives way to the next file of a seeded
    order (epochs of permutations), read ahead by a thread. What a step (0, 1, ...) sees depends on the step and the seed
    only, so a buffer made for step `first` gives what one made for step 0 gives from there on. After `start`, a second
    thread assembles the batches ahead (`next`: the same ones as `batch` gives, in pinned memory)."""

    def __init__(self, files: list[Path], size: int, every: int, seed: int, first: int = 0):
        self.size, self.every, self.seed, self.first = size, every, seed, first
        rng = random.Random(seed)

        def order():
            while True:
                yield from rng.sample(files, len(files))

        self.order = itertools.islice(order(), first // every, None)
        self.ahead: queue.Queue = queue.Queue(maxsize=3)
        self.stopped, self.error, self.batcher = threading.Event(), None, None
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        self.parts = [self._next(self.ahead) for _ in range(size)]

    def _read(self):
        try:
            for f in self.order:
                if not self._put(self.ahead, loaded(f)):
                    return
        except BaseException as e:            # noqa: BLE001 - handed over, raised in the main thread
            self.error = e

    def _put(self, line: queue.Queue, item) -> bool:
        while not self.stopped.is_set():
            try:
                line.put(item, timeout=1.0)
                return True
            except queue.Full:
                continue
        return False

    def _next(self, line: queue.Queue):
        while True:
            if self.error is not None:
                raise RuntimeError(f"the row reader failed: {self.error!r}") from self.error
            try:
                return line.get(timeout=1.0)
            except queue.Empty:
                if self.stopped.is_set():
                    raise RuntimeError("the row reader is closed") from None

    def batch(self, step: int, rows: int) -> dict:
        """{stream: packed features and "x", the symbols} of `rows` rows per stream, the same number from every buffered scene;
        to be asked step by step."""
        if step > self.first and step % self.every == 0:
            self.parts = self.parts[1:] + [self._next(self.ahead)]
        generator = torch.Generator().manual_seed((91000 + self.seed) * 10 ** 6 + step)
        out = {}
        for s in STREAMS:
            picks = [torch.randint(p[s]["x"].shape[0], (rows // self.size,), generator=generator) for p in self.parts]
            out[s] = {k: torch.cat([p[s]["f"][k][i] for p, i in zip(self.parts, picks)]) for k in self.parts[0][s]["f"]}
            out[s]["x"] = torch.cat([p[s]["x"][i] for p, i in zip(self.parts, picks)])
        return out

    def start(self, steps: int, rows: int) -> None:
        """The batches of the steps up to `steps` for `next`."""
        self.ready: queue.Queue = queue.Queue(maxsize=2)

        def assemble():
            try:
                for step in range(self.first, steps):
                    item = self.batch(step, rows)
                    if torch.cuda.is_available():
                        with ALONE:
                            item = T.pinned(item)
                    if not self._put(self.ready, item):
                        return
            except BaseException as e:        # noqa: BLE001 - handed over, raised in the main thread
                self.error = self.error or e

        self.batcher = threading.Thread(target=assemble, daemon=True)
        self.batcher.start()

    def next(self) -> dict:
        return self._next(self.ready)

    def close(self):
        self.stopped.set()
        for thread in (self.batcher, self.thread):
            if thread is not None:
                thread.join(timeout=60)


def reader_of(name: str, stream: str, seed: int, cfg: dict) -> Reader:
    """The reader of an arm "<E|V>.<form>"."""
    kind, form = name.split(".")
    assert kind in ("E", "V"), name
    return Reader(stream, form, kind == "E", seed=1000 * seed + STREAMS.index(stream), hidden=int(cfg["hidden"]),
                  rep=int(cfg["rep"]), emb=int(cfg["emb"]), heads=int(cfg["heads"]), key_dim=int(cfg["key_dim"]))


def in_parts(reader, f: dict, x: torch.Tensor, call, units: int = 12) -> list:
    """call(features, symbols) of a piece's rows, a part of the rows at a time where the reader computes more than `units` blocks at
    once: its memory grows with rows times blocks (one-channel blocks of feq: 48)."""
    parts = -(-len(reader.by_block.here) // units) if getattr(reader, "updates", False) else 1
    rows = -(-PIECE // parts)
    return [call({k: v[i:i + rows] for k, v in f.items()}, x[i:i + rows]) for i in range(0, len(x), rows)]


@torch.no_grad()
def file_bits(readers: dict, item: dict, device="cuda", chunk: int = PIECE, answers=None) -> dict:
    """{stream: {FM, M and every arm: bits on the live channels of the file's rows, by stage; and what scales them}}. `answers`: the
    way the readers are asked (gsclab.fcgs_passes.Answers; None: one after another, part by part)."""
    out = {}
    for s in STREAMS:
        v = item[s]
        col = Columns(s, device)
        tot = {}
        for i in range(0, v["x"].shape[0], chunk):
            f = unpack({k: t[i: i + chunk] for k, t in v["f"].items()}, device)
            x = v["x"][i: i + chunk].to(device).float()
            rows = {}
            for name, memory in (("FM", False), ("M", True)):
                rows[name] = sum(mixture_bits(x[:, here], *model_mixture(f, j, col, memory)).double().sum(-1)
                                 for j, here in enumerate(col.here))
            once = dict.fromkeys(per[s] for per in readers.values())
            if answers is None:
                each = {r: torch.cat(in_parts(r, f, x, r.bits)).double().sum(-1) for r in once}
            else:
                each = {r: bits.double().sum(-1) for r, (bits, _) in answers({r: r for r in once}, f, x, torch.ones(x.shape[1], device=device)).items()}
            rows.update({name: each[per[s]] for name, per in readers.items()})
            stage = torch.nn.functional.one_hot(f["stage"], 4).double()
            for name, b in rows.items():
                tot[name] = tot.get(name, 0) + b @ stage
        out[s] = {"bits": {k: t.tolist() for k, t in tot.items()}, "fm0": v["fm0"], "part_rows": v["part_rows"], "drawn": v["drawn"],
                  "e084_bits": v["e084_bits"]}
    return out


def dev_files(cfg: dict) -> dict[str, list[Path]]:
    """{dev scene: its row files} (`dev_scenes`: only the first ones, for the trial)."""
    out = {}
    for base, ply, _ in row_files({**cfg, "scenes": cfg.get("dev_scenes")}, "dev"):
        out[scene_id(ply)] = [base.parent / n for n in json.loads(base.with_name(base.name + ".done").read_text())["files"]]
    return out


def main_bits(record: dict, arm: str) -> float:
    """A file's main bits under an arm, scaled from the drawn rows to the part's."""
    return sum((sum(v["bits"][arm]) + v["fm0"]) * v["part_rows"] / v["drawn"] for v in record.values())


def guest(cfg: dict):
    """A run beside the queues (`give_way`: its own reservation's name) asks this whether one of them let go of the card, whose
    next job it would keep waiting (ops/give_way.py); it then exits with AGAIN, and ops/patient_run.sh starts it again."""
    if not cfg.get("give_way"):
        return None
    sys.path.insert(0, str(ROOT / "scripts" / "analysis" / "hand_probes" / "ops"))
    from give_way import GiveWay

    return GiveWay(str(cfg["give_way"]))


def fit(cfg: dict, readers: dict, out: Path, resume: ExactResume, device: str, passes=None, answers=None) -> int:
    """The arms' training, side by side on the same batches; its seconds. The loop repeats bit for bit, so a stopped one goes on
    from its last save (gsclab.exact_resume), and a guest beside the queues gives way to them between two steps. `passes`
    (gsclab.fcgs_passes.Passes): the way over a batch, a part of its rows at a time (None: the whole batch at once). `answers`: of `file_bits`, for the curve."""
    seed, steps, log_every, curve_every = (int(cfg[k]) for k in ("seed", "steps", "log_every", "curve_every"))
    every = list(dict.fromkeys(r for per in readers.values() for r in per.values()))                 # (arms may share a stream's reader)
    lr = float(cfg["lr"])
    groups = [([p for r in every for p in r.constants()], lr * float(cfg["constants_lr"])), ([p for r in every for p in r.network()], lr)]
    opt = torch.optim.Adam([{"params": p, "lr": rate} for p, rate in groups if p], fused=True)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t / steps)))      # to 1/100
    files = sorted((Path(cfg["rows_dir"]) / f"seed{seed}" / "train").glob("*.pt"))
    want = int(cfg["train_scenes"])
    assert len(files) == want, f"{len(files)} row files, not {want}"
    curve_items = [loaded(v[0]) for v in list(dev_files(cfg).values())[: int(cfg["curve_scenes"])]]
    saved = resume.begin()
    first, before, sums = 0, 0, None
    if saved is not None:
        for a, per in readers.items():
            for s, r in per.items():
                r.load_state_dict(saved["readers"][a][s])
        opt.load_state_dict(saved["optimiser"])
        schedule.load_state_dict(saved["schedule"])
        first, before = saved["step"], saved["seconds"]
        sums = None if saved["sums"] is None else saved["sums"].to(device)
        if passes is not None:
            passes.lost.copy_(saved["lost"])
        del saved
    metrics = (out / "metrics.jsonl").open("a")

    def log(record: dict):
        resume.check(record)
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    def curve(step: int):
        total = {k: 0.0 for k in ("FM", "M", *readers)}
        for item in curve_items:
            rec = file_bits(readers, item, device, answers=answers)
            for k in total:
                total[k] += main_bits(rec, k)
        line = {"iteration": step, **{f"test_dev_saving_{a}": 100 * (total["M"] - total[a]) / total["FM"] for a in readers},
                "seconds": round(time.time() - t0)}
        log(line)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0
        print(f"[train] {json.dumps(line)}; peak {peak:.2f} GiB", flush=True)

    buffer = RowBuffer(files, int(cfg["buffer_scenes"]), int(cfg["refresh_every"]), seed, first)
    buffer.start(steps, int(cfg["batch"]))
    way, t0 = guest(cfg), time.time() - before
    if metrics.tell() == 0:
        curve(0)
    elif answers is not None and curve_items:                           # a run that goes on: the measurement's graphs first here too (the training's then use their memory;
        file_bits(readers, curve_items[0], device, answers=answers)     # the other way round a run needs half as much again: 1.6 GiB, 2026-12-26)
    order = [(a, s) for s in STREAMS for a in readers]
    for step in range(first + 1, steps + 1):
        batch = buffer.next()
        if passes is None:
            opt.zero_grad(set_to_none=True)
            losses = []
            for s in STREAMS:
                x = batch[s].pop("x").to(device, non_blocking=True).float()
                f = unpack(batch[s], device)
                for a in readers:
                    loss = readers[a][s].bits(f, x).sum() / x.shape[0]
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(readers[a][s].parameters(), float(cfg["clip"]))
                    losses.append(loss.detach())
            now = torch.stack(losses).double()
        else:
            now = passes(batch).double()
        opt.step()
        schedule.step()
        sums = now if sums is None else sums + now
        if step % log_every == 0:
            mean = dict(zip(order, (sums / log_every).tolist()))
            if not all(np.isfinite(v) for v in mean.values()):
                raise FloatingPointError(f"step {step}: {mean}")
            lost = {f"lost_{a}_{s}": n for (a, s), n in zip(order, passes.lost_of()) if n} if passes is not None else {}
            if any(n > max(10, step // 1000) for n in lost.values()):
                raise FloatingPointError(f"step {step}: {lost}")
            log({"iteration": step, **{f"bits_{a}_{s}": mean[a, s] for a in readers for s in STREAMS}, **lost, "seconds": round(time.time() - t0)})
            sums = None
        if step % curve_every == 0 or step == steps:
            curve(step)
        gone = way.gone() if way is not None and step % 10 == 0 and step < steps else []
        if resume.due(step, steps) or gone:
            os.fsync(metrics.fileno())
            resume.save(step, round(time.time() - t0),
                        {"readers": states(readers), "optimiser": opt.state_dict(), "schedule": schedule.state_dict(),
                         "sums": None if sums is None else sums.cpu(), **({} if passes is None else {"lost": passes.lost.cpu()})})
        if gone:
            print(f"giving way after step {step}: {', '.join(gone)} let go of the card", flush=True)
            buffer.close()
            sys.exit(AGAIN)
    buffer.close()
    seconds = round(time.time() - t0)
    torch.save({"readers": states(readers), "cfg": cfg, "key": resume.key, "train_seconds": seconds}, out / "checkpoint.pt")
    resume.done()
    metrics.close()
    return seconds


def states(readers: dict) -> dict:
    return {a: {s: r.state_dict() for s, r in per.items()} for a, per in readers.items()}


def train(cfg: dict) -> dict:
    """mode=train: the arms' training (`fit`), then every arm on dev's row files."""
    seed, out = int(cfg["seed"]), Path(cfg["data.model_path"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    arms = [a.strip() for a in str(cfg["arms"]).split(",")]
    torch.manual_seed(seed)
    readers = {a: {s: reader_of(a, s, seed, cfg).to(device) for s in STREAMS} for a in arms}
    resume = ExactResume(out, cfg, int(cfg["save_every"]))
    ended = resume.finished()
    if ended is None:
        seconds = fit(cfg, readers, out, resume, device)
    else:                                                               # stopped in the measurement below
        seconds = ended["train_seconds"]
        for a, per in readers.items():
            for s, r in per.items():
                r.load_state_dict(ended["readers"][a][s])
    return {"seed": seed, "arms": arms, "train_seconds": seconds, "parameters": {a: {s: sum(p.numel() for p in r.parameters())
            for s, r in per.items()} for a, per in readers.items()}, "dev_rows": measure_rows(readers, cfg, device),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if device == "cuda" else 0, **resume.summary()}


def measure_rows(readers: dict, cfg: dict, device: str, answers=None) -> dict:
    """{dev scene: [file_bits of every part]}."""
    of = dev_files(cfg)
    items = one_ahead([f for files in of.values() for f in files])
    return {sid: [file_bits(readers, next(items), device, answers=answers) for _ in files] for sid, files in of.items()}


def load_readers(path: str, arms: list[str], device="cuda") -> dict:
    state = torch.load(path, map_location="cpu", weights_only=False)
    out = {}
    for a in arms:
        out[a] = {s: reader_of(a, s, int(state["cfg"]["seed"]), state["cfg"]) for s in STREAMS}
        for s, r in out[a].items():
            r.load_state_dict(state["readers"][a][s])
            r.to(device).eval().requires_grad_(False)
    return out


# ---------------------------------------------------------------- whole scenes, as the decoder goes

def rounded(f: dict) -> dict:
    """Features rounded to the types the row files keep and back: what the readers were trained on."""
    ints = ("top", "gap", "stage")
    return {k: v.to(KEEP.get(k, torch.float32)).to(torch.int64 if k in ints else torch.float32) for k, v in f.items()}


def group_lists(col: Columns, j: int, q: torch.Tensor, sub: list, mem: tuple, got: tuple) -> tuple[list, list, list]:
    """The coder's (means, scales, probabilities) lists of channel group j, each flattened: M's mixture (its lists padded with
    components of weight 0), and on the live channels the reader's, in the symbols' units (q [n, c] the group's steps)."""
    means, scales, probs = (torch.stack(t, -1) for t in zip(*[(m, s, l) for m, s, l in _m_components(sub, mem)]))
    extra = got[0].shape[-1] - means.shape[-1]
    if extra:
        means = torch.cat([means, means.new_zeros(*means.shape[:2], extra)], -1)
        scales = torch.cat([scales, scales.new_ones(*scales.shape[:2], extra)], -1)
        probs = torch.cat([probs, probs.new_zeros(*probs.shape[:2], extra)], -1)
    own = col.own[j]
    means[:, own], scales[:, own], probs[:, own] = got[0] * q[:, own, None], got[1] * q[:, own, None], got[2]
    return tuple([t[..., k].contiguous().view(-1) for k in range(t.shape[-1])] for t in (means, scales, probs))


def _m_components(sub: list, mem: tuple | None):
    """M's components of one group (None: FM's alone) as (mean, scale, probability) [n, c] each (fcgs_memory_train.mixture_lists' numbers)."""
    if mem is None:
        probs = torch.softmax(torch.stack([c[2] for c in sub], -1), -1)
        yield from ((c[0], c[1], probs[..., k]) for k, c in enumerate(sub))
        return
    m_means, width, logit, logw = mem
    probs = torch.softmax(torch.cat([torch.stack([c[2] for c in sub], -1), logit[..., None] + logw[:, None, :]], -1), -1)
    for k, c in enumerate(sub):
        yield c[0], c[1], probs[..., k]
    for k in range(m_means.shape[1]):
        yield m_means[:, k], width, probs[..., len(sub) + k]


def searched(pos: Positions, cum: list[int], ahead: int = 2, wanted=None):
    """(stage, rows, their candidates, the offsets) of every piece of a stream in the coding order. A thread searches the next
    pieces' candidates (on the CPU; the positions are known from the start) while the GPU works on the last one. A piece whose first
    row is not `wanted`(stage, row) comes without them (None, None)."""
    pieces = iter([(g, np.arange(i, min(i + PIECE, cum[g + 1]))) for g in range(4) for i in range(cum[g], cum[g + 1], PIECE)])

    def search(g, rows):
        if wanted is not None and not wanted(g, int(rows[0])):
            return g, rows, None, None
        found = pos.near(rows, NEAR)
        return int(found["stage"][0]), rows, found, pos.offsets(rows, found)

    with ThreadPoolExecutor(1) as thread:
        waiting = deque(thread.submit(search, *piece) for piece in itertools.islice(pieces, ahead))
        while waiting:
            done = waiting.popleft().result()
            waiting.extend(thread.submit(search, *piece) for piece in itertools.islice(pieces, 1))
            yield done


@torch.no_grad()
def stream_bits(model, extra, head, readers: dict, p: dict, s: str, coded: list[str]) -> dict:
    """FM's, M's and every arm's bits of one stream of a part: ideal (E084's group_bits for FM and M; the live channels of an arm
    by mixture_bits, the others M's) and, for the names in `coded`, what FCGS's coder writes (one file per piece of rows and
    channel group, as fcgs_memory_train.code_group's; counted by fcgs_coded_sizes, to the bit)."""
    grids = Grids(model, p, s)
    dev, cum = grids.xyz.device, [int(c) for c in grids.cum]
    col = Columns(s, dev)
    _, x_all, q_all = _stream_tensors(p, s)
    q = torch.ones(x_all.shape[1], device=dev) if q_all is None else q_all[0].float()
    kept = Kept(T.candidate_rows(cum), len(col.live), dev)
    ideal = {k: torch.zeros((), dtype=torch.float64, device=dev) for k in ("FM", "M", *readers)}
    sizes, stage, built = Sizes(CODER_CHUNK), None, None
    for g, rows, found, offsets in searched(Positions(grids.xyz, cum), cum):
        if g != stage:
            built = None                                              # the last stage's grids go before the next ones are built
            built, stage = grids.build(g) if g > 0 else None, g
        idx = torch.from_numpy(rows).to(dev)
        ctx = grids.read(built, grids.xyz[idx]) if built is not None else grids.xyz.new_zeros(len(idx), 12 * grids.width)
        r = _rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
        comps, ys = T.base_components(model, extra, s, r)
        x = torch.round(r["x"][:, col.live] / q[col.live])
        if g < 3:
            kept.write(slice(int(rows[0]), int(rows[-1]) + 1), slice(None), x, *moments(*in_steps(comps, q, col.live)))
        has = bool(found["valid"].all())
        assert has or not found["valid"].any(), (s, g, int(rows[0]))
        got = {}
        if has:
            f, mem = features(s, col, head, comps, ys, x_all, q, found, offsets, kept)
            f = rounded(f)
            for a, per in readers.items():
                whole = per[s](f)
                got[a] = [tuple(v[:, here] for v in whole) for here in col.here]
        else:                                                         # stage 0: M's outputs with the memory's weight at zero
            mem = head(ys, candidate_features(x_all, r["q"][0], found, offsets, dev), r["q"][0])
        for j, c in enumerate(group_slices(s)):
            xg, qg = r["x"][:, c], r["q"][:, c]
            sub = [(a[:, c], b[:, c], l[:, c]) for a, b, l in comps]
            ideal["FM"] += group_bits(xg, qg, sub, None).double().sum()
            b_m = group_bits(xg, qg, sub, mem[j]).double()
            ideal["M"] += b_m.sum()
            for a in readers:
                ideal[a] += b_m.sum()
                if has:
                    ideal[a] += mixture_bits(x[:, col.here[j]], *got[a][j]).double().sum() - b_m[:, col.own[j]].sum()
            if coded:
                m, arms = coded_intervals(col, j, xg, qg, T.mixture_lists(sub, mem[j]), {a: got[a][j] for a in coded if a in got})
                for name in coded:                                    # at stage 0 every arm codes M's mixture
                    sizes.add(name, *arms.get(name, m))
        del ctx, r, comps, ys, mem, got
    sizes.flush()
    return {"ideal": {k: v.item() for k, v in ideal.items()}, "coded": {k: sizes.bits[k] for k in coded}, "rows": grids.n}


def coded_intervals(col: Columns, j: int, xg: torch.Tensor, qg: torch.Tensor, m_lists: tuple, got: dict) -> tuple:
    """The coder's intervals (fcgs_coded_sizes) of channel group j's symbols, flattened as its files hold them: under M's mixture,
    and {arm: under the arm's} (group_lists' mixtures: the reader's on the live channels, M's on the others)."""
    n, width = xg.shape
    xf, qf = xg.contiguous().view(-1), qg.contiguous().view(-1)
    levels = spans(xf, qf, CODER_CHUNK)
    m = intervals(*levels, qf, *(torch.stack(t, -1) for t in m_lists))
    own = col.own[j]
    at = (torch.arange(n, device=own.device)[:, None] * width + own).view(-1)
    out = {}
    for name, (means, scales, probs) in got.items():
        K, unit = means.shape[-1], qg[:, own, None]
        mine = intervals(*(v[at] for v in levels), qf[at], *(v.reshape(-1, K) for v in (means * unit, scales * unit, probs)))
        out[name] = tuple(a.index_copy(0, at, b) for a, b in zip(m, mine))
    return m, out


@torch.no_grad()
def scene_record(model, extras, heads, readers: dict, ply: Path, coded: list[str]) -> dict:
    xyz, fea, count = parts_of(ply, device="cpu")
    torch.cuda.reset_peak_memory_stats()
    parts = []
    for part in range(count):
        sl = slice(part * fb.STEP, (part + 1) * fb.STEP)
        whole = T.parked(prepare(model, xyz[sl].cuda(), fea[sl].cuda()))
        torch.cuda.empty_cache()
        parts.append({s: stream_bits(model, extras[s], heads[s], readers, T.stream_view(whole, s), s, coded) for s in STREAMS})
        torch.cuda.empty_cache()
    out = {s: {"rows": sum(p[s]["rows"] for p in parts),
               **{kind: {k: sum(p[s][kind][k] for p in parts) for k in parts[0][s][kind]} for kind in ("ideal", "coded")}}
           for s in STREAMS}
    out["gaussians"] = int(xyz.shape[0])
    out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
    return out


def scenes(cfg: dict) -> dict:
    """mode=scenes: the set `scene_set` (dev or a held-out set) under FM, M and `arms` of `checkpoint`; `coded`: names to code."""
    from .scene_store import SceneStore

    name = str(cfg["scene_set"])
    if name == "dev":
        plys = splits()["dev"]
    else:
        from .dl3dv_gs_heldout_late import plys as plys_of

        plys = plys_of(name)
    if cfg.get("scene"):
        plys = [p for p in plys if scene_id(p).startswith(str(cfg["scene"]))]
    plys = plys[: int(cfg["limit"])] if cfg.get("limit") else plys
    missing = [str(p) for p in plys if not p.exists()]
    assert plys and not missing, f"{name}: no scenes or missing plys {missing[:3]}"
    arms = [a.strip() for a in str(cfg["arms"]).split(",") if a.strip()]
    coded = [a.strip() for a in str(cfg.get("coded") or "").split(",") if a.strip()]
    model, extras, heads = frozen(int(cfg["seed"]))
    readers = load_readers(str(cfg["checkpoint"]), arms)
    store = SceneStore(cfg["data.model_path"], cfg, plys, [cfg["checkpoint"], E084 / f"M_seed{int(cfg['seed'])}_40k" / "checkpoint.pt"])
    for ply in plys:
        if store.has(ply):
            continue
        t0 = time.time()
        rec = scene_record(model, extras, heads, readers, ply, coded)
        store.keep(ply, rec)
        fm = sum(rec[s]["ideal"]["FM"] for s in STREAMS)
        print(f"[scenes] {scene_id(ply)[:12]}: {time.time() - t0:.0f} s, peak {rec['peak_gib']} GiB; ideal bits against M (points of FM's): "
              + ", ".join(f"{a} {100 * sum(rec[s]['ideal']['M'] - rec[s]['ideal'][a] for s in STREAMS) / fm:+.3f}" for a in arms), flush=True)
    return {"seed": int(cfg["seed"]), "set": name, "arms": arms, "coded": coded, "checkpoint": str(cfg["checkpoint"]),
            "scenes": store.records_of(plys), "scenes_kept_from_earlier_attempts": store.reused}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = T.load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    info = {"rows": make_rows, "train": train, "scenes": scenes}[cfg["mode"]](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
