"""e092_wide_stats.py <GB cap> <cache dir> <out dir> <first:last>: how large should the neighbourhood be whose decoded errors tell the local relations between the channels?
For the rows of the exploration's cache ($S/look/expert_cache.py: 1,000 drawn rows a stream of training scenes, one part each) the errors of the scene's rows decoded before (E092's memory R:
the earlier parts, the part's rows before the row's sub-stage; real space), in FM's own widths, cut at 5, as first and second moments

    rings     of the 4,096 nearest: 0-64, 64-128, 128-256, 256-512, 512-1024, 1024-2048, 2048-4096 (what an exact search would give);
    cells     of the runs of 1,024 and of 8,192 rows in Morton order in which the row lies (what a decoder can keep up to date without any search).

In front of a row's errors stand columns that the decoder knows for the row itself before its first symbol: the six log lengths of its surroundings (gsclab.fcgs_sites) and, for geo, the
first twelve numbers of its decoded colour (gsclab.fcgs_colours); so the moments also tell the errors' slopes on them. "near" keeps the 64 nearest rows' columns themselves.
Nothing is learnt here; the fits read the files on the CPU. The rows are found again from the seed (the row files keep no indices) and checked by their symbols."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(1, "/workspace/3DGS-Compression/src")
import yaml
from scipy.spatial import cKDTree

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_error_train as ET
from gsclab import fcgs_lean as lean
from gsclab import fcgs_scene_errors as SE
from gsclab import fcgs_scene_memory as SM
from gsclab.fcgs_colours import SCALE, STEP
from gsclab.fcgs_error_memory import STREAMS
from gsclab.fcgs_train import parts_of, scene_id, splits

GB, CACHE, OUT, SPAN = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
torch.cuda.set_per_process_memory_fraction(GB / 24)
torch.set_num_threads(3)
OUT.mkdir(parents=True, exist_ok=True)
SEED, ROWS, N = 0, 8192, 1000
EDGES = [0, 64, 128, 256, 512, 1024, 2048, 4096]
CELLS = (1024, 8192)
ROOT = Path("/workspace/3DGS-Compression")
cfg = {**yaml.safe_load((ROOT / "configs/fcgs/e092.yaml").read_text()), "seed": SEED, "memory": "R"}
assert int(cfg["rows"]) == ROWS
model, extras, heads = CT.frozen("R", SEED, cfg)
plys = {scene_id(p): p for p in splits()["train"]}
first, last = (int(v) for v in SPAN.split(":"))
files = sorted(CACHE.glob("*.pt"))[first:last]


def morton(xyz: np.ndarray) -> np.ndarray:
    lo, hi = xyz.min(0), xyz.max(0)
    g = np.clip((xyz - lo) / max(float((hi - lo).max()), 1e-12) * (2 ** 20 - 1), 0, 2 ** 20 - 1).astype(np.uint64)
    out = np.zeros(len(g), dtype=np.uint64)
    for a in range(3):
        v = g[:, a]
        for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
            v = (v | (v << np.uint64(shift))) & np.uint64(mask)
        out |= v << np.uint64(a)
    return out


def moments_of(T: torch.Tensor, idx: np.ndarray, ok: np.ndarray, mine: torch.Tensor) -> tuple:
    """(count [n], mean [n, C], second moment [n, C, C]) of the rows idx [n, m] of T where ok, the columns in front less the row's own (`mine` [n, F]); on the card, a few rows
    at a time."""
    n, m, C = *idx.shape, T.shape[1]
    out = []
    step = max(1, int(6e7) // (m * C))
    for i in range(0, n, step):
        t = T[torch.from_numpy(idx[i:i + step]).reshape(-1)].cuda().float().view(-1, m, C)
        t[..., : mine.shape[1]] -= mine[i:i + step].cuda().float()[:, None]
        w = torch.from_numpy(ok[i:i + step]).cuda().float()
        t = t * w[..., None]
        k = w.sum(-1)
        out.append((k.cpu(), (t.sum(1) / k.clamp_min(1)[:, None]).cpu(), (t.transpose(1, 2) @ t / k.clamp_min(1)[:, None, None]).half().cpu()))
    return tuple(torch.cat(v) for v in zip(*out))


for f in files:
    if (OUT / f.name).exists():
        continue
    t0 = time.time()
    sid, part = f.stem.rsplit("_", 1)
    part = int(part)
    cache = torch.load(f, map_location="cpu", weights_only=True)
    xyz, fea, count = parts_of(plys[sid], "cpu")
    chosen, generator = ET.draw_of(SEED, sid, count)
    assert chosen == part, (chosen, part)
    parts, frames, lies = [], [], []
    for k in range(part + 1):
        sl = slice(k * fb.STEP, (k + 1) * fb.STEP)
        p = lean.prepared(model, xyz[sl], fea[sl])
        frames.append(SM.part_frame(model, p))
        lies.append(SE.part_sites(xyz[sl]))
        SE.same_places(lies[-1], frames[-1])
        parts.append(lean.parked(p))
        del p
        torch.cuda.empty_cache()
    t1, res = time.time(), {}
    for s in STREAMS:
        places = [SE.Places(p, s) for p in parts]
        world = [w[0] if pl.sel is None else w[0][pl.sel.cpu().numpy()] for w, pl in zip(frames, places)]
        drawn = torch.randperm(places[-1].n, generator=generator)[:ROWS].sort().values.numpy()
        # the cache's rows: of the drawn ones those with candidates, 1,000 of a random order
        starts = heads[s].starts(places[-1].cum)
        before = sum(len(w) for w in world[:-1])
        upto = starts[np.searchsorted(starts, drawn, side="right") - 1]
        has = np.ones(len(drawn), bool) if before >= 64 else upto >= 64
        order = torch.randperm(len(drawn), generator=torch.Generator().manual_seed(7)).numpy()
        pick = np.sort(order[has[order]][:N])
        rows, upto = drawn[pick], upto[pick]
        # every decoded row's errors
        T = []
        for p, pl, lie in zip(parts, places, lies):
            e, lk = SE.recorded(model, extras[s], lean.stream_view(p, s), s, np.arange(pl.n))
            columns = [lie["size"] if pl.sel is None else lie["size"][pl.sel.cpu()]]
            if s == "geo":
                columns.append(((p["fe_final"][:, :12].float().cpu() / STEP) / torch.tensor(SCALE[:12])).clamp(-30, 30))
            T.append(torch.cat([*columns, (e.float() * torch.exp(-lk.float())).clamp(-5, 5).cpu()], 1).half())
            del e, lk
            torch.cuda.empty_cache()
        T = torch.cat(T)
        own = world[-1]
        if before:
            every = np.concatenate(world)
            bank = cKDTree(np.concatenate(world[:-1]))
        else:
            every, bank = own, None
        # the 4,096 nearest among the bank's rows and the part's rows before the sub-stage
        K = EDGES[-1]
        idx, d = np.zeros((len(rows), K), np.int64), np.full((len(rows), K), np.inf)
        trees = {int(u): cKDTree(own[:u]) for u in np.unique(upto) if u > 0}
        for u in np.unique(upto):
            sel = np.nonzero(upto == u)[0]
            got = []
            if bank is not None:
                a, b = bank.query(own[rows[sel]], k=K, workers=4)
                got.append((a, np.where(np.isfinite(a), b, 0)))
            if u > 0:
                a, b = trees[int(u)].query(own[rows[sel]], k=K, workers=4)
                got.append((a, np.where(np.isfinite(a), b + before, 0)))
            a, b = (np.concatenate([g[i] for g in got], 1) for i in (0, 1))
            o = np.argsort(a, 1, kind="stable")[:, :K]
            d[sel], idx[sel] = np.take_along_axis(a, o, 1), np.take_along_axis(b, o, 1)
        ok = np.isfinite(d)
        r16 = np.maximum(d[:, 15:16], 1e-12)
        out = {"rings": [], "cells": [], "r": []}
        mine = T[torch.from_numpy(before + rows)][:, : T.shape[1] - cache[s]["e"].shape[-1]]
        for a, b in zip(EDGES[:-1], EDGES[1:]):
            out["rings"].append(moments_of(T, idx[:, a:b], ok[:, a:b], mine))
            out["r"].append(torch.from_numpy(np.where(ok[:, a:b], d[:, a:b], 0).sum(1) / np.maximum(ok[:, a:b].sum(1), 1) / r16[:, 0]).float())
        # check: the cache's neighbours (its first ring, any order) have the same moments
        c = cache[s]
        t = (c["e"].float() * torch.exp(-c["lk"].float())).clamp(-5, 5)
        assert len(t) == len(rows), (len(t), len(rows))
        off = float((t.mean(1) - out["rings"][0][1][:, -t.shape[-1]:]).abs().max())
        near = T[torch.from_numpy(idx[:, :64]).reshape(-1)].view(len(rows), 64, -1)
        near[..., : mine.shape[1]] -= mine[:, None]
        away = torch.from_numpy(every[idx[:, :64]] - own[rows][:, None]).float() / torch.from_numpy(r16).float()[..., None]
        # the runs in Morton order: the decoded rows of the row's own run
        rank = np.empty(len(every), np.int64)
        line = np.argsort(morton(every), kind="stable")
        rank[line] = np.arange(len(every))
        for size in CELLS:
            at = np.minimum(rank[before + rows] // size, max(len(every) // size - 1, 0)) * size
            idc = line[np.minimum(at[:, None] + np.arange(size)[None], len(every) - 1)]
            seen = (idc < before) | (idc - before < upto[:, None])
            out["cells"].append(moments_of(T, idc, seen & (at[:, None] + np.arange(size)[None] < len(every)), mine))
        res[s] = {"count": torch.stack([v[0] for v in out["rings"] + out["cells"]], 1), "mean": torch.stack([v[1] for v in out["rings"] + out["cells"]], 1).half(),
                  "second": torch.stack([v[2] for v in out["rings"] + out["cells"]], 1), "near": near, "front": mine.shape[1], "away": away.half(), "r": torch.stack(out["r"], 1), "off": off, "total": before + int(upto.max())}
        del T
    torch.save(res, OUT / f.name)
    print(f"{sid[:12]}_{part} of {count}: {t1 - t0:.0f} + {time.time() - t1:.0f} s; moments of the 64 nearest off by " + ", ".join(f"{s} {res[s]['off']:.1e}" for s in STREAMS)
          + f"; decoded rows in the cells {[round(float(v)) for v in res['feq']['count'][:, -2:].mean(0)]}; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
