"""The heads that read a scene's own decoded rows, on a base that nobody trained: the symbols of SPZ (docs/experiments/E100_spz_base.md).

SPZ (https://github.com/nianticlabs/spz) is an open format of 3DGS files: every attribute is rounded to a fixed step, and the bytes go to gzip (versions 1 to 3) or zstd (4). There is no learnt transform
and no context model, so what a head takes off here owes nothing to FCGS. `symbols` gives the whole numbers that versions 3 and 4 store with their default settings (src/cc/load-spz.cc's packGaussians, read
on 2026-12-28; the axes stay the .ply's, a zero in the rotation loses its sign); coding them again is lossless. They come under the names that the heads know:

    feq   48 numbers of the colour, coefficient by coefficient, red, green, blue: the constant one in 1/255 of a colour range that is 1/0.15 wide, those of degree 1 in steps of 8/128, of 2 and 3 in 16/128;
    geo   the opacity in 1/255, three log scales in 1/16, which of the rotation's four numbers is the largest (0 to 3), and the three others in 1/511 of the most they can be.

Every Gaussian has a row in both (there is no fea). The positions (whole numbers of 1/4096) are decoded first, then the parts (1,000,000 rows of the .ply) in turn, their rows in FCGS's kind of order: by
position, then one fixed permutation, in four stages. The memory is E092's R: the 64 nearest of everything decoded before. The heads are E099's (gsclab.fcgs_without_fm): in FM's place they are shown one
mixture a channel, fitted to the training rows (`marginals`); "FM" in the records is this mixture alone, what a coder without any context would need.

    python -m gsclab.spz_base rows <config> split=train|dev seed=0             the row files, on the CPU (gsclab.fcgs_error_train's, without what comes from FM: a sixth of their size)
    python -m gsclab.spz_base marginals <config> seed=0
    python -m gsclab.spz_base untaught <config> seed=0 checkpoint=<out.pt>     the heads before any training, for the arms with the word fresh=1 (they learn inside the scene alone)
    python -m gsclab.launch --exp E100 --name ... --module gsclab.spz_base --config configs/fcgs/e100.yaml -- mode=train | mode=coordinates checkpoint=... arms=...
                                                                               | mode=scenes scene_set=... checkpoint=... arms=... | mode=quality scene_set=...
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from . import fcgs_bridge as fb
from . import fcgs_combined_train as CT
from . import fcgs_error_train as ET
from . import fcgs_passes, fcgs_third_stage, main_memory
from . import fcgs_scene_errors as SE
from . import fcgs_scene_memory as SM
from . import fcgs_train as T
from . import fcgs_without_fm as WF
from .fcgs_colours import STEP as COLOUR_STEP
from .fcgs_colours import Tints
from .fcgs_combined_reader import HIDDEN
from .fcgs_compact import first_gaussians
from .fcgs_entropy import _groups
from .fcgs_error_memory import TOP, Columns, mixture_bits, pack, unpack
from .fcgs_memory import NEAR
from .fcgs_sites import Around, sites, told

STREAMS, STEP = ("feq", "geo"), fb.STEP
GRID = 4096                                                            # steps of a unit of length
SPREAD = 0.15 * 255                                                    # a unit of the constant colour term
BUCKET = np.where(np.arange(45) < 9, 8, 16)                            # of 128 a unit: degree 1, degrees 2 and 3 (sh1Bits 5, shRestBits 4)
GROUPS = {"feq": 3, "geo": 1}
LEAST_THREE = np.stack([np.delete(np.arange(4), k) for k in range(4)])                        # the rotation's numbers beside the largest one
RAW, KEPT_ROWS = "uncompressed", 1.7                                   # (GB that the rows of learners with replay take: 131,072 a stream)


def _round(x: np.ndarray) -> np.ndarray:
    """std::round: halves away from zero."""
    x = x.astype(np.float64)                                           # (0.49999997 + 0.5 is 1 in single precision)
    return np.sign(x) * np.floor(np.abs(x) + 0.5)


def _byte(x: np.ndarray) -> np.ndarray:
    return np.clip(_round(x), 0, 255)


def symbols(xyz: np.ndarray, fea: np.ndarray) -> dict:
    """{"at": int32 [n, 3], "feq": int16 [n, 48], "geo": int16 [n, 8]} of positions and attributes in fcgs_bridge.read_gaussians_cpu's columns (48 colours, opacity, 3 log scales, rotation w x y z).
    The bytes are centred (their 128 is 0), the harmonics count their steps."""
    sh, op, sc, ro = fea[:, :48], fea[:, 48:49], fea[:, 49:52], fea[:, 52:56]
    rest = np.clip((_round(sh[:, 3:] * 128).astype(np.int64) + 128 + BUCKET // 2) // BUCKET * BUCKET, 0, 255)
    feq = np.concatenate([_byte(sh[:, :3] * SPREAD + 127.5) - 128, _round((rest - 128) / BUCKET)], 1)
    q = ro[:, [1, 2, 3, 0]].astype(np.float64)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    big = np.abs(q).argmax(1)
    q *= np.where(q[np.arange(len(q)), big] < 0, -1.0, 1.0)[:, None]
    small = np.take_along_axis(q, LEAST_THREE[big], 1)
    small = np.sign(small) * np.floor(511 * np.abs(small) / np.sqrt(0.5) + 0.5)
    geo = np.concatenate([_byte(255 / (1 + np.exp(-op.astype(np.float64)))) - 128, _byte((sc + 10) * 16) - 128, big[:, None], small], 1)
    return {"at": _round(xyz.astype(np.float64) * GRID).astype(np.int32), "feq": feq.astype(np.int16), "geo": geo.astype(np.int16)}


def restored(got: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """What the format's reader gives for the symbols (unpackGaussians): positions and attributes in read_gaussians_cpu's columns."""
    feq, geo = got["feq"].astype(np.float64), got["geo"].astype(np.float64)
    sh = np.concatenate([((feq[:, :3] + 128) / 255 - 0.5) / 0.15, (np.clip(128 + feq[:, 3:] * BUCKET, 0, 255) - 128) / 128], 1)
    a = np.clip((geo[:, :1] + 128) / 255, 1e-7, 1 - 1e-7)
    small, big = geo[:, 5:] / 511 * np.sqrt(0.5), geo[:, 4].astype(np.int64)
    q = np.empty((len(geo), 4))
    np.put_along_axis(q, LEAST_THREE[big], small, 1)
    q[np.arange(len(q)), big] = np.sqrt(np.maximum(1 - (small ** 2).sum(1), 0))
    fea = np.concatenate([sh, np.log(a / (1 - a)), (geo[:, 1:4] + 128) / 16 - 10, q[:, [3, 0, 1, 2]]], 1)
    return torch.from_numpy((got["at"] / GRID).astype(np.float32)), torch.from_numpy(fea.astype(np.float32))


def position_bytes(at: np.ndarray) -> int:
    """G-PCC's bytes for the positions [n, 3] of a part (tmc3 with FCGS's settings: the geometry octree, points that share a cell all kept), and nine for the box's corner."""
    fb.fcgs()
    from model.gpcc_utils import gpcc_encode, write_ply_geo_ascii

    with tempfile.TemporaryDirectory() as folder:
        ply, out = Path(folder) / "at.ply", Path(folder) / "at.bin"
        write_ply_geo_ascii(at - at.min(0), str(ply))
        gpcc_encode(str(fb.TMC3), str(ply), str(out))
        return out.stat().st_size + 9


def colours(feq: torch.Tensor) -> torch.Tensor:
    """The 48 decoded colour numbers in fcgs_colours' steps, fp16 (what geo's heads read of them)."""
    v = feq.float()
    bucket = torch.tensor(BUCKET, dtype=torch.float32, device=v.device)
    rest = (128 + v[:, 3:] * bucket).clamp(0, 255) - 128
    return (torch.cat([((v[:, :3] + 128) / 255 - 0.5) / 0.15, rest / 128], 1) / COLOUR_STEP).half()


def part_of(xyz: torch.Tensor, fea: torch.Tensor, workers: int = 4) -> dict:
    """A part in the coding order, with all that later rows, streams and parts read of it."""
    got = symbols(xyz.numpy(), fea.numpy())
    at, n = got["at"], len(xyz)
    order = np.lexsort((at[:, 2], at[:, 1], at[:, 0]))[torch.randperm(n, generator=torch.Generator().manual_seed(1)).numpy()]
    world = at[order].astype(np.float64) / GRID
    mean, std = world.mean(0), world.std(0)
    feq, geo = (torch.from_numpy(got[s][order]) for s in STREAMS)
    return {"n": n, "at": at[order], "frame": (world, mean - 3 * std, mean + 3 * std), "cum": _groups(n), "feq": feq, "geo": geo, "tint": colours(feq), "lie": sites(world, workers)}


def parts_in(ply: Path) -> int:
    return -(-SM.gaussians_in(ply) // STEP)


def reach(cfg: dict) -> SE.Reach:
    """The memory (one for both streams: they have the same rows)."""
    return SE.Reach("geo", chunk=CT.file_rows_of(cfg), **{**(cfg.get("reach") or {}), **CT.REACH[cfg["memory"]]})


class Places:
    """Where the rows of the last of `parts` find their candidates, for both streams at once, and what each stream reads there."""

    def __init__(self, head: SE.Reach, parts: list, device, workers: int = 4):
        self.head, self.parts, self.last, self.device = head, parts, parts[-1], device
        before = parts[:-1]
        self.view = SM.BankView(SE.real_frame(np.concatenate([p["frame"][0] for p in before]), *self.last["frame"][1:]), None, workers) if before and head.bank else None
        self.steps = {s: torch.cat([p[s] for p in before]) if self.view is not None else None for s in STREAMS}
        self.pos = SE.positions(head, SimpleNamespace(xyz=torch.from_numpy(self.last["frame"][0]), sel=None), self.last["cum"], self.view, self.last["frame"])
        near = parts if self.view is not None else parts[-1:]
        around = Around([p["lie"] for p in near], [None] * len(near), device)
        self.makers = {"feq": [around], "geo": [Tints(self.last["tint"].to(device), [p["tint"] for p in near[:-1]]), around]}
        self.x = {s: self.last[s].to(device) for s in STREAMS}

    def symbols(self, s: str, rows: torch.Tensor) -> torch.Tensor:
        return self.x[s][rows].float()

    @torch.no_grad()
    def features(self, s: str, rows: torch.Tensor, found: dict, offsets: np.ndarray) -> dict:
        """What a head without FM reads of the rows [n] (on the device), all with candidates or all without."""
        n, G, C, has = len(rows), GROUPS[s], self.x[s].shape[1], bool(found["valid"].all())
        assert has or not found["valid"].any(), "rows with and without candidates"
        if not has:
            zeros = lambda *shape, dtype=torch.float32: torch.zeros(n, *shape, dtype=dtype, device=self.device)        # noqa: E731
            return {"v": zeros(NEAR, C), "logd": zeros(NEAR), "offsets": zeros(NEAR, 3), "gap": zeros(NEAR, dtype=torch.int64), "stage": zeros(dtype=torch.int64), "stats": zeros(G, 7),
                    "bare": torch.ones(n, device=self.device), **told(self.makers[s], rows, None)}
        q = torch.ones(C, device=self.device)
        f = SM.scene_features(self.x[s], q, found, offsets, self.device, SimpleNamespace(steps=self.steps[s]) if self.view is not None else None)
        stats = SE.head_part(self.head, [None], f, q)[0][3]
        return {"v": torch.round(f["steps"]), **{k: f[k] for k in ("logd", "offsets", "gap", "stage")}, "stats": stats[:, None].expand(n, G, -1), "bare": torch.zeros(n, device=self.device),
                **told(self.makers[s], rows, found)}


# ---------------------------------------------------------------- the row files

def drawn_rows(head: SE.Reach, parts: list, rows: int, generator: torch.Generator, workers: int = 4) -> dict:
    """fcgs_scene_errors.drawn_rows for the last of `parts`: `rows` of its rows, the same ones of both streams."""
    at = Places(head, parts, "cpu", workers)
    drawn = torch.randperm(at.last["n"], generator=generator)[:rows].sort().values
    found = at.pos.near(drawn.numpy(), NEAR)
    offsets, without, out = at.pos.offsets(drawn.numpy(), found), int((~found["valid"]).sum()), {}
    assert not found["valid"][:without].any()                          # (the rows without candidates come first)
    for s in STREAMS:
        pieces = [pack(at.features(s, drawn[sl], {k: v[sl] for k, v in found.items()}, offsets[sl]))
                  for sl in (slice(0, without), *(slice(i, i + ET.PIECE) for i in range(without, len(drawn), ET.PIECE))) if sl.start < sl.stop]
        f = {k: torch.cat([p[k] for p in pieces]) for k in pieces[0]}
        if f["v"].abs().max() <= 127:
            f["v"] = f["v"].to(torch.int8)
        for k in ("logd", "offsets", "gap", "stage", "bare", "lay", "apart"):                      # (what the streams share is there once: torch.save keeps it so)
            f[k] = out["feq"]["f"][k] if s != "feq" else f[k]
        out[s] = {"f": f, "x": at.x[s][drawn].clone(), "fm0": 0.0, "part_rows": at.last["n"], "drawn": len(drawn), "e084_bits": {}}
    return out


def make_rows(cfg: dict) -> dict:
    """The row files of a split: a training scene's drawn part, all parts of dev's; the parts before it wait in memory (0.25 GB each)."""
    seed, split, head, workers = int(cfg["seed"]), cfg["split"], reach(cfg), int(cfg.get("workers", 4))
    todo = ET.row_files(cfg, split)[int(cfg.get("lane", 0)):: int(cfg.get("lanes", 1))]
    made, t0 = 0, time.time()
    for base, ply, _ in todo:
        mark, sid, t1 = base.with_name(base.name + ".done"), T.scene_id(ply), time.time()
        if mark.exists():
            continue
        count = parts_in(ply)
        chosen, generator = ET.draw_of(seed, sid, count)
        want = range(count) if split == "dev" else [chosen]
        main_memory.wait_for(2.0 + 0.4 * max(want), f"SPZ's rows of {sid[:12]}")
        xyz, fea = first_gaussians(ply, (max(want) + 1) * STEP)
        base.parent.mkdir(parents=True, exist_ok=True)
        parts, names = [], []
        for k in range(max(want) + 1):
            sl = slice(k * STEP, (k + 1) * STEP)
            parts.append(part_of(xyz[sl], fea[sl], workers))
            if k in want:
                f = base.with_name(f"{base.name}_{k}.pt")
                ET.stored(drawn_rows(head, parts, int(cfg["rows"]), generator, workers), f.with_suffix(".tmp"))
                f.with_suffix(".tmp").replace(f)
                names.append(f.name)
        mark.write_text(json.dumps({"files": names, "parts": count, "seconds": round(time.time() - t1, 1)}))
        made += 1
        print(f"[rows] {split} {sid[:12]}: parts {[n[-4:-3] for n in names]} of {count}, {time.time() - t1:.1f} s", flush=True)
        del xyz, fea, parts
    return {"split": split, "seed": seed, "made": made, "seconds": round(time.time() - t0)}


# ---------------------------------------------------------------- the training: fcgs_combined_train's on these files

class Files:
    """fcgs_error_train.loaded for these files: what the shared code asks for beside the heads (the mixture in FM's place) is put in without taking memory."""

    def __init__(self, marginals: str, read=ET.loaded):
        self.read = read
        self.of = {s: WF.marginals_of({"marginals": marginals}, s) for s in STREAMS}

    def __call__(self, path: Path, *a, **k) -> dict:
        item = self.read(path, *a, **k)
        for s in STREAMS:
            f, n, G = item[s]["f"], len(item[s]["x"]), GROUPS[s]
            m, ls, lw = self.of[s]
            f.update({key: v.expand(n, -1, -1) for key, v in (("m", m), ("ls", ls), ("lw", lw))})
            f.update({"A": torch.full((), HIDDEN).expand(n, len(m)), "h": torch.ones(()).expand(n, len(m)), "logw": torch.zeros(()).expand(n, G, TOP),
                      "top": torch.arange(TOP, dtype=torch.uint8).expand(n, G, TOP)})
        return item


def install(cfg: dict) -> None:
    """The shared modules of this process work on these streams, files and heads."""
    for module in (CT, ET, WF, fcgs_passes):
        module.STREAMS = STREAMS
    CT.reader_of, fcgs_passes.answer = WF.reader_of, fcgs_third_stage.answer
    if cfg.get("marginals"):
        ET.loaded = Files(str(cfg["marginals"]))


def make_coordinates(cfg: dict) -> dict:
    """fcgs_final.make_coordinates for these files: the coordinates in which the trained heads learn while decoding (`white`), beside their checkpoint."""
    from . import fcgs_final, fcgs_replay

    arms = [a.strip() for a in str(cfg["arms"]).split(",")]
    trained, own = CT.load_readers(str(cfg["checkpoint"]), arms, device="cuda" if torch.cuda.is_available() else "cpu")
    files = sorted((Path(cfg["rows_dir"]) / f"seed{int(own['seed'])}" / "train").glob("*.pt"))
    files = files[:: max(1, len(files) // int(cfg.get("coordinate_files", 24)))]
    rows = {s: [] for s in STREAMS}
    for p in files:
        item = ET.loaded(p)
        for s in STREAMS:
            rows[s].append(({k: v[::4].clone() for k, v in item[s]["f"].items()}, item[s]["x"][::4].clone()))
    out = {a: {} for a in arms}
    for a in arms:
        for s in STREAMS:
            device = next(trained[a][s].parameters()).device
            learner = fcgs_replay.ReplayingReader(trained[a][s], {"head": 1e-3}, CT.file_rows_of(own), graphs=False)
            learner.begin_stream(0, torch.ones(rows[s][0][1].shape[1], device=device))
            moved = ((unpack({k: v.to(device) for k, v in f.items()}, str(device)), x.to(device).float()) for f, x in rows[s])
            out[a][s] = fcgs_replay.coordinates(fcgs_replay.moments_of(learner, moved), float(cfg.get("damping", 0.03)))
    torch.save(out, Path(cfg["checkpoint"]).with_name(fcgs_final.COORDINATES))
    return {"files": [p.name for p in files], "rows": {s: sum(len(x) for _, x in v) for s, v in rows.items()}, "layers": {a: {s: len(v) for s, v in per.items()} for a, per in out.items()}}


# ---------------------------------------------------------------- whole scenes

@torch.no_grad()
def part_bits(readers: dict, at: Places, part: int, answers, file_rows: int, marginals: dict) -> dict:
    """{stream: {"rows", "ideal": {name: bits}, "coded": {name: bits}}} of the last of a scene's parts so far, as the decoder goes, under the mixture without context ("FM") and the `readers`
    ({arm: {stream: reader}}); a reader that goes on learning is shown every piece after its bits were taken (fcgs_scene_errors.stream_bits)."""
    out, cum = {}, at.last["cum"]
    for s in STREAMS:
        own, col = {a: per[s] for a, per in readers.items()}, Columns(s, at.device)
        ql = torch.ones(len(col.live), device=at.device)
        sizes = SE.Sizes(SE.CODER_CHUNK)
        files = SE.BlockFiles(sizes, s, col, ql, own, file_rows)
        ideal = torch.zeros(1 + len(own), dtype=torch.float64, device=at.device)
        m, ls, lw = (t.to(at.device) for t in marginals[s])
        for r in own.values():
            if hasattr(r, "begin_stream"):
                r.begin_stream(part, ql)
        for g, rows, found, offsets in ET.searched(at.pos, cum):
            idx = torch.from_numpy(rows).to(at.device)
            x, n = at.symbols(s, idx), len(rows)
            f = ET.rounded(at.features(s, idx, found, offsets))
            got = answers(own, f, x, ql)
            ideal += torch.stack([mixture_bits(x, m.expand(n, -1, -1), ls.exp().expand(n, -1, -1), lw.exp().expand(n, -1, -1)).double().sum(), *(got[a][0].double().sum() for a in own)])
            files.add(g, x, [], [None] * GROUPS[s], {a: got[a][1] for a in own})
            for r in own.values():
                if hasattr(r, "follow"):
                    r.follow(f, x, int(rows[0]) - cum[g], cum[g + 1] - cum[g])
        files.write()
        sizes.flush()
        out[s] = {"rows": at.last["n"], "ideal": dict(zip(("FM", *own), ideal.tolist())), "coded": {a: sizes.bits.get(("", a), 0) for a in own}}
    return out


def scene_record(readers: dict, cfg: dict, ply: Path, answers, marginals: dict, device: str = "cuda") -> dict:
    t0, head, count = time.time(), reach(cfg), parts_in(ply)
    xyz, fea = first_gaussians(ply, count * STEP)
    parts, records, positions, card = [], [], 0, device == "cuda"
    if card:
        torch.cuda.reset_peak_memory_stats()
    for k in range(count):
        parts.append(part_of(xyz[k * STEP: (k + 1) * STEP], fea[k * STEP: (k + 1) * STEP]))
        positions += position_bytes(parts[-1]["at"])
        records.append(part_bits(readers, Places(head, parts, device), k, answers, CT.file_rows_of(cfg), marginals))
        if card:
            torch.cuda.empty_cache()
    rec = {s: {"rows": sum(r[s]["rows"] for r in records), **{kind: {a: sum(r[s][kind][a] for r in records) for a in records[0][s][kind]} for kind in ("ideal", "coded")}} for s in STREAMS}
    return {**rec, "positions": positions, "gaussians": len(xyz), "parts": count, "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3) if card else 0, "seconds": round(time.time() - t0)}


def scenes(cfg: dict) -> dict:
    """mode=scenes: the set `scene_set` (fcgs_without_fm.plys_of) under the mixture without context and the `arms` of `checkpoint`, still or learning (gsclab.fcgs_final's names)."""
    from . import fcgs_final
    from .scene_store import SceneStore

    fcgs_final.reader_of = WF.reader_of
    plys = WF.plys_of(str(cfg["scene_set"]))
    if cfg.get("scene"):
        plys = [p for p in plys if T.scene_id(p).startswith(str(cfg["scene"]))]
    arms = [a.strip() for a in str(cfg["arms"]).split(",")]
    readers, trained, _ = fcgs_final.asked_readers(str(cfg["checkpoint"]), arms, arms, 0, lambda c: (None, None, None))
    kept = KEPT_ROWS if fcgs_final.WANTED["rows"] else 0.0
    assert int(trained["seed"]) == int(cfg["seed"]), trained["seed"]
    marginals = {s: WF.marginals_of(trained, s) for s in STREAMS}
    store, answers = SceneStore(cfg["data.model_path"], cfg, plys, [cfg["checkpoint"]]), fcgs_passes.Answers(bool(cfg.get("graphs")))
    for ply in plys:
        if store.has(ply):
            continue
        main_memory.wait_for(1.0 + 1.6 * ply.stat().st_size / 248e6 + kept, T.scene_id(ply)[:12])
        kept = 0.0
        rec = scene_record(readers, trained, ply, answers, marginals)
        store.keep(ply, rec)
        fm = sum(rec[s]["ideal"]["FM"] for s in STREAMS)
        print(f"[scenes] {T.scene_id(ply)[:12]}: {rec['parts']} parts, {rec['seconds']} s, peak {rec['peak_gib']} GiB; {fm / 8 / rec['gaussians']:.2f} bytes a Gaussian without context; less than that, %: "
              + ", ".join(f"{a} {100 * (1 - sum(rec[s]['ideal'][a] for s in STREAMS) / fm):.2f}" for a in arms), flush=True)
    return {"seed": int(cfg["seed"]), "set": cfg["scene_set"], "arms": arms, "checkpoint": str(cfg["checkpoint"]), "scenes": store.records_of(plys)}


def quality(cfg: dict) -> dict:
    """mode=quality: PSNR, SSIM and LPIPS of the uncompressed scenes of `scene_set` and of what SPZ makes of them (gsclab.fcgs_rate_quality's views and measures)."""
    from . import fcgs_rate_quality as RQ
    from . import fcgs_render as fr
    from .scene_store import SceneStore

    plys = WF.plys_of(str(cfg["scene_set"]))
    if cfg.get("scene"):
        plys = [p for p in plys if T.scene_id(p).startswith(str(cfg["scene"]))]
    store = SceneStore(cfg["data.model_path"], cfg, plys, [])
    for ply in plys:
        if store.has(ply):
            continue
        main_memory.wait_for(1.5 * ply.stat().st_size / 248e6, f"the pictures of {T.scene_id(ply)[:12]}")
        t0, vs, rec = time.time(), RQ.views_of(ply), {}
        xyz, fea = fb.read_gaussians_cpu(ply)
        for name, (x, f) in ((RAW, (xyz, fea)), ("spz", restored(symbols(xyz.numpy(), fea.numpy())))):
            with torch.no_grad():
                shown = fr.pictures(x.cuda(), f[:, 48:56].cuda(), vs, f[:, :48].cuda())
                torch.cuda.empty_cache()
                rec[name] = fr.scores(shown, vs)
            torch.cuda.empty_cache()
        store.keep(ply, {**rec, "gaussians": len(xyz), "seconds": round(time.time() - t0)})
        print(f"[quality] {T.scene_id(ply)[:12]}: {len(xyz)} Gaussians, {len(vs)} views, PSNR " + ", ".join(f"{k} {v['psnr']:.3f}" for k, v in rec.items()) + f", {time.time() - t0:.0f} s", flush=True)
    records = store.records_of(plys)
    return {"set": cfg["scene_set"], "means": {r: RQ.means(records, r) for r in (RAW, "spz")}, "scenes": records}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] in ("rows", "marginals", "untaught"):
        what, cfg = argv[0], T.load_config(argv[1], argv[2:])
        install(cfg if what == "untaught" else {})
        if what == "rows":
            print(json.dumps(make_rows(cfg)))
        elif what == "untaught":
            Path(cfg["checkpoint"]).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"readers": ET.states(CT.readers_of(str(cfg["arms"]).split(","), str(cfg["memory"]), int(cfg["seed"]), cfg)), "cfg": cfg}, cfg["checkpoint"])
        else:
            WF.fit(Path(cfg["rows_dir"]) / f"seed{int(cfg['seed'])}" / "train", Path(cfg["marginals"]))
        return 0
    cfg = T.load_config(argv[0], argv[1:])
    install(cfg)
    if cfg["mode"] == "train":
        assert Path(cfg["marginals"]).exists(), "the channels' mixtures first (marginals)"
        return CT.main(argv)
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"fcgs": {"coordinates": make_coordinates, "scenes": scenes, "quality": quality}[cfg["mode"]](cfg)}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
