"""E083 (docs/experiments/E083_fcgs_memory_locality.md): where E082's room of the scene's own decoded rows comes from:
rows near in space, or rows the key finds anywhere in the part. Descriptive; E082's rows, FM's masses, kernel and fit,
with three new memories for a row of coding stage g >= 1. C64 is the row's 64 nearest rows in 3D among the same
stream's rows of stages 0 .. g-1 (FCGS's normalised positions of the stream's coded rows; squared Euclidean distances
in single precision, computed from the differences, exact):
  G   the 16 nearest of C64 in 3D (weights from the 3D distance);
  SN  the 16 of C64 nearest by the key (E082's key; weights from the key distance);
  SF  the 16 nearest by the key among the earlier rows outside C64: the first 16 of the 80 key-nearest that are not in
      C64 (exact, since C64 holds 64 rows).
E082's S and RS (its report) are the comparisons: S - SN (what keeping to the near candidates loses) and SN - G (what
the key adds to the distance among them). The rows, symbols, stages and memories are E082's (checked against its
cache; FM's masses copied from it); the keys are recomputed as E082 computed them, and the top 16 by the key are
checked against E082's S distances (relative 1e-3; rows whose 16 symbols differ, ties reordered, are counted).

Stages (resumable): 1. per dev scene and stream: <cache>/dev_<scene>_<stream>.pt (E082's rows, symbols, FM's masses,
stages, which rows have a memory, the descriptive counts, the checks) and <cache>/dev_<scene>_<stream>_g<j>_<form>.pt
(the form's neighbours' symbols and distances); 2. the fits and the measurements (<out>/memory_locality.json).

    python -m gsclab.capped --gpu-fraction 0.167 --threads 4 --report-peak gsclab.probes.fcgs_memory_locality \\
        [--out outputs/E083] [--cache ~/.cache/gsclab/E083] [--trial]
--trial: stage 1 on the largest dev scene (into a temporary folder, with the checks), stage 2 on made-up data of the
full size (one fea group, three fit steps per form); peaks and times; nothing kept.
"""
import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import torch

from ..fcgs_dict import STREAMS, _stream_tensors, channel_groups
from ..fcgs_entropy import Grids, prepare
from ..fcgs_train import parts_of, scene_id
from ..paths import OUTPUTS
from .fcgs_knn_room import A_START, DEV_SEED, FIRST, FLOOR, K, LR, ROWS, STEPS, nearest
from .fcgs_self_memory_room import CACHE as E082_CACHE
from .fcgs_self_memory_room import SelfGroup, all_keys, dev_scenes, fit_group, stage_sums, stages_of
from .fcgs_self_memory_room import file_of as e082_file

FORMS = ("G", "SN", "SF")
NEAR = 64                              # C64: the near candidates
WIDE = K + NEAR                        # the key-nearest rows searched for SF (and the least memory a row needs)
POS_QUERY_CHUNK = 512
POS_MEMORY_CHUNK = 131072              # 512 x 131,072 distances per piece of the 3D search
CANDIDATE_CHUNK = 512                  # queries per piece when the near candidates' keys are gathered
S_TOLERANCE = 1e-3                     # the top 16 by the key against E082's S distances (relative to the largest)
CACHE = Path.home() / ".cache" / "gsclab" / "E083"
OUT = OUTPUTS / "E083"
E082_REPORT = OUTPUTS / "E082" / "self_memory_room.json"


# ---------------------------------------------------------------- stage 1: the near candidates and the forms

@torch.no_grad()
def near3d(memory: torch.Tensor, queries: torch.Tensor, k: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The k nearest memory rows in 3D of every query: (indices int64 [Q, k], squared distances float32 [Q, k]), both
    on the CPU, nearest first; distances from the differences (torch.cdist without the matrix product)."""
    m = memory.shape[0]
    mem = memory.to(device).float()
    qs = queries.to(device).float()
    n = qs.shape[0]
    bv = torch.full((n, k), math.inf, device=device)
    bi = torch.full((n, k), -1, dtype=torch.long, device=device)
    for s in range(0, m, POS_MEMORY_CHUNK):
        e = min(s + POS_MEMORY_CHUNK, m)
        for a in range(0, n, POS_QUERY_CHUNK):
            b = min(a + POS_QUERY_CHUNK, n)
            d = torch.cdist(qs[a:b], mem[s:e], compute_mode="donot_use_mm_for_euclid_dist") ** 2
            v, i = torch.topk(d, min(k, e - s), dim=1, largest=False)
            cv, ci = torch.cat([bv[a:b], v], 1), torch.cat([bi[a:b], i + s], 1)
            v2, j2 = torch.topk(cv, k, dim=1, largest=False)
            bv[a:b], bi[a:b] = v2, torch.gather(ci, 1, j2)
            del d
    return bi.cpu(), bv.cpu()


def near_candidates(pos: torch.Tensor, idx: torch.Tensor, stage: torch.Tensor, cum: list[int], device) -> dict:
    """C64 of the drawn rows `idx` (stages `stage`): {"has" [Q] (stage >= 1 and at least WIDE earlier rows),
    "i" [Q, NEAR] int64, "d" [Q, NEAR] float32}, nearest first (-1 and 0 where a row has no memory)."""
    nq = idx.shape[0]
    out = {"has": torch.zeros(nq, dtype=torch.bool), "i": torch.full((nq, NEAR), -1, dtype=torch.long),
           "d": torch.zeros(nq, NEAR)}
    for g in (1, 2, 3):
        sel = (stage == g).nonzero()[:, 0]
        m = cum[g]
        if len(sel) == 0 or m < WIDE:
            continue
        out["i"][sel], out["d"][sel] = near3d(pos[:m], pos[idx[sel].to(pos.device)], NEAR, device)
        out["has"][sel] = True
    return out


def outside(key_i: torch.Tensor, key_d: torch.Tensor, near_i: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The first k of the key-nearest rows key_i [Q, W] (nearest first) that are not among near_i [Q, NEAR]."""
    inside = (key_i[:, :, None] == near_i[:, None, :]).any(-1)
    w = key_i.shape[1]
    order = torch.arange(w).expand_as(key_i) + inside.long() * w
    pick = torch.argsort(order, dim=1, stable=True)[:, :k]
    if bool(torch.gather(inside, 1, pick).any()):
        raise ValueError("fewer than k key-nearest rows outside the near candidates")
    return torch.gather(key_i, 1, pick), torch.gather(key_d, 1, pick)


@torch.no_grad()
def key_near(keys: torch.Tensor, rows: torch.Tensor, near_i: torch.Tensor, k: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Among each query row's near candidates near_i [Q, NEAR], the k nearest by the key (squared Euclidean from the
    differences, single precision): (indices int64 [Q, k], distances [Q, k]) on the CPU, nearest first."""
    out_i, out_d = [], []
    for a in range(0, rows.shape[0], CANDIDATE_CHUNK):
        b = min(a + CANDIDATE_CHUNK, rows.shape[0])
        kq = keys[rows[a:b]].to(device).float()
        kc = keys[near_i[a:b].reshape(-1)].to(device).float().view(b - a, near_i.shape[1], -1)
        d = ((kc - kq[:, None, :]) ** 2).sum(-1)
        v, j = torch.topk(d, k, dim=1, largest=False)
        out_i.append(torch.gather(near_i[a:b].to(device), 1, j).cpu())
        out_d.append(v.cpu())
        del kq, kc, d
    return torch.cat(out_i), torch.cat(out_d)


@torch.no_grad()
def local_neighbours(keys: torch.Tensor, x: torch.Tensor, idx: torch.Tensor, stage: torch.Tensor, cum: list[int],
                     cols: list[int], near: dict, device) -> dict:
    """For the drawn rows `idx` and one channel group (keys [n, D] of every coded row, x [n, C] every coded row's
    symbols, `near` from near_candidates): per form (G, SN, SF) the neighbours' indices [Q, K], symbols [Q, K, c] and
    distances [Q, K]; S's top K by the key over all earlier rows (indices and distances); for each row, how many of
    S's K are in C64 and whether S's nearest is (zeros and -1 where a row has no memory)."""
    nq, c = idx.shape[0], len(cols)
    out = {"S_i": torch.full((nq, K), -1, dtype=torch.long), "S_d": torch.zeros(nq, K),
           "s_in_near": torch.zeros(nq, dtype=torch.int16), "s_first_in_near": torch.zeros(nq, dtype=torch.bool)}
    for f in FORMS:
        out[f"{f}_i"] = torch.full((nq, K), -1, dtype=torch.long)
        out[f"{f}_d"] = torch.zeros(nq, K)
        out[f"{f}_v"] = torch.zeros(nq, K, c)
    xc = x[:, cols]
    for g in (1, 2, 3):
        sel = ((stage == g) & near["has"]).nonzero()[:, 0]
        if len(sel) == 0:
            continue
        m = cum[g]
        q_rows = idx[sel]
        ni, nd = near["i"][sel], near["d"][sel]
        ki, kd = nearest(keys[:m], keys[q_rows], WIDE, 0, device)["all"]
        ki = ki.long()
        found = {"G": (ni[:, :K], nd[:, :K]), "SN": key_near(keys, q_rows, ni, K, device),
                 "SF": outside(ki, kd, ni, K)}
        for f, (fi, fd) in found.items():
            out[f"{f}_i"][sel], out[f"{f}_d"][sel], out[f"{f}_v"][sel] = fi, fd, xc[fi]
        out["S_i"][sel], out["S_d"][sel] = ki[:, :K], kd[:, :K]
        in_near = (ki[:, :K, None] == ni[:, None, :]).any(-1)
        out["s_in_near"][sel] = in_near.sum(-1).to(torch.int16)
        out["s_first_in_near"][sel] = in_near[:, 0]
    return out


def describe(nb: dict, x: torch.Tensor, idx: torch.Tensor, cols: list[int], has: torch.Tensor,
             rs_first: torch.Tensor) -> dict:
    """Counts for the descriptive lines: rows with a memory; S's neighbours in C64 (summed); S's nearest in C64 and in
    G; per form (S, G, SN, SF, RS) the (row, channel) pairs whose first neighbour's symbol equals the row's."""
    rows = has.nonzero()[:, 0]
    xc = x[:, cols]
    own = xc[idx[rows]]
    s_first = nb["S_i"][rows, 0]
    firsts = {"S": xc[s_first], "G": nb["G_v"][rows, 0], "SN": nb["SN_v"][rows, 0], "SF": nb["SF_v"][rows, 0],
              "RS": rs_first[rows]}
    return {"rows": int(len(rows)), "channels": len(cols),
            "s_in_near": int(nb["s_in_near"][rows].long().sum()),
            "s_first_in_near": int(nb["s_first_in_near"][rows].sum()),
            "s_first_in_g": int((s_first[:, None] == nb["G_i"][rows]).any(-1).sum()),
            "matches": {f: int((v == own).sum()) for f, v in firsts.items()}}


@torch.no_grad()
def scene_rows(model, extras: dict, ply: Path, index: int, rows: int, e082: dict, device) -> dict:
    """Per stream: E082's rows (checked), FM's masses (copied from E082's cache), the near candidates, and per channel
    group the three forms' neighbours, the descriptive counts and the check of S against E082's cache."""
    xyz, fea, _ = parts_of(ply, device="cpu")
    first = slice(0, FIRST)
    p = prepare(model, xyz[first].cuda(), fea[first].cuda())
    generator = torch.Generator().manual_seed(DEV_SEED + index)      # E081's and E082's: the same rows
    out = {"gaussians": p["n"], "streams": {}}
    for s in STREAMS:
        e = e082[s]
        grids = Grids(model, p, s)
        n = grids.n
        idx = torch.randperm(n, generator=generator)[: min(rows, n)]
        x_all = _stream_tensors(p, s)[1].float().cpu()
        if not torch.equal(x_all[idx], e["x"]):
            raise ValueError(f"{s}: the rows' symbols differ from E082's")
        cum = list(grids.cum)
        stage = stages_of(idx, cum)
        if cum != list(e["cum"]) or not torch.equal(stage.to(torch.int8), e["stage"]):
            raise ValueError(f"{s}: the rows' stages differ from E082's")
        pos = grids.xyz.float().clone()
        keys = all_keys(extras[s], p, s, grids)
        del grids
        torch.cuda.empty_cache()
        near = near_candidates(pos, idx, stage, cum, device)
        if not torch.equal(near["has"], e["has"]):
            raise ValueError(f"{s}: the rows with a memory differ from E082's")
        d = {"gaussians": p["n"], "part_rows": n, "cum": cum, "x": e["x"], "q": e["q"], "p_fm": e["p_fm"],
             "c_fm": e["c_fm"], "stage": e["stage"], "has": near["has"], "groups": {}, "describe": {},
             "s_check": 0.0, "s_value_rows": 0}
        for j, cols in enumerate(channel_groups(s)):
            nb = local_neighbours(keys[j], x_all, idx, stage, cum, cols, near, device)
            g82 = e["groups"][j]
            rows_m = near["has"].nonzero()[:, 0]
            ref = g82["S_d"][rows_m]
            d["s_check"] = max(d["s_check"], ((nb["S_d"][rows_m] - ref).abs().max()
                                              / ref.abs().max().clamp_min(1e-12)).item())
            d["s_value_rows"] += int((x_all[:, cols][nb["S_i"][rows_m]] != g82["S_v"][rows_m]).flatten(1).any(-1).sum())
            d["describe"][j] = describe(nb, x_all, idx, cols, near["has"], g82["RS_v"][:, 0])
            d["groups"][j] = {f: {"v": nb[f"{f}_v"], "d": nb[f"{f}_d"]} for f in FORMS}
            del nb
        if d["s_check"] > S_TOLERANCE:
            raise ValueError(f"{s}: the top {K} by the key differ from E082's S by {d['s_check']:.2e}")
        out["streams"][s] = d
        del keys, x_all, pos, near
        torch.cuda.empty_cache()
    del p
    torch.cuda.empty_cache()
    return out


def file_of(cache: Path, sid: str, stream: str) -> Path:
    return cache / f"dev_{sid}_{stream}.pt"


def form_file(cache: Path, sid: str, stream: str, j: int, form: str) -> Path:
    return cache / f"dev_{sid}_{stream}_g{j}_{form}.pt"


def save_scene(cache: Path, sid: str, res: dict) -> None:
    for s, d in res["streams"].items():
        for j, forms in d["groups"].items():
            for f, t in forms.items():
                torch.save(t, form_file(cache, sid, s, j, f))
        torch.save({k: v for k, v in d.items() if k != "groups"}, file_of(cache, sid, s))


def stage_rows(cache: Path, dev: list[Path], rows: int, device, e082_cache: Path = E082_CACHE) -> None:
    from .fcgs_scene_adapt import base_model

    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False          # exact float32 products (as E081's and E082's search)
    try:
        todo = [(i, ply) for i, ply in enumerate(dev)
                if not all(file_of(cache, scene_id(ply)[:12], s).exists() for s in STREAMS)]
        if not todo:
            return
        model, extras = base_model("FM")
        for i, ply in todo:
            t0 = time.time()
            sid = scene_id(ply)[:12]
            e082 = {s: torch.load(e082_file(e082_cache, sid, s), weights_only=False) for s in STREAMS}
            res = scene_rows(model, extras, ply, i, rows, e082, device)
            del e082
            save_scene(cache, sid, res)
            print(f"[E083] rows {i} {sid}: {time.time() - t0:.1f} s (S check "
                  f"{max(res['streams'][s]['s_check'] for s in STREAMS):.2e}, rows with reordered ties "
                  f"{sum(res['streams'][s]['s_value_rows'] for s in STREAMS)})", flush=True)
            del res
        del model, extras
        torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


# ---------------------------------------------------------------- stage 2: fits and measurements

def form_dev(cache: Path, sids: list[str], stream: str, j: int, form: str, base: list[dict]) -> list[dict]:
    """E082's SelfGroup reads a form as its "S" (weights from the form's distances, theta fitted): one dict per scene
    with the rows' symbols, FM's masses, stages, and group j's memory flags, symbols and distances."""
    out = []
    for sid, b in zip(sids, base):
        t = torch.load(form_file(cache, sid, stream, j, form), weights_only=False)
        out.append({"x": b["x"], "p_fm": b["p_fm"], "c_fm": b["c_fm"], "q": b["q"], "stage": b["stage"],
                    "groups": {j: {"has": b["has"], "S_v": t["v"], "S_d": t["d"]}}})
    return out


def stage_fits(cache: Path, dev_ids: list[str], steps: int, device) -> dict:
    """Every stream's fits and measurements; each stream's part is kept in <cache>/fits_<stream>.json."""
    half = len(dev_ids) // 2
    folds = [list(range(half)), list(range(half, len(dev_ids)))]
    report = {"streams": {}}
    for s in STREAMS:
        path = cache / f"fits_{s}.json"
        if path.exists():
            report["streams"][s] = json.loads(path.read_text())
            continue
        t0 = time.time()
        base = [torch.load(file_of(cache, sid, s), weights_only=False) for sid in dev_ids]
        counts = [b["x"].shape[0] for b in base]
        scene_of = torch.repeat_interleave(torch.arange(len(base)), torch.tensor(counts)).to(device)
        fold_rows = [torch.cat([torch.arange(sum(counts[:i]), sum(counts[:i + 1])) for i in f]).to(device)
                     for f in folds]
        all_rows = torch.arange(sum(counts), device=device)
        n = len(dev_ids)
        st = {"scenes": {sid: {"fold": int(i >= half), "rows": counts[i], "part_rows": base[i]["part_rows"],
                               "gaussians": base[i]["gaussians"], "cum": base[i]["cum"],
                               "s_check": base[i]["s_check"], "s_value_rows": base[i]["s_value_rows"],
                               "memory_rows": int(base[i]["has"].sum()),
                               "describe": {str(j): v for j, v in base[i]["describe"].items()},
                               "base_bits": 0.0, "base_by_stage": [0.0] * 4,
                               "held_out": {f: 0.0 for f in FORMS}, "held_out_by_stage": {f: [0.0] * 4 for f in FORMS},
                               "in_sample": {f: 0.0 for f in FORMS}} for i, sid in enumerate(dev_ids)},
              "fits": {}}
        for j, cols in enumerate(channel_groups(s)):
            for form in FORMS:
                g = SelfGroup(form_dev(cache, dev_ids, s, j, form, base), j, cols, "S", device)
                if form == FORMS[0]:
                    sums = stage_sums(g, all_rows, scene_of, n, None, None).cpu()
                    for i, sid in enumerate(dev_ids):
                        st["scenes"][sid]["base_bits"] += float(sums[i].sum())
                        for t in range(4):
                            st["scenes"][sid]["base_by_stage"][t] += float(sums[i, t])
                for k, fold in enumerate(folds):
                    t1 = time.time()
                    fitted = fit_group(g, fold_rows[k], steps, LR)
                    held = stage_sums(g, fold_rows[1 - k], scene_of, n, "S", fitted).cpu()
                    own = stage_sums(g, fold_rows[k], scene_of, n, "S", fitted).cpu()
                    for i in folds[1 - k]:
                        sc = st["scenes"][dev_ids[i]]
                        sc["held_out"][form] += float(held[i].sum())
                        for t in range(4):
                            sc["held_out_by_stage"][form][t] += float(held[i, t])
                    for i in fold:
                        st["scenes"][dev_ids[i]]["in_sample"][form] += float(own[i].sum())
                    alpha = torch.sigmoid(fitted["a"])
                    st["fits"][f"{form}/fold{k}/group{j}"] = {
                        "curve": fitted["curve"], "alpha_mean": alpha.mean().item(), "alpha_max": alpha.max().item(),
                        "h_over_q_median": torch.exp(fitted["eta"]).median().item(),
                        "tau_over_dbar": torch.exp(fitted["theta"]).item(), "dbar": fitted["dbar"].item(),
                        "effective_neighbours": g.weights_entropy(fold_rows[1 - k], fitted["theta"], fitted["dbar"]),
                        "seconds": round(time.time() - t1, 1)}
                    print(f"[E083] fit {s} group {j} {form} fold {k}: {time.time() - t1:.1f} s", flush=True)
                del g
                torch.cuda.empty_cache()
        st["seconds"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(st, indent=1))
        report["streams"][s] = st
        del base
    return report


def e082_base_bits(path: Path = E082_REPORT) -> dict:
    """{scene: {stream: base bits}} from E082's report (empty if it is not there)."""
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    return {sid: {s: sc["streams"][s]["base_bits"] for s in sc["streams"]} for sid, sc in r["scenes"].items()}


def report_of(fits: dict, steps: int) -> dict:
    """The probe's report: per scene and stream the bits, the stages, the descriptive counts and the checks; the
    fits; the settings; the pairing with E082 (the largest relative difference of FM's bits per scene and stream)."""
    out = {"settings": {"rows": ROWS, "k": K, "near": NEAR, "wide": WIDE, "steps": steps, "lr": LR,
                        "a_start": A_START, "floor": FLOOR, "s_tolerance": S_TOLERANCE},
           "scenes": {}, "fits": {}}
    for s, st in fits["streams"].items():
        for key, f in st["fits"].items():
            out["fits"][f"{s}/{key}"] = f
        for sid, sc in st["scenes"].items():
            o = out["scenes"].setdefault(sid, {"fold": sc["fold"], "gaussians": sc["gaussians"], "streams": {}})
            o["streams"][s] = {k: sc[k] for k in ("rows", "part_rows", "cum", "memory_rows", "s_check",
                                                   "s_value_rows", "describe", "base_bits", "base_by_stage",
                                                   "held_out", "held_out_by_stage", "in_sample")}
    e082 = e082_base_bits()
    diffs = [abs(out["scenes"][sid]["streams"][s]["base_bits"] - e082[sid][s]) / e082[sid][s]
             for sid in out["scenes"] if sid in e082 for s in out["scenes"][sid]["streams"] if s in e082[sid]]
    out["pairing_with_e082"] = {"pairs": len(diffs), "max_relative_difference": max(diffs) if diffs else None}
    return out


# ---------------------------------------------------------------- the trial

def peak(label: str, t0: float) -> dict:
    out = {"stage": label, "seconds": round(time.time() - t0, 1),
           "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
           "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
    print(f"[E083] trial {out}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    return out


def trial(dev: list[Path], rows: int, e082_cache: Path = E082_CACHE) -> list[dict]:
    """Stage 1 on the largest dev scene (a full part of 1M Gaussians: the largest memory; the checks printed);
    stage 2 on made-up data of the full size (one fea group: the most channels per group; three fit steps per
    form)."""
    from ..fcgs_token_train import vertex_count
    from .fcgs_scene_adapt import base_model

    device = "cuda"
    out = []
    largest = max(range(len(dev)), key=lambda i: vertex_count(dev[i]))
    sid = scene_id(dev[largest])[:12]
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, extras = base_model("FM")
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            e082 = {s: torch.load(e082_file(e082_cache, sid, s), weights_only=False) for s in STREAMS}
            res = scene_rows(model, extras, dev[largest], largest, rows, e082, device)
            del e082
            save_scene(Path(tmp), sid, res)
            for s in STREAMS:
                d = res["streams"][s]
                dsc = d["describe"]
                n_rows = sum(v["rows"] for v in dsc.values())
                print(f"[E083] trial rows {sid} {s}: part {d['part_rows']} rows, with a memory "
                      f"{int(d['has'].sum())}, S check {d['s_check']:.2e}, rows with reordered ties "
                      f"{d['s_value_rows']}, S's 16 in C64 {sum(v['s_in_near'] for v in dsc.values()) / max(1, n_rows):.2f}",
                      flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    del model, extras, res
    torch.cuda.empty_cache()
    out.append(peak("rows and neighbours (the largest dev scene)", t0))

    t0 = time.time()
    generator = torch.Generator().manual_seed(0)
    cols = list(range(64))
    n_scenes = 20
    for form in FORMS:
        fake = []
        for _ in range(n_scenes):
            p_fm = torch.rand(rows, 64, generator=generator, dtype=torch.float64)
            has = torch.rand(rows, generator=generator) > 1 / 6
            fake.append({"x": torch.randint(-20, 20, (rows, 64), generator=generator).float(), "p_fm": p_fm,
                         "c_fm": 1.0 - p_fm, "q": torch.ones(64),
                         "stage": torch.where(has, torch.randint(1, 4, (rows,), generator=generator), 0).to(torch.int8),
                         "groups": {0: {"has": has, "S_d": torch.rand(rows, K, generator=generator),
                                        "S_v": torch.randint(-20, 20, (rows, K, 64), generator=generator).float()}}})
        n = n_scenes * rows
        scene_of = torch.repeat_interleave(torch.arange(n_scenes), rows).to(device)
        g = SelfGroup(fake, 0, cols, "S", device)
        fitted = fit_group(g, torch.arange(n // 2, device=device), 3, LR)
        stage_sums(g, torch.arange(n, device=device), scene_of, n_scenes, "S", fitted)
        g.weights_entropy(torch.arange(n // 2, n, device=device), fitted["theta"], fitted["dbar"])
        del g, fake
        torch.cuda.empty_cache()
    out.append(peak("fits (one fea group, full size, three steps per form)", t0))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args(argv)
    dev = dev_scenes(args.scenes)
    if args.trial:
        trial(dev, args.rows)
        return 0
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dev_ids = [scene_id(p)[:12] for p in dev]
    stage_rows(args.cache, dev, args.rows, "cuda")
    fits = stage_fits(args.cache, dev_ids, args.steps, "cuda")
    (args.out / "memory_locality.json").write_text(json.dumps(report_of(fits, args.steps), indent=1))
    print(f"[E083] report: {args.out / 'memory_locality.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
