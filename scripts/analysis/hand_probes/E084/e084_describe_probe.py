"""E084 hand probe (descriptive; no reading uses it), 2026-12-16: phase 1's descriptions that the registered
gsclab.analysis.fcgs_memory_form does not compute (the note's 記述: per stage, the attention's effective number of
candidates; the 12-16 04:26 entry's promise: the memory's logit and width at M's 20,000-step checkpoint), from one
finished run's checkpoint on every part of the 20 dev scenes. The bits take the evaluation's own path
(gsclab.fcgs_memory_train.stream_bits' loop: the same pieces, candidates, head calls and group_bits); only the
accounting is added, and the stages' sums are checked against the run's results.json.

Per scene, part, stream and stage:
  rows; ideal bits with the head ("ideal") and FM's own on the same rows ("fm");
  over the rows with candidates (memory_rows; stages 1-3 of the memory forms, every row of L):
    mass     the memory's share of the mixture: the summed weights of its 16 components, mean over the channels;
    eff      the attention's effective number of candidates exp(H) (H the entropy, in nats, of the heads' averaged
             weights over the 64 candidates; memory forms), mean over the channel groups;
    wmax     the attention's largest weight (memory forms), mean over the channel groups;
    eq_near  the share of symbols equal to the first candidate's symbol (|x - v| < q / 2; the nearest for M and
             MC, a random one for R);
    eq_top   the share of symbols equal to one of the 16 components' means;
    eq_any   the share of symbols equal to one of the 64 candidates' symbols (candidate forms).
  (each a sum over the rows: divide by memory_rows)
    nz       the number of symbols that are not 0 (|x| >= q / 2; most of fea's latent channels are 0, which makes
             the shares above trivial there); eq_near_nz, eq_top_nz, eq_any_nz: how many of those equal the
             first candidate's, one of the 16 means, one of the 64 (counts: divide by nz).
Per stream: the memory's logit and width (in steps) of the first SAMPLE rows with candidates of every piece: mean
and quantiles (the 04:26 entry's form).
Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_describe_probe.py cap_gb out.json run_dir arm=.. seed=.. steps=..
(run_dir holds checkpoint.pt and results.json; the overrides are the run's own)
"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
CAP, OUT, RUN, OVERRIDES = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
CARD = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
torch.cuda.set_per_process_memory_fraction(CAP / CARD)

from gsclab import fcgs_memory_train as T                        # noqa: E402
from gsclab.fcgs_memory import EVAL_ROWS, group_bits, group_slices   # noqa: E402
from gsclab.fcgs_train import parts_of, scene_id, splits          # noqa: E402

ROOT = "/workspace/3DGS-Compression"
cfg = T.load_config(f"{ROOT}/configs/fcgs/e084.yaml", OVERRIDES + [f"checkpoint={RUN}/checkpoint.pt"])
arm = cfg["arm"]
MEMORY = T.ARMS[arm][0] == "memory"
model, extras, heads = T.trained_heads(cfg)
dev = splits()["dev"]
expected = json.load(open(f"{RUN}/results.json"))["fcgs"]["dev"]
SAMPLE = 4
SUMS = ("ideal", "fm", "mass", "eff", "wmax", "eq_near", "eq_top", "eq_any", "nz", "eq_near_nz", "eq_top_nz",
        "eq_any_nz")
samples = {s: {"logit": [], "width": []} for s in T.STREAMS}


def equal(x: torch.Tensor, v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """x [n, ..., c] equal to v (the same quantisation cell): |x - v| < q / 2."""
    return (x - v).abs() < 0.5 * q


@torch.no_grad()
def attention_stats(head, ys: list, feats: dict, valid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[n] exp(H) and the largest weight of the attention over the candidates, mean over the channel groups, in
    passes of EVAL_ROWS rows (as the head's own evaluation; rows without memory read 0)."""
    n = ys[0].shape[0]
    eff = torch.zeros(n, dtype=torch.float64, device=ys[0].device)
    wmax = torch.zeros_like(eff)
    groups = len(head.groups)
    for a in range(0, n, EVAL_ROWS):
        sl = slice(a, min(a + EVAL_ROWS, n))
        f = {k: v[sl] for k, v in feats.items()}
        keys = head.keys(f) if not head.content else None
        for j in range(groups):
            w = head.attention(ys[j][sl], keys if keys is not None else head.keys(f, j), f["logd"])
            ent = -(w * torch.log(w.clamp_min(1e-30))).sum(-1)
            eff[sl] += torch.exp(ent).double() / groups
            wmax[sl] += w.max(-1).values.double() / groups
    return torch.where(valid, eff, 0.0), torch.where(valid, wmax, 0.0)


@torch.no_grad()
def describe(extra, head, p: dict, s: str, part_key: str) -> list:
    """stream_bits' loop for one stream of a part, with the descriptions per stage: [stage] -> {rows, memory_rows,
    SUMS...}."""
    grids = T.Grids(model, p, s)
    pos = T.Positions(grids.xyz, grids.cum)
    _, x_all, q_all = T._stream_tensors(p, s)
    store = (torch.zeros(T.candidate_rows(grids.cum), len(T.channel_groups(s)), T.CONTENT_DIM, dtype=torch.float16)
             if T.content_of(arm) else None)
    out = []
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        acc = {k: torch.zeros((), dtype=torch.float64, device=x_all.device) for k in SUMS}
        memory_rows = 0
        if hi > lo:
            built = grids.build(g) if g > 0 else None
            for i in range(lo, hi, cfg["eval_chunk"]):
                idx = torch.arange(i, min(i + cfg["eval_chunk"], hi), device=grids.xyz.device)
                ctx = (grids.read(built, grids.xyz[idx]) if built is not None
                       else grids.xyz.new_zeros(len(idx), 12 * grids.width))
                r = T._rows(p, s, grids, idx, torch.cat([ctx, grids.freq[idx]], -1))
                found = T.find(pos, idx.cpu().numpy(), arm, cfg["candidates"],
                               T.candidates_rng(int(cfg["seed"]), f"{part_key}/{g}/{i}", s))
                feats = None
                if found is not None:
                    feats = T.candidate_features(x_all, r["q"][0], found, pos.offsets(idx.cpu().numpy(), found),
                                                 x_all.device, store)
                comps, ys = T.base_components(model, extra, s, r)
                if store is not None and g < 3:
                    store[idx.cpu()] = T.project(s, ys).cpu()
                mem = head(ys, feats, r["q"][0])
                n = len(idx)
                # which rows have candidates: from the CPU copy (no wait for the GPU)
                valid_np = found["valid"] if found is not None else np.ones(n, dtype=bool)
                valid = torch.as_tensor(valid_np, device=idx.device)
                memory_rows += int(valid_np.sum())
                take = torch.as_tensor(np.nonzero(valid_np)[0][:SAMPLE], device=idx.device)
                c_all = r["x"].shape[1]
                mass = torch.zeros(n, dtype=torch.float64, device=idx.device)
                eq_top = torch.zeros_like(mass)
                top_nz = torch.zeros_like(mass)
                nonzero = (r["x"].abs() >= 0.5 * r["q"])                                # [n, C]: symbol not 0
                lg_piece, wd_piece = [], []
                for j, sl in enumerate(group_slices(s)):
                    x, q = r["x"][:, sl], r["q"][:, sl]
                    sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                    acc["ideal"] += group_bits(x, q, sub, mem[j]).double().sum()
                    acc["fm"] += group_bits(x, q, sub, None).double().sum()
                    means, width, logit, logw = mem[j]
                    logits = torch.cat([torch.stack([b[2] for b in sub], -1), logit[..., None] + logw[:, None, :]], -1)
                    probs = torch.softmax(logits, -1)                                   # [n, c, B + 16]
                    mass += probs[..., len(sub):].sum(-1).double().sum(-1) / c_all
                    hit = equal(x[:, None, :], means, q[:, None, :]).any(1)              # [n, c]
                    eq_top += hit.double().sum(-1) / c_all
                    top_nz += (hit & nonzero[:, sl]).double().sum(-1)
                    lg_piece.append(logit[take].float().flatten())
                    wd_piece.append((width[take] / q[take]).float().flatten())
                samples[s]["logit"].append(torch.cat(lg_piece).cpu().numpy())
                samples[s]["width"].append(torch.cat(wd_piece).cpu().numpy())
                acc["mass"] += torch.where(valid, mass, 0.0).sum()
                acc["eq_top"] += torch.where(valid, eq_top, 0.0).sum()
                acc["nz"] += torch.where(valid, nonzero.double().sum(-1), 0.0).sum()
                acc["eq_top_nz"] += torch.where(valid, top_nz, 0.0).sum()
                if feats is not None:
                    x, q = r["x"], r["q"]
                    near_hit = equal(x, feats["values"][:, 0, :], q)
                    acc["eq_near"] += torch.where(valid, near_hit.double().mean(-1), 0.0).sum()
                    acc["eq_near_nz"] += torch.where(valid, (near_hit & nonzero).double().sum(-1), 0.0).sum()
                    anyc = torch.zeros(n, dtype=torch.float64, device=idx.device)
                    any_nz = torch.zeros_like(anyc)
                    for a in range(0, n, EVAL_ROWS):
                        sl = slice(a, min(a + EVAL_ROWS, n))
                        any_hit = equal(x[sl, None, :], feats["values"][sl], q[sl, None, :]).any(1)
                        anyc[sl] = any_hit.double().mean(-1)
                        any_nz[sl] = (any_hit & nonzero[sl]).double().sum(-1)
                    acc["eq_any"] += torch.where(valid, anyc, 0.0).sum()
                    acc["eq_any_nz"] += torch.where(valid, any_nz, 0.0).sum()
                    if MEMORY:
                        eff, wmax = attention_stats(head, ys, feats, valid)
                        acc["eff"] += eff.sum()
                        acc["wmax"] += wmax.sum()
                del ctx, r, feats, comps, ys, mem
            del built
        out.append({"rows": hi - lo, "memory_rows": memory_rows, **{k: v.item() for k, v in acc.items()}})
    return out


result = {"run": RUN, "overrides": OVERRIDES, "arm": arm, "cap_gib": CAP, "scenes": {}, "check": {}}
t0 = time.time()
for ply in dev:
    sid = scene_id(ply)
    xyz, fea, count = parts_of(ply, device="cpu")
    parts = []
    for k in range(count):
        t1 = time.time()
        rows = slice(k * T.fb.STEP, (k + 1) * T.fb.STEP)
        torch.cuda.reset_peak_memory_stats()
        whole = T.parked(T.prepare(model, xyz[rows].cuda(), fea[rows].cuda()))
        torch.cuda.empty_cache()
        rec = {"gaussians": whole["n"]}
        for s in T.STREAMS:
            rec[s] = describe(extras[s], heads[s], T.stream_view(whole, s), s, f"{sid}/{k}")
            torch.cuda.empty_cache()
        rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        rec["seconds"] = round(time.time() - t1)
        del whole
        parts.append(rec)
        print(sid[:8], k, rec["seconds"], "s", rec["peak_gib"], "GiB", {s: round(100 * (1 - sum(
            st["ideal"] for st in rec[s]) / sum(st["fm"] for st in rec[s])), 3) for s in T.STREAMS}, flush=True)
    result["scenes"][sid] = parts
    result["check"][sid] = {s: {key: [sum(st[key] for p in parts for st in p[s]), expected[sid][s][key]]
                                for key in ("ideal", "fm")} for s in T.STREAMS}
    json.dump(result, open(OUT, "w"))
    del xyz, fea
    torch.cuda.empty_cache()

worst = max(abs(a - b) / b for v in result["check"].values() for s in v.values() for a, b in s.values())
result["check_worst_relative"] = worst
quant = (0.1, 0.5, 0.9, 0.99)
result["samples"] = {}
for s, d in samples.items():
    if not d["logit"]:
        continue
    lg, wd = np.concatenate(d["logit"]), np.concatenate(d["width"])
    result["samples"][s] = {"values": int(lg.size), "logit_mean": float(lg.mean()),
                            "logit_q": [float(np.quantile(lg, a)) for a in quant], "logit_max": float(lg.max()),
                            "width_q": [float(np.quantile(wd, a)) for a in quant]}
result["seconds"] = round(time.time() - t0)
json.dump(result, open(OUT, "w"))
print("done", result["seconds"], "s; worst relative difference from results.json", worst, flush=True)
