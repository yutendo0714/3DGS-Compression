"""E084 hand probe (descriptive; no reading uses it), 2026-12-17: a posterior over the copy source.

M's memory (gsclab.fcgs_memory) gives each channel c of a row's channel group j the probability
    P(x_c) = sum_k wbar_k lik_k(c),   lik_k(c) = (1 - M_c) P_FM(x_c) + M_c K(x_c; v_kc, h_c)
with wbar the attention's 16 largest weights over the 64 candidates (renormalised), M_c the memory's share of the
mixture (softmax of [FM's logits, the memory logit]), P_FM FM's own probability, K the bin mass of a Gaussian at
candidate k's symbol v_kc with the head's width h_c. The channels are coded independently given these: a product
of per-channel mixtures. When a row copies one candidate in every channel, a mixture of products (one source k for
the row) is sharper: the decoder can update the weights with the row's channels decoded so far,
    pi_k(c) proportional to wbar_k exp(tau sum_{c' decoded before c} log lik_k(c')),
which is Bayes' rule for "the row's source is k" at tau = 1 (as XM's copy experts and context mixing weigh their
predictors by how well they predicted the symbols so far). It stays decodable: FCGS codes a stream's channel groups
in order (fea 4 x 64 channels, feq the 3 colours, geo one group), the head's outputs of a group need only earlier
groups, and the candidates' symbols are decoded before the row.

Variants (M's seed-0 checkpoint as it is: no head is trained for them):
    M        the head's own mixture (checked against group_bits);
    G<tau>   one posterior per group from the row's earlier groups (FCGS's order as it is; fea and feq only differ);
    C<tau>   a posterior per channel from every channel decoded before it (channel by channel inside a group: more
             sequential steps for the arithmetic coder; geo's 8 channels in their order);
    oracle   the best single component of the 16 for the whole group plus log2(16) bits to name it (an encoder's
             choice sent as an index, as a block vector of intra block copy; descriptive only).
Per scene, part, stream and stage: rows, memory_rows, the ideal bits of fm, M, M_check (group_bits), each variant,
and the largest weight (M's wbar, the posterior of C1 at a group's last channel), summed over the memory rows.

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_posterior_probe.py cap_gb out.json run_dir scenes rows_per_stage arm=M seed=0 steps=20000
(scenes: the first n dev scenes; rows_per_stage 0 = every row, else the first rows of each stage of each part, a
smoke test: then the totals are not compared with results.json)
"""
import json
import math
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
CAP, OUT, RUN, SCENES, ROWS, OVERRIDES = (float(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]),
                                          int(sys.argv[5]), sys.argv[6:])
CARD = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
torch.cuda.set_per_process_memory_fraction(CAP / CARD)

from gsclab import fcgs_memory_train as T                                   # noqa: E402
from gsclab.fcgs_memory import EVAL_ROWS, _normal_mass, group_bits, group_slices   # noqa: E402
from gsclab.fcgs_train import parts_of, scene_id, splits                     # noqa: E402

ROOT = "/workspace/3DGS-Compression"
cfg = T.load_config(f"{ROOT}/configs/fcgs/e084.yaml", OVERRIDES + [f"checkpoint={RUN}/checkpoint.pt"])
arm = cfg["arm"]
assert T.ARMS[arm][0] == "memory" and not T.content_of(arm), "the probe reads the memory form without content"
model, extras, heads = T.trained_heads(cfg)
dev = splits()["dev"][:SCENES]
expected = json.load(open(f"{RUN}/results.json"))["fcgs"]["dev"]
TAUS = (0.5, 1.0)
VARIANTS = ("M", *(f"G{t}" for t in TAUS), *(f"C{t}" for t in TAUS), "oracle")
SUMS = ("fm", "M_check", *VARIANTS, "wmax_M", "wmax_C1", "mismatch")
FLOOR = 1e-9                                       # group_bits' floor of a symbol's probability


def bits_of(p: torch.Tensor) -> torch.Tensor:
    return -torch.log2(torch.clamp(p, min=FLOOR))


@torch.no_grad()
def group_variants(x, q, sub, mem_j, values, top, before):
    """One channel group of a pass of rows. x, q [p, c]; sub FM's components [(mean, scale, logit) each [p, c]];
    mem_j the head's (means [p, m, c], width [p, c], logit [p, c], log w [p, m]); values [p, K, c] the K candidates'
    symbols; top [p, m] the head's components (indices into the K); before [p, K] float64: the summed log-likelihood
    of the row's earlier groups under each candidate as the source. Returns ({variant: [p] bits}, the group's
    summed log-likelihood [p, K], the posterior's largest weight at the group's last channel [p]); the
    variants' dict also holds "mismatch" [p]: 1 where the recomputed components are not the head's."""
    means, width, logit, logw = mem_j
    # rows whose recomputed components differ from the head's (counted on the GPU: a check here would wait for it)
    mismatch = (torch.gather(values, 1, top[..., None].expand(-1, -1, values.shape[2])) != means).flatten(1).any(1)
    L = torch.stack([b[2] for b in sub], -1)                                             # [p, c, B]
    mass_b = torch.stack([_normal_mass(x, m, s, q) for m, s, _ in sub], -1)              # [p, c, B]
    share = torch.softmax(torch.cat([L, logit[..., None]], -1), -1)[..., -1].double()    # M_c [p, c]
    p_fm = (torch.softmax(L, -1) * mass_b).sum(-1).double()                              # [p, c]
    K = _normal_mass(x[..., None], values.transpose(1, 2), width[..., None], q[..., None]).double()   # [p, c, K]
    lik = (1 - share)[..., None] * p_fm[..., None] + share[..., None] * K                # [p, c, K]
    loglik = torch.log(lik.clamp_min(1e-300))
    idx = top[:, None, :].expand(-1, x.shape[1], -1)
    lik_top = torch.gather(lik, 2, idx)                                                  # [p, c, m]
    prior = logw.double()                                                                # [p, m]
    out = {"M": bits_of((lik_top * prior.exp()[:, None, :]).sum(-1)).sum(-1)}
    s_top = torch.gather(before, 1, top)                                                 # [p, m]
    excl = torch.gather(torch.cumsum(loglik, 1) - loglik, 2, idx)                        # [p, c, m]
    wlast = None
    for tau in TAUS:
        pg = torch.softmax(prior + tau * s_top, -1)
        out[f"G{tau}"] = bits_of((lik_top * pg[:, None, :]).sum(-1)).sum(-1)
        pc = torch.softmax(prior[:, None, :] + tau * (s_top[:, None, :] + excl), -1)    # [p, c, m]
        out[f"C{tau}"] = bits_of((lik_top * pc).sum(-1)).sum(-1)
        if tau == 1.0:
            wlast = pc[:, -1].max(-1).values
    out["oracle"] = (-torch.log2(lik_top.clamp_min(FLOOR))).sum(1).min(-1).values + math.log2(top.shape[1])
    out["mismatch"] = mismatch.double()
    return out, loglik.sum(1), wlast


@torch.no_grad()
def probe(extra, head, p: dict, s: str, part_key: str) -> list:
    """stream_bits' loop for one stream of a part with the variants: [stage] -> {rows, memory_rows, SUMS...}."""
    grids = T.Grids(model, p, s)
    pos = T.Positions(grids.xyz, grids.cum)
    _, x_all, _ = T._stream_tensors(p, s)
    out = []
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        if ROWS:
            hi = min(hi, lo + ROWS)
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
                comps, ys = T.base_components(model, extra, s, r)
                n = len(idx)
                slices = group_slices(s)
                if found is None:                     # stage 0: FM's bits in every variant
                    for j, sl in enumerate(slices):
                        sub = [(m[:, sl], sc[:, sl], lg[:, sl]) for m, sc, lg in comps]
                        b = group_bits(r["x"][:, sl], r["q"][:, sl], sub, None).double().sum()
                        for k in ("fm", "M_check", *VARIANTS):
                            acc[k] += b
                    del ctx, r, comps, ys
                    continue
                feats = T.candidate_features(x_all, r["q"][0], found, pos.offsets(idx.cpu().numpy(), found),
                                             x_all.device, None)
                mem = head(ys, feats, r["q"][0])
                valid = torch.as_tensor(found["valid"], device=idx.device)
                memory_rows += int(found["valid"].sum())
                for a in range(0, n, EVAL_ROWS):          # the head's own passes
                    ps = slice(a, min(a + EVAL_ROWS, n))
                    f = {k: v[ps] for k, v in feats.items()}
                    keys = head.keys(f)
                    before = torch.zeros(ps.stop - ps.start, feats["values"].shape[1], dtype=torch.float64,
                                         device=idx.device)
                    vpass = valid[ps]
                    for j, sl in enumerate(slices):
                        w_all = head.attention(ys[j][ps], keys, f["logd"])
                        w, top = torch.topk(w_all, head.components, dim=1)
                        x, q = r["x"][ps, sl], r["q"][ps, sl]
                        sub = [(m[ps, sl], sc[ps, sl], lg[ps, sl]) for m, sc, lg in comps]
                        mem_j = tuple(t[ps] for t in mem[j])
                        bits, ll, wlast = group_variants(x, q, sub, mem_j, f["values"][:, :, sl], top, before)
                        before = before + ll
                        acc["fm"] += group_bits(x, q, sub, None).double().sum()
                        acc["M_check"] += group_bits(x, q, sub, mem_j).double().sum()
                        for k, v in bits.items():
                            acc[k] += v.sum()
                        if j == len(slices) - 1:
                            wn = w / w.sum(-1, keepdim=True)
                            acc["wmax_M"] += torch.where(vpass, wn.max(-1).values.double(), 0.0).sum()
                            acc["wmax_C1"] += torch.where(vpass, wlast, 0.0).sum()
                del ctx, r, feats, comps, ys, mem
            del built
        out.append({"rows": hi - lo, "memory_rows": memory_rows, **{k: v.item() for k, v in acc.items()}})
    return out


result = {"run": RUN, "overrides": OVERRIDES, "arm": arm, "cap_gib": CAP, "rows_per_stage": ROWS, "taus": TAUS,
          "scenes": {}, "check": {}}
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
            rec[s] = probe(extras[s], heads[s], T.stream_view(whole, s), s, f"{sid}/{k}")
            torch.cuda.empty_cache()
        rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
        rec["seconds"] = round(time.time() - t1)
        del whole
        parts.append(rec)
        summary = {}
        for s in T.STREAMS:
            tot = {v: sum(st[v] for st in rec[s]) for v in ("fm", "M", "M_check", "C1.0", "G1.0", "oracle")}
            summary[s] = " ".join(f"{v} {100 * (1 - tot[v] / tot['fm']):.3f}" for v in ("M", "G1.0", "C1.0", "oracle"))
            summary[s] += f" (check {abs(tot['M'] - tot['M_check']) / tot['M_check']:.1e})"
        print(sid[:8], k, rec["seconds"], "s", rec["peak_gib"], "GiB", summary, flush=True)
    result["scenes"][sid] = parts
    if not ROWS:
        result["check"][sid] = {s: {key: [sum(st[mine] for p in parts for st in p[s]), expected[sid][s][key]]
                                    for mine, key in (("M_check", "ideal"), ("fm", "fm"))} for s in T.STREAMS}
    json.dump(result, open(OUT, "w"))
    del xyz, fea
    torch.cuda.empty_cache()

if result["check"]:
    result["check_worst_relative"] = max(abs(a - b) / b for v in result["check"].values() for s in v.values()
                                         for a, b in s.values())
result["seconds"] = round(time.time() - t0)
json.dump(result, open(OUT, "w"))
print("done", result["seconds"], "s; worst relative difference from results.json", result.get("check_worst_relative"),
      flush=True)
