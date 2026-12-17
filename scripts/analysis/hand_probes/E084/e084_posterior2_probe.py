"""E084 hand probe 2 (descriptive; no reading uses it), 2026-12-17: the posterior over the copy source, continued.

Probe 1 (e084_posterior_probe.py) found, on dev's first 6 scenes, that a per-channel posterior over the 16 components
(C<tau>: wbar_k exp(tau sum_{c' before c} log lik_k(c')), lik_k = (1 - M_c) P_FM + M_c K_k) saves about 1.4 % of all
bits beyond M at tau 0.5 (1.2 % at tau 1), and that a per-group posterior (G) does not help. This probe asks:
    C<tau>   the same per-channel posterior at tau 0.25, 0.5, 0.75 (where the best tau lies);
    F<tau>   a posterior over the source that includes FM itself: hypotheses {FM, component 1..16}, the prior at
             channel c is M's mixture (1 - M_c for FM, M_c wbar_k for component k), the evidence is each hypothesis's
             own likelihood of the row's channels decoded before c (P_FM, or the component's bin mass K_k alone):
                 pi_h(c) proportional to prior_h(c) exp(tau sum_{c' before c} log P_h(x_c')),
             so a row that keeps matching a candidate moves its mass from FM to the memory (M's share M_c is fixed
             per channel; C<tau> only re-weighs the components). tau 0.25, 0.5, 1. With no channel decoded before c,
             F equals M (as C does).
    XC<b>, XF<b>  geo only (fea and feq: C0.5 and F0.5): C0.5 and F0.5 with the prior of each component raised by
             b nats when its candidate's colour symbols equal the row's exactly (fea rows: the 256 latent symbols;
             feq rows: the 48 colour symbols; both rows of the same kind). FCGS decodes fea and feq before geo, so
             the decoder knows every row's and every candidate's colour symbols when it decodes geo. b 2 and 6.
    <v>s<S>  C0.5, F0.5 and XF6 with the posterior updated only after each block of S channels (S 2, 4): FCGS's
             arithmetic coder writes about 6 bytes per call-chunk of 10,000 symbols, so coding one channel at a time
             (2,048 rows per piece) would multiply the chunks (fea's coded bits are already 8.4 % above its ideal
             bits; feq 0.3 %, geo 0.1 %); blocks of S channels keep the chunks nearly as full as now.
Every variant keeps FCGS's group order (fea 4 x 64 channels, feq the 3 colours, geo one group); the posterior runs
channel by channel inside a group (more sequential steps for the arithmetic coder), over the earlier groups too.
M's seed-0 checkpoint as it is (no head is trained for these). Per scene, part, stream and stage: rows,
memory_rows, the ideal bits of fm, M, M_check (group_bits), each variant; the memory's mean share of the
mixture over the memory rows' channel cells (M's M_c, and F0.5's posterior share at each channel). For geo also:
the memory rows with a colour copy among their 64 candidates (xc_rows), among the head's 16 (xc_top), with a colour
copy whose 8 geo symbols equal the row's too (xc_geo_equal), and those rows' bits under FM, M and XF6.

Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch):
    python e084_posterior2_probe.py cap_gb out.json run_dir scenes rows_per_stage arm=M seed=0 steps=20000
    python e084_posterior2_probe.py --cpu-check          # the formulas on random tensors (no GPU, no model)
"""
import json
import math
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)

TAUS_C = (0.25, 0.5, 0.75)
TAUS_F = (0.25, 0.5, 1.0)
BETAS = (2.0, 6.0)
SUBS = (2, 4)
VARIANTS = ("M", *(f"C{t}" for t in TAUS_C), *(f"F{t}" for t in TAUS_F), *(f"XC{b:g}" for b in BETAS),
            *(f"XF{b:g}" for b in BETAS), *(f"{v}s{S}" for S in SUBS for v in ("C0.5", "F0.5", "XF6")))
XSUMS = ("xc_rows", "xc_top", "xc_geo_equal", "xc_bits_fm", "xc_bits_M", "xc_bits_XF6")
SUMS = ("fm", "M_check", *VARIANTS, "share_M", "share_F0.5", "cells", "mismatch", *XSUMS)
FLOOR = 1e-9                                       # group_bits' floor of a symbol's probability
TINY = 1e-300


def bits_of(p: torch.Tensor) -> torch.Tensor:
    return -torch.log2(torch.clamp(p, min=FLOOR))


def excl_cumsum(t: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """The sum over the channels before each channel (0 at the first)."""
    return torch.cumsum(t, dim) - t


def block_excl(t: torch.Tensor, size: int) -> torch.Tensor:
    """The sum over the channels of the blocks (of `size` channels, along dim 1) before each channel's own block."""
    c = t.shape[1]
    start = (torch.arange(c, device=t.device) // size) * size          # each channel's block's first channel
    out = torch.cumsum(t, 1).index_select(1, (start - 1).clamp_min(0))
    keep = (start > 0).view(1, c, *([1] * (t.dim() - 2)))
    return torch.where(keep, out, torch.zeros_like(out))


@torch.no_grad()
def group_variants(normal_mass, x, q, sub, mem_j, values, top, before, match=None):
    """One channel group of a pass of rows. x, q [p, c]; sub FM's components [(mean, scale, logit) each [p, c]];
    mem_j the head's (means [p, m, c], width [p, c], logit [p, c], log w [p, m]); values [p, K, c] the K candidates'
    symbols; top [p, m] the head's components (indices into the K); before: the row's earlier groups' summed
    log-likelihoods, {"mix": [p, K] (lik_k), "kern": [p, K] (K_k alone), "fm": [p] (P_FM)}, float64; match
    [p, m] float64 1 where component k's candidate has the row's colour symbols (None: X variants = C0.5, F0.5).
    Returns ({variant: [p] bits, "share_M": [p], "share_F0.5": [p], "mismatch": [p]}, this group's sums as `before`)."""
    means, width, logit, logw = mem_j
    mismatch = (torch.gather(values, 1, top[..., None].expand(-1, -1, values.shape[2])) != means).flatten(1).any(1)
    L = torch.stack([b[2] for b in sub], -1)                                             # [p, c, B]
    mass_b = torch.stack([normal_mass(x, m, s, q) for m, s, _ in sub], -1)               # [p, c, B]
    share = torch.softmax(torch.cat([L, logit[..., None]], -1), -1)[..., -1].double()    # M_c [p, c]
    p_fm = (torch.softmax(L, -1) * mass_b).sum(-1).double()                              # [p, c]
    K = normal_mass(x[..., None], values.transpose(1, 2), width[..., None], q[..., None]).double()   # [p, c, K]
    lik = (1 - share)[..., None] * p_fm[..., None] + share[..., None] * K                # [p, c, K]
    loglik = torch.log(lik.clamp_min(TINY))
    logk = torch.log(K.clamp_min(TINY))
    logfm = torch.log(p_fm.clamp_min(TINY))
    idx = top[:, None, :].expand(-1, x.shape[1], -1)
    lik_top = torch.gather(lik, 2, idx)                                                  # [p, c, m]
    k_top = torch.gather(K, 2, idx)                                                      # [p, c, m]
    prior = logw.double()                                                                # [p, m]
    out = {"M": bits_of((lik_top * prior.exp()[:, None, :]).sum(-1)).sum(-1)}
    s_mix = torch.gather(before["mix"], 1, top)[:, None, :] + torch.gather(excl_cumsum(loglik), 2, idx)   # [p, c, m]
    for tau in TAUS_C:
        pc = torch.softmax(prior[:, None, :] + tau * s_mix, -1)
        out[f"C{tau}"] = bits_of((lik_top * pc).sum(-1)).sum(-1)
    s_kern = torch.gather(before["kern"], 1, top)[:, None, :] + torch.gather(excl_cumsum(logk), 2, idx)   # [p, c, m]
    s_fm = before["fm"][:, None] + excl_cumsum(logfm)                                    # [p, c]
    log_fm_prior = torch.log((1 - share).clamp_min(TINY))                                # [p, c]
    log_mem_prior = torch.log(share.clamp_min(TINY))[..., None] + prior[:, None, :]      # [p, c, m]
    for tau in TAUS_F:
        z = torch.cat([(log_fm_prior + tau * s_fm)[..., None], log_mem_prior + tau * s_kern], -1)   # [p, c, 1+m]
        pz = torch.softmax(z, -1)
        out[f"F{tau}"] = bits_of(pz[..., 0] * p_fm + (pz[..., 1:] * k_top).sum(-1)).sum(-1)
        if tau == 0.5:
            out["share_F0.5"] = (1 - pz[..., 0]).sum(-1)
    for b in BETAS:
        if match is None:
            out[f"XC{b:g}"], out[f"XF{b:g}"] = out["C0.5"], out["F0.5"]
            continue
        lift = b * match[:, None, :]                                                     # [p, 1, m]
        pc = torch.softmax(prior[:, None, :] + lift + 0.5 * s_mix, -1)
        out[f"XC{b:g}"] = bits_of((lik_top * pc).sum(-1)).sum(-1)
        z = torch.cat([(log_fm_prior + 0.5 * s_fm)[..., None], log_mem_prior + lift + 0.5 * s_kern], -1)
        pz = torch.softmax(z, -1)
        out[f"XF{b:g}"] = bits_of(pz[..., 0] * p_fm + (pz[..., 1:] * k_top).sum(-1)).sum(-1)
    for S in SUBS:
        sm = torch.gather(before["mix"], 1, top)[:, None, :] + torch.gather(block_excl(loglik, S), 2, idx)
        pc = torch.softmax(prior[:, None, :] + 0.5 * sm, -1)
        out[f"C0.5s{S}"] = bits_of((lik_top * pc).sum(-1)).sum(-1)
        sk = torch.gather(before["kern"], 1, top)[:, None, :] + torch.gather(block_excl(logk, S), 2, idx)
        sf = before["fm"][:, None] + block_excl(logfm, S)
        for name, lift in (("F0.5", 0.0), ("XF6", None if match is None else 6.0 * match[:, None, :])):
            if lift is None:
                out[f"XF6s{S}"] = out[f"F0.5s{S}"]
                continue
            z = torch.cat([(log_fm_prior + 0.5 * sf)[..., None], log_mem_prior + lift + 0.5 * sk], -1)
            pz = torch.softmax(z, -1)
            out[f"{name}s{S}"] = bits_of(pz[..., 0] * p_fm + (pz[..., 1:] * k_top).sum(-1)).sum(-1)
    out["share_M"] = share.sum(-1)
    out["mismatch"] = mismatch.double()
    return out, {"mix": loglik.sum(1), "kern": logk.sum(1), "fm": logfm.sum(1)}


def cpu_check() -> int:
    """The formulas on random tensors: M equals the mixture; every variant equals M on a group's first channel when
    nothing was decoded before; F at tau -> 0 equals M; C and F favour a candidate the row copies."""
    from gsclab.fcgs_memory import _normal_mass

    g = torch.Generator().manual_seed(0)
    p, c, K, m, B = 6, 5, 10, 4, 3
    q = torch.ones(p, c)
    values = torch.randint(-3, 4, (p, K, c), generator=g).float()
    top = torch.stack([torch.randperm(K, generator=g)[:m] for _ in range(p)])
    x = torch.randint(-3, 4, (p, c), generator=g).float()
    x[0] = values[0, top[0, 1]]                                   # row 0 copies its component 1 exactly
    sub = [(torch.randn(p, c, generator=g), torch.rand(p, c, generator=g) + 0.5, torch.randn(p, c, generator=g))
           for _ in range(B)]
    means = torch.gather(values, 1, top[..., None].expand(-1, -1, c))
    width = torch.full((p, c), 0.3)
    logit = torch.randn(p, c, generator=g)
    logw = torch.log_softmax(torch.randn(p, m, generator=g), -1)
    zero = {"mix": torch.zeros(p, K, dtype=torch.float64), "kern": torch.zeros(p, K, dtype=torch.float64),
            "fm": torch.zeros(p, dtype=torch.float64)}
    tt = torch.randn(3, 7, 2, generator=g, dtype=torch.float64)
    assert torch.allclose(block_excl(tt, 1), excl_cumsum(tt))
    b3 = block_excl(tt, 3)
    assert torch.allclose(b3[:, 4], tt[:, :3].sum(1)) and torch.equal(b3[:, :3], torch.zeros_like(b3[:, :3]))
    out, _ = group_variants(_normal_mass, x, q, sub, (means, width, logit, logw), values, top, zero)
    # the first channel alone (nothing decoded before): every variant is M
    o1, _ = group_variants(_normal_mass, x[:, :1], q[:, :1], [(a[:, :1], b[:, :1], d[:, :1]) for a, b, d in sub],
                           (means[..., :1], width[:, :1], logit[:, :1], logw), values[..., :1], top, zero)
    worst = max((o1[v] - o1["M"]).abs().max().item() for v in VARIANTS)
    print("first channel: largest |variant - M| bits", worst)
    assert worst < 1e-5                          # M uses the head's float32 weights; the softmaxes renormalise
    print("row 0 (an exact copy) bits:", {v: round(out[v][0].item(), 3) for v in VARIANTS})
    print("other rows' mean bits:", {v: round(out[v][1:].mean().item(), 3) for v in VARIANTS})
    assert out["C0.5"][0] < out["M"][0] and out["F0.5"][0] < out["M"][0]
    assert out["mismatch"].sum().item() == 0
    match = torch.zeros(p, m, dtype=torch.float64)
    match[0, 1] = 1.0                                             # row 0's copied candidate has its colours
    ox, _ = group_variants(_normal_mass, x, q, sub, (means, width, logit, logw), values, top, zero, match)
    print("with the colour match, row 0:", {v: round(ox[v][0].item(), 3) for v in ("C0.5", "XC2", "XC6", "F0.5",
                                                                                   "XF2", "XF6")})
    assert ox["XC6"][0] < ox["C0.5"][0] and ox["XF6"][0] < ox["F0.5"][0]
    assert torch.equal(ox["XC6"][1:], ox["C0.5"][1:]) and torch.equal(ox["XF6"][1:], ox["F0.5"][1:])
    print("cpu check passed")
    return 0


def main() -> int:
    if sys.argv[1:] == ["--cpu-check"]:
        return cpu_check()
    cap, out_path, run, scenes, rows_limit, overrides = (float(sys.argv[1]), sys.argv[2], sys.argv[3],
                                                         int(sys.argv[4]), int(sys.argv[5]), sys.argv[6:])
    card = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch.cuda.set_per_process_memory_fraction(cap / card)
    from gsclab import fcgs_memory_train as T
    from gsclab.fcgs_memory import EVAL_ROWS, _normal_mass, group_bits, group_slices
    from gsclab.fcgs_train import parts_of, scene_id, splits

    root = "/workspace/3DGS-Compression"
    cfg = T.load_config(f"{root}/configs/fcgs/e084.yaml", overrides + [f"checkpoint={run}/checkpoint.pt"])
    arm = cfg["arm"]
    assert T.ARMS[arm][0] == "memory" and not T.content_of(arm), "the probe reads the memory form without content"
    model, extras, heads = T.trained_heads(cfg)
    dev = splits()["dev"][:scenes]
    expected = json.load(open(f"{run}/results.json"))["fcgs"]["dev"]

    @torch.no_grad()
    def probe(extra, head, p: dict, s: str, part_key: str, code=None) -> list:
        """stream_bits' loop for one stream with the variants; `code` (geo only): each Gaussian's colour id."""
        grids = T.Grids(model, p, s)
        pos = T.Positions(grids.xyz, grids.cum)
        _, x_all, _ = T._stream_tensors(p, s)
        out = []
        for g in range(4):
            lo, hi = grids.cum[g], grids.cum[g + 1]
            if rows_limit:
                hi = min(hi, lo + rows_limit)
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
                    cand_all = torch.as_tensor(found["i"], device=idx.device) if code is not None else None
                    for a in range(0, n, EVAL_ROWS):          # the head's own passes
                        ps = slice(a, min(a + EVAL_ROWS, n))
                        f = {k: v[ps] for k, v in feats.items()}
                        keys = head.keys(f)
                        rows_p, kc = ps.stop - ps.start, feats["values"].shape[1]
                        before = {"mix": torch.zeros(rows_p, kc, dtype=torch.float64, device=idx.device),
                                  "kern": torch.zeros(rows_p, kc, dtype=torch.float64, device=idx.device),
                                  "fm": torch.zeros(rows_p, dtype=torch.float64, device=idx.device)}
                        vpass = valid[ps]
                        match_all = None
                        if code is not None:                  # geo: candidates with the row's colour symbols
                            cand_p = cand_all[ps]
                            match_all = (code[cand_p.clamp_min(0)] == code[idx[ps]][:, None]) & (cand_p >= 0)
                        for j, sl in enumerate(slices):
                            w_all = head.attention(ys[j][ps], keys, f["logd"])
                            _, top = torch.topk(w_all, head.components, dim=1)
                            x, q = r["x"][ps, sl], r["q"][ps, sl]
                            sub = [(m[ps, sl], sc[ps, sl], lg[ps, sl]) for m, sc, lg in comps]
                            mem_j = tuple(t[ps] for t in mem[j])
                            match = torch.gather(match_all, 1, top).double() if match_all is not None else None
                            bits, sums = group_variants(_normal_mass, x, q, sub, mem_j, f["values"][:, :, sl], top,
                                                        before, match)
                            before = {k: before[k] + sums[k] for k in before}
                            fm_rows = group_bits(x, q, sub, None).double().sum(-1)
                            acc["fm"] += fm_rows.sum()
                            if match_all is not None:
                                xr = match_all.any(1) & vpass
                                eq_all = (f["values"][:, :, sl] == x[:, None, :]).all(-1)
                                acc["xc_rows"] += xr.double().sum()
                                acc["xc_top"] += ((match > 0).any(1) & vpass).double().sum()
                                acc["xc_geo_equal"] += ((match_all & eq_all).any(1) & vpass).double().sum()
                                acc["xc_bits_fm"] += torch.where(xr, fm_rows, 0.0).sum()
                                acc["xc_bits_M"] += torch.where(xr, bits["M"], 0.0).sum()
                                acc["xc_bits_XF6"] += torch.where(xr, bits["XF6"], 0.0).sum()
                            acc["M_check"] += group_bits(x, q, sub, mem_j).double().sum()
                            for k in (*VARIANTS, "mismatch"):
                                acc[k] += bits[k].sum()
                            for k in ("share_M", "share_F0.5"):
                                acc[k] += torch.where(vpass, bits[k], 0.0).sum()
                            acc["cells"] += vpass.double().sum() * x.shape[1]
                    del ctx, r, feats, comps, ys, mem
                del built
            out.append({"rows": hi - lo, "memory_rows": memory_rows, **{k: v.item() for k, v in acc.items()}})
        return out

    def colour_ids(whole: dict) -> torch.Tensor:
        """Each Gaussian's colour id on the GPU: a 64-bit hash of its colour symbols' bit patterns (fea rows: the
        256 latent symbols; feq rows: the 48 colour symbols; another random key per kind), so that equal ids mean
        equal symbols of the same kind (a collision of different symbols has probability about n^2 / 2^64)."""
        gen = torch.Generator().manual_seed(84_084)
        ids = torch.zeros(whole["n"], dtype=torch.int64)
        for key, mask in (("lat_q", "mask_fea"), ("fe_q", "mask_feq")):
            sym = whole[key].float().contiguous()
            words = sym.view(torch.int32).long()
            r = torch.randint(-2 ** 62, 2 ** 62, (sym.shape[1],), generator=gen, dtype=torch.int64)
            ids[whole[mask].cpu()] = (words * r).sum(1)
        return ids.cuda()

    result = {"run": run, "overrides": overrides, "arm": arm, "cap_gib": cap, "rows_per_stage": rows_limit,
              "taus_c": TAUS_C, "taus_f": TAUS_F, "betas": BETAS, "scenes": {}, "check": {}}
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
            code = colour_ids(whole)
            for s in T.STREAMS:
                rec[s] = probe(extras[s], heads[s], T.stream_view(whole, s), s, f"{sid}/{k}",
                               code if s == "geo" else None)
                torch.cuda.empty_cache()
            rec["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)
            rec["seconds"] = round(time.time() - t1)
            del whole, code
            parts.append(rec)
            summary = {}
            for s in T.STREAMS:
                show = ("M", "C0.5", "F0.5", "F1.0") + (("XC6", "XF6") if s == "geo" else ())
                tot = {v: sum(st[v] for st in rec[s]) for v in ("fm", "M_check", *show)}
                summary[s] = " ".join(f"{v} {100 * (1 - tot[v] / tot['fm']):.3f}" for v in show)
                summary[s] += f" (check {abs(tot['M'] - tot['M_check']) / tot['M_check']:.1e})"
            xg = {v: sum(st[v] for st in rec["geo"]) for v in XSUMS}
            mrows = max(sum(st["memory_rows"] for st in rec["geo"]), 1)
            summary["geo_colour_copies"] = (f"rows {xg['xc_rows'] / mrows:.3f} top {xg['xc_top'] / mrows:.3f} "
                                            f"geo-equal {xg['xc_geo_equal'] / mrows:.3f}")
            print(sid[:8], k, rec["seconds"], "s", rec["peak_gib"], "GiB", summary, flush=True)
        result["scenes"][sid] = parts
        if not rows_limit:
            result["check"][sid] = {s: {key: [sum(st[mine] for p in parts for st in p[s]), expected[sid][s][key]]
                                        for mine, key in (("M_check", "ideal"), ("fm", "fm"))} for s in T.STREAMS}
        json.dump(result, open(out_path, "w"))
        del xyz, fea
        torch.cuda.empty_cache()
    if result["check"]:
        result["check_worst_relative"] = max(abs(a - b) / b for v in result["check"].values() for s in v.values()
                                             for a, b in s.values())
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("done", result["seconds"], "s; worst relative difference from results.json",
          result.get("check_worst_relative"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
