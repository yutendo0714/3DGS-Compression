"""E084 hand probe 11 (descriptive; E084's readings are unchanged), 2026-12-25: should the memory of decoded rows keep
their values, or also how far FM's prediction was off there? Every memory so far (E083's G, E084's M, S, W, N, MO)
reads a candidate's symbols only. Lossless image coders built on examples put a kernel not at an example's value but
at the value minus the example's local mean plus the target's (Matsuda et al., EUSIPCO 2018, eq. 4), and set scales
from the errors made nearby (their eq. 8 and 11; CALIC's error energy and bias feedback). The decoder has both for
free: FM's mixture was computed at every decoded row.

Rows: E083's (E069's 20 dev scenes, first part, 16,384 drawn rows per stream; FM lambda 4e-4 seed 0). Channels: those
that move (fea 16 of 256, feq 48, geo 8; the others keep FM's bits: 0.026 % of fea's). Units: steps. For a decoded row
k and channel c: mu_k = FM's mixture mean, sig_k = exp(sum_m pi_m log sqrt(s_m^2 + 1/12)), z_k = (v_k - mu_k) / sig_k.

Two bases, both p = (1 - A) FM + A sum_k w_k N(centre_k, h) on rows with a memory:
  G  no learning (E083): the 16 nearest earlier-stage rows, w = softmax(-d / (e^theta dbar)), A and h per channel;
  M  E084's head (seed 0, 40,000 steps, unchanged): its 16 candidates, weights, widths and share.
Forms on each base, a few numbers per channel, fitted on ten scenes and measured on the other ten (E083's folds):
  K   constants only (the control: a gain here is calibration, not memory): FM's scales x e^b0, h x e^c0, logit A + a0;
  C   K + the centre: mu_p + kap (mu_k - mu_p) + rho (sig_p / sig_k)^tau (v_k - mu_k). (rho, kap, tau) = (1, 1, 0) is
      copying the value; (1, 0, 0) copies the error; (rho, 0, 1) the normalised error;
  F   K + error feedback: with E = sum_k w_k min(z_k^2, 36) and Eall its mean over the stream's channels and the 16
      nearest rows, l = log((E + .05) / 1.05): FM's scales x e^(b1 l + b2 lall), h x e^(c1 l + c2 lall), logit A +
      a1 l + a2 lall, FM's means + del sig_p sum_k w_k clamp(z_k, -3, 3);
  CF  both;
  S   K + a 17th kernel at the weighted average of the candidates' values, its variance (h e^d0)^2 + e^ks s^2 with s^2 the
      candidates' weighted variance, taking the share sigmoid(u0) of the memory (added after probe 2, before any run: on
      feq that one kernel alone beat the 16);
  ALL C, F and S.
Without kernels: FK (FM's scales x e^b0) and FF (FM with F's scales and means from the 16 nearest).
C is fitted from two starts (kap 1 and kap 0), CF from C's numbers and from F's, ALL from CF's with S's and from S's; per
channel the start that ends with fewer bits on the fit's own rows is kept. The fits read every fourth row, the measurements
every row.

Usage (PYTHONPATH src):
  python e084_error_memory_probe.py rows  cap_gb cache [scenes [gaussians]]      (FM and M on the rows; resumable)
  python e084_error_memory_probe.py fits  cap_gb cache out.json [scenes [steps]] (the forms; finished groups are kept)
"""
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
sys.path.insert(0, "/workspace/3DGS-Compression/scripts/analysis/hand_probes/ops")
from give_way import GiveWay  # noqa: E402  (between pieces: exit 75 when a queue waits for the card; then go on from there)

OWN = "e084_err"                         # this probe's reservation (ops/patient_run.sh)
torch.set_num_threads(2)
LIVE_FEA = [20, 69, 85, 108, 125, 126, 132, 137, 145, 156, 167, 173, 213, 219, 237, 252]
K, FULL = 16, 300
CHECKPOINT = "/workspace/3DGS-Compression/outputs/E084/phase1/lmb0.0004/M_seed0_40k/checkpoint.pt"
STEPS = {"G": FULL, "K": 60, "C": 120, "F": 120, "CF": 120, "S": 120, "ALL": 120, "FK": 60, "FF": 120}
EVERY = 4                                # the fits' share of the rows: one in EVERY
LR = 0.05


def live_channels(stream: str) -> list[int]:
    return LIVE_FEA if stream == "fea" else list(range({"feq": 48, "geo": 8}[stream]))


def cap(gb: float) -> None:
    torch.cuda.set_per_process_memory_fraction(gb / (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))


# ---------------------------------------------------------------- the rows: FM's moments everywhere, M on the drawn rows

def in_steps(comps: list, q: torch.Tensor, live: list[int]) -> tuple:
    """(means, log scales, log weights) [n, C, comps] of the live channels, in steps."""
    m = torch.stack([c[0][:, live] / q for c in comps], -1)
    ls = torch.log(torch.stack([c[1][:, live].clamp_min(1e-9) / q for c in comps], -1))
    return m, ls, torch.log_softmax(torch.stack([c[2][:, live] for c in comps], -1), -1)


def moments(m, ls, lw) -> tuple:
    pi = lw.exp()
    return (pi * m).sum(-1), (pi * 0.5 * torch.log(torch.exp(2 * ls) + 1 / 12)).sum(-1)


@torch.no_grad()
def scene_store(model, extras: dict, heads: dict, ply: Path, index: int, gaussians: int, ref: dict | None) -> dict:
    from gsclab.fcgs_dict import STREAMS, _rows, _stream_tensors, channel_groups, fcgs_components
    from gsclab.fcgs_entropy import Grids, prepare
    from gsclab.fcgs_memory import Positions, candidate_features, group_bits, group_slices
    from gsclab.fcgs_memory_train import base_components, parked, stream_view
    from gsclab.fcgs_train import parts_of
    from gsclab.probes.fcgs_knn_room import DEV_SEED, ROWS

    xyz, fea, _ = parts_of(ply, device="cpu")
    whole = parked(prepare(model, xyz[:gaussians].cuda(), fea[:gaussians].cuda()))
    torch.cuda.empty_cache()
    generator = torch.Generator().manual_seed(DEV_SEED + index)           # E081's-E083's: the same rows
    out = {}
    for s in STREAMS:
        p = stream_view(whole, s)
        grids = Grids(model, p, s)
        n, cum, dev = grids.n, [int(c) for c in grids.cum], grids.xyz.device
        idx = torch.randperm(n, generator=generator)[: min(ROWS, n)]
        live = live_channels(s)
        _, x_all, q_all = _stream_tensors(p, s)
        q_full = torch.ones(x_all.shape[1], device=dev) if q_all is None else q_all[0].float()
        q = q_full[live]
        stage = torch.bucketize(idx, torch.tensor(cum[1:4]), right=True)
        pos = Positions(grids.xyz, cum)
        mu, lsig = (torch.zeros(cum[3], len(live), device=dev) for _ in range(2))
        nq = len(idx)
        groups = channel_groups(s)
        nc = 3 if s == "geo" else 4                                  # FCGS's components (geo: 2) and FM's
        d = {"part_rows": n, "cum": cum, "stage": stage.to(torch.int8), "valid": torch.zeros(nq, dtype=torch.bool),
             "x": torch.round(x_all[idx.to(dev)][:, live].float() / q).cpu(),
             "near": torch.zeros(nq, K, dtype=torch.int32), "d2": torch.zeros(nq, K), "check": {}}
        card = {"m": torch.zeros(nq, len(live), nc, device=dev), "ls": torch.zeros(nq, len(live), nc, device=dev),
                "lw": torch.zeros(nq, len(live), nc, device=dev), "logw": torch.zeros(nq, len(groups), K, device=dev),
                "top": torch.zeros(nq, len(groups), K, dtype=torch.int32, device=dev),
                "h": torch.ones(nq, len(live), device=dev), "A": torch.full((nq, len(live)), -1e9, device=dev)}
        sums = torch.zeros(3, dtype=torch.float64, device=dev)       # FM on the live channels, M on them, FM on all
        same = torch.ones((), dtype=torch.bool, device=dev)
        slices, columns = group_slices(s), []                        # per group: its live columns here and in the group
        for members in groups:
            inside = [(c, members.index(ch)) for c, ch in enumerate(live) if ch in members]
            columns.append(tuple(torch.tensor(v, device=dev) for v in zip(*inside)))
        live_t = torch.tensor(live, device=dev)
        for g in range(4):
            lo, hi = cum[g], cum[g + 1]
            built = grids.build(g) if g > 0 and hi > lo else None

            def rows_r(rows):
                ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                       else grids.xyz.new_zeros(len(rows), 12 * grids.width))
                return _rows(p, s, grids, rows, torch.cat([ctx, grids.freq[rows]], -1))

            if g < 3:
                for i in range(lo, hi, 8192):
                    r = rows_r(torch.arange(i, min(i + 8192, hi), device=dev))
                    comps = [tuple(c) for c in fcgs_components(model, s, r)] + [extras[s](r)]
                    e = min(i + 8192, hi)
                    mu[i:e], lsig[i:e] = moments(*in_steps(comps, q, live))
                    del r, comps
            sel = (stage == g).nonzero()[:, 0]
            for i in range(0, len(sel), 2048):
                at = sel[i: i + 2048]
                rows, to = idx[at], at.to(dev)
                r = rows_r(rows.to(dev))
                comps, ys = base_components(model, extras[s], s, r)
                card["m"][to], card["ls"][to], card["lw"][to] = in_steps(comps, q, live)
                found = pos.near(rows.numpy(), 64)
                offsets = pos.offsets(rows.numpy(), found)
                cand = torch.from_numpy(np.where(found["i"] >= 0, found["i"], 0))
                d["valid"][at] = torch.from_numpy(found["valid"])
                d["near"][at], d["d2"][at] = cand[:, :K].int(), torch.from_numpy(found["d2"][:, :K]).float()
                cand = cand.to(dev)
                total = torch.logsumexp(torch.stack([c[2] for c in comps], -1), -1)
                for e in range(0, len(at), 512):                     # the head's own passes (EVAL_ROWS)
                    sl = slice(e, min(e + 512, len(at)))
                    feats = candidate_features(x_all, r["q"][0], {k: v[sl] for k, v in found.items()}, offsets[sl], dev)
                    y = [v[sl] for v in ys]
                    mem, keys = heads[s](y, feats, r["q"][0]), heads[s].keys(feats)
                    for j, (here, own) in enumerate(columns):
                        w, top = torch.topk(heads[s].attention(y[j], keys, feats["logd"]), K, dim=1)
                        means, width, logit, logw = mem[j]
                        same &= (logw == torch.log((w / w.sum(-1, keepdim=True)).clamp_min(1e-30))).all()
                        card["top"][to[sl], j] = torch.gather(cand[sl], 1, top).int()
                        card["logw"][to[sl], j] = logw
                        card["h"][to[sl][:, None], here] = width[:, own] / q[here]
                        card["A"][to[sl][:, None], here] = logit[:, own] - total[sl][:, live_t[here]]
                        c = slices[j]
                        sub = [(m[sl][:, c], sd[sl][:, c], lg[sl][:, c]) for m, sd, lg in comps]
                        fm = group_bits(r["x"][sl][:, c], r["q"][sl][:, c], sub, None).double()
                        sums += torch.stack([fm[:, own].sum(), group_bits(r["x"][sl][:, c], r["q"][sl][:, c], sub, mem[j])
                                             [:, own].double().sum(), fm.sum()])
                    del feats, mem, keys
                del r, comps, ys
            del built
        d["MU"], d["LS"] = mu.cpu(), lsig.cpu()
        d["X"] = torch.round(x_all[: cum[3]][:, live].float() / q).to(torch.int16).cpu()
        if not bool(same):
            raise ValueError("the candidates' weights differ from the head's")
        d.update({k: v.cpu() for k, v in card.items()})
        d["check"] = dict(zip(("fm_live", "m_live", "fm_all"), sums.tolist()))
        if ref is not None:                                          # E083's rows and FM's masses
            r83 = ref[s]
            d["check"]["x_equal"] = bool(torch.equal(torch.round(r83["x"][:, live] / r83["q"][live]), d["x"]))
            d["check"]["p_fm_max_diff"] = (fm_mass(d["x"], d["m"], d["ls"], d["lw"]) - r83["p_fm"][:, live]).abs().max().item()
        out[s] = d
        del p, grids, x_all, q_all, mu, lsig, pos, card
        torch.cuda.empty_cache()
    return out


def stage_rows(cap_gb: float, cache: Path, scenes: int, gaussians: int) -> None:
    import yaml

    from gsclab.fcgs_dict import STREAMS
    from gsclab.fcgs_memory_train import trained_heads
    from gsclab.fcgs_train import scene_id
    from gsclab.probes import fcgs_memory_locality as E83
    from gsclab.probes.fcgs_self_memory_room import dev_scenes

    cap(cap_gb)
    cache.mkdir(parents=True, exist_ok=True)
    todo = [(i, ply) for i, ply in enumerate(dev_scenes(20)[:scenes]) if not (cache / f"{scene_id(ply)[:12]}_geo.pt").exists()]
    if not todo:
        return
    cfg = yaml.safe_load(open("/workspace/3DGS-Compression/configs/fcgs/e084.yaml"))
    model, extras, heads = trained_heads({**cfg, "arm": "M", "seed": 0, "checkpoint": CHECKPOINT})
    way = GiveWay(OWN)
    for i, ply in todo:
        way.check()
        t0, sid = time.time(), scene_id(ply)[:12]
        ref = {s: torch.load(E83.file_of(E83.CACHE, sid, s), weights_only=False) for s in STREAMS} if gaussians >= 10 ** 6 else None
        res = scene_store(model, extras, heads, ply, i, gaussians, ref)
        for s in STREAMS:                                            # geo last: the scene's mark
            torch.save(res[s], cache / f"{sid}_{s}.tmp")
            (cache / f"{sid}_{s}.tmp").replace(cache / f"{sid}_{s}.pt")
        print(f"[probe 11] rows {i} {sid}: {time.time() - t0:.1f} s, "
              + "; ".join(f"{s} M {100 * (1 - res[s]['check']['m_live'] / res[s]['check']['fm_live']):+.2f} % "
                          f"{ {k: v for k, v in res[s]['check'].items() if k in ('x_equal', 'p_fm_max_diff')} }" for s in STREAMS)
              + f"; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        del res, ref
        gc.collect()


# ---------------------------------------------------------------- the forms

def bin_mass(x, m, s):
    """The mass of N(m, s) on x's bin (one step wide), from the nearer tail (torch.special.ndtr is 1 + erf in single
    precision: no digits left in the tails; erfc keeps them)."""
    t, s = (x - m).abs(), s * math.sqrt(2.0)
    return 0.5 * (torch.erfc((t - 0.5) / s) - torch.erfc((t + 0.5) / s))


def fm_mass(x, m, ls, lw):
    return (lw.exp() * bin_mass(x[..., None], m, ls.exp())).sum(-1)


NAMES = {"K": ("b0", "c0", "a0"), "C": ("b0", "c0", "a0", "rho", "kap", "tau"),
         "F": ("b0", "c0", "a0", "b1", "b2", "c1", "c2", "a1", "a2", "del"),
         "CF": ("b0", "c0", "a0", "rho", "kap", "tau", "b1", "b2", "c1", "c2", "a1", "a2", "del"),
         "S": ("b0", "c0", "a0", "u0", "d0", "ks"),
         "G": ("c0", "a0"), "FK": ("b0",), "FF": ("b0", "b1", "b2", "del")}
NAMES["ALL"] = NAMES["CF"] + ("u0", "d0", "ks")
START = {"rho": 1.0, "kap": 1.0, "u0": -2.0}


def form_bits(d: dict, base: str, form: str, pr: dict, theta) -> torch.Tensor:
    """[n, C] bits of the rows of `d` (all with a memory) under one form on base "G" or "M" (or FM alone: FK, FF)."""
    zero = torch.zeros((), device=d["x"].device)

    def g(name):
        return pr.get(name, zero + START.get(name, 0.0))

    feedback = "del" in pr
    kernels = form not in ("FK", "FF")
    if base == "G":
        w = torch.softmax(-d["d2"] / (torch.exp(theta) * d["dbar"]), -1)[:, :, None]            # [n, 16, 1]
    else:
        w = d["logw"].exp()[:, :, None]
    err = d["v"] - d["mu_k"]                                                                    # [n, 16, C]
    l_c = l_all = shift = zero
    if feedback:
        z = err * torch.exp(-d["ls_k"])
        l_c = torch.log(((w * (z ** 2).clamp(max=36)).sum(1) + 0.05) / 1.05)
        l_all = d["l_all"][:, None]
        shift = g("del") * torch.exp(d["ls_p"]) * (w * z.clamp(-3, 3)).sum(1)
    scale = torch.exp(g("b0") + g("b1") * l_c + g("b2") * l_all)
    scale = scale[..., None] if scale.dim() else scale
    if scale.dim() == 2:                                                                        # b0 alone: [C, 1]
        scale = scale[None]
    m = d["m"] + (shift[..., None] if feedback else 0.0)
    p = (d["lw"].exp() * bin_mass(d["x"][..., None], m, d["ls"].exp() * scale)).sum(-1)
    if kernels:
        centre = d["v"]
        if "rho" in pr:
            ratio = torch.exp(g("tau") * (d["ls_p"][:, None] - d["ls_k"]))
            centre = d["mu_p"][:, None] + g("kap") * (d["mu_k"] - d["mu_p"][:, None]) + g("rho") * ratio * err
        h = (d["h"] * torch.exp(g("c0") + g("c1") * l_c + g("c2") * l_all)).expand_as(d["x"])
        share = torch.sigmoid(d["A"] + g("a0") + g("a1") * l_c + g("a2") * l_all)
        mem = (w * bin_mass(d["x"][:, None], centre, h[:, None])).sum(1)
        if "u0" in pr:
            avg = (w * centre).sum(1)
            var = (w * (centre - avg[:, None]) ** 2).sum(1)
            wide = torch.sqrt((h * torch.exp(g("d0"))) ** 2 + torch.exp(g("ks")) * var)
            u = torch.sigmoid(g("u0"))
            mem = (1 - u) * mem + u * bin_mass(d["x"], avg, wide)
        p = (1 - share) * p + share * mem
    return -torch.log2(p.clamp_min(1e-9))


def fit(d: dict, base: str, form: str, start: dict, steps: int, chunk: int) -> tuple[dict, torch.Tensor, list]:
    """Adam on the summed bits; one number per channel and name (and, for G and K on base G, theta), from `start`."""
    c, dev = d["x"].shape[1], d["x"].device
    pr = {k: (start[k].clone() if k in start else torch.full((c,), START.get(k, 0.0), device=dev)).requires_grad_(True)
          for k in NAMES[form]}
    theta = start.get("theta", torch.zeros((), device=dev)).clone().requires_grad_(base == "G" and form in ("G", "K"))
    opt = torch.optim.Adam([*pr.values(), *([theta] if theta.requires_grad else [])], lr=LR)
    n = d["x"].shape[0]
    curve = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float64, device=dev)
        for i in range(0, n, chunk):
            part = {k: (v[i: i + chunk] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v) for k, v in d.items()}
            b = form_bits(part, base, form, pr, theta).sum() / (n * c)
            b.backward()
            total += b.detach().double()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total.item(), 6))
    return {k: v.detach() for k, v in pr.items()}, theta.detach(), curve


def channel_bits(d: dict, base: str, form: str, pr: dict, theta, chunk: int) -> torch.Tensor:
    """[C] summed bits of the rows of `d` per channel."""
    n = d["x"].shape[0]
    total = torch.zeros(d["x"].shape[1], dtype=torch.float64, device=d["x"].device)
    with torch.no_grad():
        for i in range(0, n, chunk):
            part = {k: (v[i: i + chunk] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v) for k, v in d.items()}
            total += form_bits(part, base, form, pr, theta).double().sum(0)
    return total


def fit_from(d: dict, base: str, form: str, starts: list[dict], steps: int, chunk: int) -> tuple[dict, torch.Tensor, list]:
    """A form fitted from each start; per channel the one with the fewest bits on `d` (the channels are independent)."""
    fits = [fit(d, base, form, s, steps, chunk) for s in starts]
    best = torch.stack([channel_bits(d, base, form, f[0], f[1], chunk) for f in fits]).argmin(0)
    pick = {k: torch.stack([f[0][k] for f in fits]).gather(0, best[None])[0] for k in fits[0][0]}
    return pick, fits[0][1], [*(f[2] for f in fits), best.tolist()]


def load_rows(d: dict, j: int, cols: list[int], base: str, device, every: int = 1) -> dict:
    """One scene's rows with a memory (its stream's store `d`), for the live channels `cols` of group j, on the device."""
    has = d["valid"].nonzero()[:, 0]
    assert len(has) == int((d["stage"] > 0).sum())                   # every row past stage 0 has its candidates
    has = has[::every]
    rows = (d["near"] if base == "G" else d["top"][:, j])[has].long()                            # [n, 16]
    n = len(has)
    flat = rows.reshape(-1)
    out = {"x": d["x"][has][:, cols], "m": d["m"][has][:, cols], "ls": d["ls"][has][:, cols], "lw": d["lw"][has][:, cols],
           "v": d["X"][flat][:, cols].float().view(n, K, -1), "mu_k": d["MU"][flat][:, cols].view(n, K, -1),
           "ls_k": d["LS"][flat][:, cols].view(n, K, -1), "stage": d["stage"][has].long()}
    out["mu_p"], out["ls_p"] = moments(out["m"], out["ls"], out["lw"])
    near = d["near"][has].long().reshape(-1)                         # Eall: the 16 nearest, every live channel
    z = (d["X"][near].float() - d["MU"][near]) * torch.exp(-d["LS"][near])
    out["l_all"] = torch.log(((z ** 2).clamp(max=36).mean(-1).view(n, K).mean(1) + 0.05) / 1.05)
    if base == "G":
        out["d2"] = d["d2"][has]
        out["A"], out["h"] = torch.zeros(()), torch.ones(())
    else:
        out["logw"], out["A"], out["h"] = d["logw"][has, j], d["A"][has][:, cols], d["h"][has][:, cols]
    return {k: v.to(device) for k, v in out.items()}


def joined(parts: list[dict]) -> dict:
    return {k: (torch.cat([p[k] for p in parts]) if parts[0][k].dim() else parts[0][k]) for k in parts[0]}


def stage_fits(cap_gb: float, cache: Path, out_path: str, scenes: int, factor: float) -> None:
    from gsclab.fcgs_dict import STREAMS, channel_groups

    cap(cap_gb)
    device = "cuda"
    from gsclab.fcgs_train import scene_id
    from gsclab.probes.fcgs_self_memory_room import dev_scenes

    ids = [scene_id(p)[:12] for p in dev_scenes(20)[:scenes]]
    stores = {}
    half = len(ids) // 2
    folds = [ids[:half], ids[half:]]
    kept = Path(out_path + ".groups")
    kept.mkdir(exist_ok=True)
    result = {"steps": {k: max(2, round(v * factor)) for k, v in STEPS.items()}, "ids": ids, "streams": {}, "fits": {}}
    t0 = time.time()

    def write() -> None:
        """The report of the bases finished so far (base M alone is enough for the readings)."""
        done = [b for b in ("M", "G") if (kept / f"{b}_geo_0.json").exists()]
        for s in STREAMS:
            rs = {b: [json.loads((kept / f"{b}_{s}_{j}.json").read_text()) for j in range(len(channel_groups(s)))] for b in done}
            result["fits"].update({f"{s}/{j}/{k}": v for b in done for j, r in enumerate(rs[b]) for k, v in r["fits"].items()})
            result["streams"][s] = {}
            for sid in ids:
                fm = [sum(r["fm"][sid][t] for r in rs[done[0]]) for t in range(4)]
                d = store_of(sid, s)
                result["streams"][s][sid] = {
                    "part_rows": d["part_rows"], "rows": int(d["x"].shape[0]), "check": d["check"], "fm": fm,
                    **{form: [fm[0]] + [sum(r["bits"][form][sid][t] for r in rs[b]) for t in (1, 2, 3)]
                       for b in done for form in rs[b][0]["bits"]}}
        result["seconds"] = round(time.time() - t0)
        json.dump(result, open(out_path, "w"))

    def store_of(sid, s):
        if stores.get("stream") != s:                                # one stream at a time
            stores.clear()
            stores["stream"] = s
        if sid not in stores:
            stores[sid] = torch.load(cache / f"{sid}_{s}.pt", weights_only=False)
        return stores[sid]

    def measure(d, base, form, pr, theta, chunk):
        with torch.no_grad():
            b = torch.cat([form_bits({k: (v[i: i + chunk] if torch.is_tensor(v) and v.dim() and v.shape[0] == d["x"].shape[0]
                                          else v) for k, v in d.items()}, base, form, pr, theta).double().sum(-1)
                           for i in range(0, d["x"].shape[0], chunk)])
        out = torch.zeros(4, dtype=torch.float64, device=device)
        return out.index_add_(0, d["stage"], b).tolist()

    def run_group(s: str, j: int, cols: list[int], base: str) -> dict:
        chunk = max(1, (1 << 22) // (K * len(cols)))
        out = {"bits": {}, "fits": {}, "fm": {}}
        for sid in ids:                                              # FM on every row, by stage (stage 0 included)
            d = store_of(sid, s)
            b = -torch.log2(fm_mass(d["x"][:, cols], d["m"][:, cols], d["ls"][:, cols], d["lw"][:, cols]).clamp_min(1e-9))
            out["fm"][sid] = torch.zeros(4, dtype=torch.float64).index_add_(0, d["stage"].long(), b.double().sum(-1)).tolist()
        for k in range(2):
            t1 = time.time()
            d = joined([load_rows(store_of(sid, s), j, cols, base, device, EVERY) for sid in folds[k]])
            if base == "G":
                d["dbar"] = d["d2"][:, 0].median().clamp_min(1e-12)
            fitted = {}
            if base == "G":                                      # E083's start: a = -8, eta = 0, theta = 0
                start = {"a0": torch.full((len(cols),), -8.0, device=device)}
                fitted["G"] = fit(d, base, "G", start, result["steps"]["G"], chunk)
                first = {**fitted["G"][0], "theta": fitted["G"][1]}
                fitted["FK"] = fit(d, base, "FK", {}, result["steps"]["FK"], chunk)
                fitted["FF"] = fit(d, base, "FF", {**fitted["FK"][0], "theta": first["theta"]}, result["steps"]["FF"], chunk)
            else:
                first = {}
            fitted["K"] = fit(d, base, "K", first, result["steps"]["K"], chunk)
            go = {**fitted["K"][0], "theta": fitted["K"][1]}
            ones, zeros = torch.ones(len(cols), device=device), torch.zeros(len(cols), device=device)

            def after(*forms):                                   # shared constants: the later form's
                return {k: v for part in (go, *(fitted[f][0] for f in forms)) for k, v in part.items()}

            for form, starts in (("C", lambda: [{**go, "kap": ones}, {**go, "kap": zeros}]), ("F", lambda: [go]),
                                 ("S", lambda: [go]), ("CF", lambda: [after("C"), after("F")]),
                                 ("ALL", lambda: [after("S", "CF"), after("S")])):
                fitted[form] = fit_from(d, base, form, starts(), result["steps"][form], chunk)
            dbar = d.get("dbar")
            n_fit = d["x"].shape[0]
            del d
            for form, (pr, theta, curve) in fitted.items():
                name = form if form in ("G", "FK", "FF") else f"{base}.{form}"
                out["fits"][f"{name}/fold{k}"] = {"curve": curve, "theta": theta.item(), "rows": n_fit,
                                                 **{key: [round(x, 4) for x in v.tolist()] for key, v in pr.items()}}
            for sid in folds[1 - k]:
                d = load_rows(store_of(sid, s), j, cols, base, device)
                if base == "G":
                    d["dbar"] = dbar
                else:
                    out["bits"].setdefault("M", {})[sid] = measure(d, base, "K", {}, None, chunk)
                for form, (pr, theta, _) in fitted.items():
                    name = form if form in ("G", "FK", "FF") else f"{base}.{form}"
                    out["bits"].setdefault(name, {})[sid] = measure(d, base, form, pr, theta, chunk)
                del d
            print(f"[probe 11] {s} group {j} base {base} fold {k}: {time.time() - t1:.1f} s", flush=True)
        out["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        return out

    way = GiveWay(OWN)
    for base in ("M", "G"):
        for s in STREAMS:
            live = live_channels(s)
            for j, members in enumerate(channel_groups(s)):
                cols = [c for c, ch in enumerate(live) if ch in members]
                f = kept / f"{base}_{s}_{j}.json"
                if not f.exists():
                    way.check()
                    r = run_group(s, j, cols, base)
                    f.with_suffix(".tmp").write_text(json.dumps(r))
                    f.with_suffix(".tmp").replace(f)
                    torch.cuda.empty_cache()
            print(f"[probe 11] base {base} {s} done; {time.time() - t0:.0f} s", flush=True)
        write()
    print("[probe 11] done", round(time.time() - t0), "s; peak", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GiB", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "rows":
        stage_rows(float(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 20,
                   int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 6)
    else:
        stage_fits(float(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 20,
                   float(sys.argv[6]) if len(sys.argv) > 6 else 1.0)
