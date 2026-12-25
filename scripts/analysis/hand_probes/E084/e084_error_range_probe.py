"""E084 hand probe 12 (descriptive; E084's readings are unchanged), 2026-12-25: from which decoded rows should the errors be
read, how much of their use is the scene's own shift rather than the place's, and is it worth keeping whether copying worked?
Follows probe 11 (e084_error_memory_probe.py: its rows' cache, its base M, its folds, its fit), whose form F reads the errors
of M's 16 candidates with M's weights.

Stage `near` (GPU, FM and M): for probe 11's rows, the 256 nearest earlier-stage rows (the first 16 must be probe 11's), 256
earlier-stage rows drawn at random (the same number of rows from anywhere in the part: the scene's own shift), and M's outcome
at the 16 nearest that have a memory themselves (stages 1-2): per live channel r = log2 p_mem(v) - log2 p_FM(v), the bits the
memory's part alone would have saved there.
Stage `fits`: a few numbers per channel on base M, fitted on ten scenes, measured on the other ten.
  z = (v - mu) / sig as in probe 11. For a set of rows with weights u: D = sum u clamp(z, -3, 3), l = log((sum u min(z^2, 36)
  + .05) / 1.05), lall = the same log of the mean over the stream's live channels.
  Ranges: M (M's candidates and weights; its lall is n16's, as in probe 11), n16, n64, n256 (the nearest, equal weights),
  r256 (at random, equal weights).
  K        constants only (the control);
  F:<range> K + FM's scales x e^(b1 l + b2 lall), h x e^(c1 l + c2 lall), logit A + a1 l + a2 lall, FM's means + del sig_p D;
  F:multi  the five ranges together, each with its own b1, c1, a1, del, and b2, c2, a2 for n16 and r256;
  R        K + logit A + a3 r16 + a4 r16all, h x e^(c3 r16): r16 the mean of clamp(r, -6, 6) over the 16 nearest that have a
           memory (0 without any), r16all its mean over the live channels;
  F:M+R    F:M and R;
  ALL      probe 11's best form (C, F and S; F with range M); ALL+   ALL with F:multi and R.
Descriptive beside them: the correlation of clamp(z, -3, 3) (and of log(z^2 + .05)) between a row and its k-th nearest
earlier row, by k, and with rows drawn at random.

Usage (PYTHONPATH src):
  python e084_error_range_probe.py near  cap_gb cache near_cache [scenes [gaussians]]
  python e084_error_range_probe.py fits  cap_gb cache near_cache out.json [scenes [steps]]
"""
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
sys.path.insert(0, "/workspace/3DGS-Compression/scripts/analysis/hand_probes/ops")
from give_way import GiveWay  # noqa: E402

_spec = importlib.util.spec_from_file_location("p11", "/workspace/3DGS-Compression/scripts/analysis/hand_probes/E084/e084_error_memory_probe.py")
P = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P)

OWN = "e084_err"
torch.set_num_threads(2)
FAR = 256
RANGES = ("M", "n16", "n64", "n256", "r256")
RANKS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
STEPS = 120


# ---------------------------------------------------------------- stage near

@torch.no_grad()
def near_store(model, extras: dict, heads: dict, ply: Path, index: int, gaussians: int, kept: dict) -> dict:
    from gsclab.fcgs_dict import STREAMS, _rows, _stream_tensors, channel_groups
    from gsclab.fcgs_entropy import Grids, prepare
    from gsclab.fcgs_memory import Positions, candidate_features, group_slices
    from gsclab.fcgs_memory_train import base_components, parked, stream_view
    from gsclab.fcgs_train import parts_of
    from gsclab.probes.fcgs_knn_room import DEV_SEED, ROWS

    xyz, fea, _ = parts_of(ply, device="cpu")
    whole = parked(prepare(model, xyz[:gaussians].cuda(), fea[:gaussians].cuda()))
    torch.cuda.empty_cache()
    generator = torch.Generator().manual_seed(DEV_SEED + index)           # probe 11's rows
    rng = np.random.default_rng(84120 + index)
    out = {}
    for s in STREAMS:
        p = stream_view(whole, s)
        grids = Grids(model, p, s)
        n, cum, dev = grids.n, [int(c) for c in grids.cum], grids.xyz.device
        idx = torch.randperm(n, generator=generator)[: min(ROWS, n)]
        old = kept[s]
        assert cum == old["cum"] and n == old["part_rows"], (s, cum, old["cum"])
        live = P.live_channels(s)
        live_t = torch.tensor(live, device=dev)
        _, x_all, q_all = _stream_tensors(p, s)
        q_full = torch.ones(x_all.shape[1], device=dev) if q_all is None else q_all[0].float()
        q = q_full[live]
        pos = Positions(grids.xyz, cum)
        found = pos.near(idx.numpy(), FAR)
        has = torch.from_numpy(found["valid"])
        assert torch.equal(has, old["valid"])
        same16 = torch.equal(torch.from_numpy(found["i"][:, :16])[has].int(), old["near"][has])
        st = pos.stages(idx.numpy())
        rand = np.zeros((len(idx), FAR), dtype=np.int32)
        for g in (1, 2, 3):
            sel = np.nonzero(st == g)[0]
            rand[sel] = rng.integers(0, cum[g], size=(len(sel), FAR))
        near = torch.from_numpy(np.where(found["i"] >= 0, found["i"], 0).astype(np.int32))
        # M's outcome at the 16 nearest rows of stages 1-2 (stage 0's have no memory: NaN)
        want = torch.unique(near[has][:, :16].long())
        outcome = torch.full((cum[3], len(live)), float("nan"), device=dev)
        groups, slices, columns = channel_groups(s), group_slices(s), []
        for members in groups:
            inside = [(c, members.index(ch)) for c, ch in enumerate(live) if ch in members]
            columns.append(tuple(torch.tensor(v, device=dev) for v in zip(*inside)))
        for g in (1, 2):
            rows_g = want[(want >= cum[g]) & (want < cum[g + 1])]
            if not len(rows_g):
                continue
            built = grids.build(g)
            for i in range(0, len(rows_g), 2048):
                rows = rows_g[i: i + 2048]
                to = rows.to(dev)
                r = _rows(p, s, grids, to, torch.cat([grids.read(built, grids.xyz[to]), grids.freq[to]], -1))
                comps, ys = base_components(model, extras[s], s, r)
                f = pos.near(rows.numpy(), 64)
                offsets = pos.offsets(rows.numpy(), f)
                m, ls, lw = P.in_steps(comps, q, live)
                x = torch.round(r["x"][:, live_t] / q)
                fm = torch.log2(P.fm_mass(x, m, ls, lw).clamp_min(1e-9))
                for e in range(0, len(rows), 512):
                    sl = slice(e, min(e + 512, len(rows)))
                    feats = candidate_features(x_all, r["q"][0], {k: v[sl] for k, v in f.items()}, offsets[sl], dev)
                    mem = heads[s]([v[sl] for v in ys], feats, r["q"][0])
                    for j, (here, own) in enumerate(columns):
                        means, width, _, logw = mem[j]
                        qh = q[here]
                        mass = (logw.exp()[:, :, None] * P.bin_mass(x[sl][:, None, here], means[:, :, own] / qh,
                                                                   (width[:, own] / qh)[:, None])).sum(1)
                        outcome[to[sl][:, None], here] = torch.log2(mass.clamp_min(1e-9)) - fm[sl][:, here]
                    del feats, mem
                del r, comps, ys
            del built
        rows16 = near[:, :16].long()
        o = outcome[rows16.to(dev)]                                      # [nq, 16, C]
        seen = ~torch.isnan(o[..., 0])
        seen[~has.to(dev)] = False
        o = torch.where(seen[..., None], o.nan_to_num(0.0).clamp(-6, 6), torch.zeros_like(o))
        out[s] = {"near": near, "rand": torch.from_numpy(rand), "r16": (o.sum(1) / seen.sum(1).clamp_min(1)[:, None]).cpu(),
                  "seen": seen.sum(1).cpu().to(torch.int8), "same16": bool(same16),
                  "mean_outcome": float(o.sum() / seen.sum().clamp_min(1) / len(live))}
        del p, grids, x_all, q_all, pos, outcome, o
        torch.cuda.empty_cache()
    return out


def stage_near(cap_gb: float, cache: Path, near_cache: Path, scenes: int, gaussians: int) -> None:
    import yaml

    from gsclab.fcgs_dict import STREAMS
    from gsclab.fcgs_memory_train import trained_heads
    from gsclab.fcgs_train import scene_id
    from gsclab.probes.fcgs_self_memory_room import dev_scenes

    P.cap(cap_gb)
    near_cache.mkdir(parents=True, exist_ok=True)
    todo = [(i, ply) for i, ply in enumerate(dev_scenes(20)[:scenes]) if not (near_cache / f"{scene_id(ply)[:12]}.pt").exists()]
    if not todo:
        return
    cfg = yaml.safe_load(open("/workspace/3DGS-Compression/configs/fcgs/e084.yaml"))
    model, extras, heads = trained_heads({**cfg, "arm": "M", "seed": 0, "checkpoint": P.CHECKPOINT})
    way = GiveWay(OWN)
    for i, ply in todo:
        way.check()
        t0, sid = time.time(), scene_id(ply)[:12]
        kept = {s: torch.load(cache / f"{sid}_{s}.pt", weights_only=False) for s in STREAMS}
        res = near_store(model, extras, heads, ply, i, gaussians, kept)
        torch.save(res, near_cache / f"{sid}.tmp")
        (near_cache / f"{sid}.tmp").replace(near_cache / f"{sid}.pt")
        print(f"[probe 12] near {i} {sid}: {time.time() - t0:.1f} s; " + "; ".join(
            f"{s} same 16 {res[s]['same16']}, outcome {res[s]['mean_outcome']:+.3f} bits, seen {res[s]['seen'].float().mean():.1f}/16"
            for s in STREAMS) + f"; peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        del res, kept
        gc.collect()


# ---------------------------------------------------------------- the forms

SINGLE = ("b1", "b2", "c1", "c2", "a1", "a2", "del")
MULTI = tuple(f"{k}@{r}" for r in RANGES for k in ("b1", "c1", "a1", "del")) + tuple(f"{k}@{r}" for r in ("n16", "r256") for k in ("b2", "c2", "a2"))
KON = ("b0", "c0", "a0")
NAMES = {"K": KON, **{f"F:{r}": KON + tuple(f"{k}@{r}" for k in SINGLE) for r in RANGES}, "F:multi": KON + MULTI,
         "R": KON + ("a3", "a4", "c3"), "F:M+R": KON + tuple(f"{k}@M" for k in SINGLE) + ("a3", "a4", "c3"),
         "ALL": KON + ("rho", "kap", "tau") + tuple(f"{k}@M" for k in SINGLE) + ("u0", "d0", "ks"),
         "ALL+": KON + ("rho", "kap", "tau") + MULTI + ("b2@M", "c2@M", "a2@M") + ("a3", "a4", "c3", "u0", "d0", "ks")}
START = {"rho": 1.0, "kap": 1.0, "u0": -2.0}


def form_bits(d: dict, form: str, pr: dict) -> torch.Tensor:
    """[n, C] bits of the rows of `d` on base M under one form."""
    zero = torch.zeros((), device=d["x"].device)

    def g(name):
        return pr.get(name, zero + START.get(name, 0.0))

    b, c, a, shift = g("b0"), g("c0"), g("a0"), zero
    for t, r in enumerate(RANGES):
        if f"b1@{r}" in pr:
            l, lall = d["L"][:, t], d["Lall"][:, t][:, None]
            b = b + g(f"b1@{r}") * l + g(f"b2@{r}") * lall
            c = c + g(f"c1@{r}") * l + g(f"c2@{r}") * lall
            a = a + g(f"a1@{r}") * l + g(f"a2@{r}") * lall
            shift = shift + g(f"del@{r}") * d["D"][:, t]
    if "a3" in pr:
        a = a + g("a3") * d["r16"] + g("a4") * d["r16all"][:, None]
        c = c + g("c3") * d["r16"]
    b, c, a = (v.expand_as(d["x"]) if v.dim() < 2 else v for v in (b, c, a))
    m = d["m"] + (torch.exp(d["ls_p"]) * shift)[..., None] if torch.is_tensor(shift) and shift.dim() else d["m"]
    p = (d["lw"].exp() * P.bin_mass(d["x"][..., None], m, d["ls"].exp() * torch.exp(b)[..., None])).sum(-1)
    w = d["logw"].exp()[:, :, None]
    centre = d["v"]
    if "rho" in pr:
        ratio = torch.exp(g("tau") * (d["ls_p"][:, None] - d["ls_k"]))
        centre = d["mu_p"][:, None] + g("kap") * (d["mu_k"] - d["mu_p"][:, None]) + g("rho") * ratio * (d["v"] - d["mu_k"])
    h = d["h"] * torch.exp(c)
    share = torch.sigmoid(d["A"] + a)
    mem = (w * P.bin_mass(d["x"][:, None], centre, h[:, None])).sum(1)
    if "u0" in pr:
        avg = (w * centre).sum(1)
        var = (w * (centre - avg[:, None]) ** 2).sum(1)
        wide = torch.sqrt((h * torch.exp(g("d0"))) ** 2 + torch.exp(g("ks")) * var)
        u = torch.sigmoid(g("u0"))
        mem = (1 - u) * mem + u * P.bin_mass(d["x"], avg, wide)
    return -torch.log2(((1 - share) * p + share * mem).clamp_min(1e-9))


def pieces(d: dict, chunk: int):
    n = d["x"].shape[0]
    for i in range(0, n, chunk):
        yield {k: (v[i: i + chunk] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v) for k, v in d.items()}


def fit(d: dict, form: str, start: dict, steps: int, chunk: int) -> tuple[dict, list]:
    n, c = d["x"].shape
    pr = {k: (start[k].clone() if k in start else torch.full((c,), START.get(k, 0.0), device=d["x"].device)).requires_grad_(True)
          for k in NAMES[form]}
    opt = torch.optim.Adam(list(pr.values()), lr=P.LR)
    curve = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float64, device=d["x"].device)
        for part in pieces(d, chunk):
            b = form_bits(part, form, pr).sum() / (n * c)
            b.backward()
            total += b.detach().double()
        opt.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total.item(), 6))
    return {k: v.detach() for k, v in pr.items()}, curve


def fit_from(d: dict, form: str, starts: list[dict], steps: int, chunk: int) -> tuple[dict, list]:
    fits = [fit(d, form, s, steps, chunk) for s in starts]
    if len(fits) == 1:
        return fits[0]
    with torch.no_grad():
        best = torch.stack([sum(form_bits(part, form, f[0]).double().sum(0) for part in pieces(d, chunk)) for f in fits]).argmin(0)
    return {k: torch.stack([f[0][k] for f in fits]).gather(0, best[None])[0] for k in fits[0][0]}, [f[1] for f in fits]


@torch.no_grad()
def errors_by_range(d: dict, near: dict, device) -> dict:
    """Per row with a memory: D, L [n, 5, C] and Lall [n, 5] over probe 11's store `d` (the whole stream's live channels; range
    M is per channel group and is filled in by load_rows12), and the correlation sums of z by neighbour rank."""
    has = d["valid"].nonzero()[:, 0]
    X, MU, LS = d["X"], d["MU"], d["LS"]
    C, n = X.shape[1], len(has)
    out = {"D": torch.zeros(n, len(RANGES), C), "E": torch.zeros(n, len(RANGES), C)}
    Z = ((X.float() - MU) * torch.exp(-LS)).to(device)                                          # [cum3, C]
    m, ls, lw = (d[k][has] for k in ("m", "ls", "lw"))
    mu_p, ls_p = P.moments(m, ls, lw)
    zp = ((d["x"][has] - mu_p) * torch.exp(-ls_p)).to(device)
    cor = {k: torch.zeros(3, C, len(RANKS) + 1, dtype=torch.float64, device=device) for k in ("z", "log")}
    # per rank: sums of a*b, a*a, b*b for a = the row's, b = the neighbour's (z about 0; log z^2 about its mean over both)
    centre = torch.log(zp ** 2 + 0.05).mean(0)
    for i in range(0, n, 1024):
        sl = slice(i, min(i + 1024, n))
        for name, rows in (("near", near["near"][has[sl]]), ("rand", near["rand"][has[sl]])):
            z = Z[rows.long().to(device)]                                                    # [b, 256, C]
            zc, z2 = z.clamp(-3, 3), (z ** 2).clamp(max=36)
            if name == "near":
                for r in ("n16", "n64", "n256"):
                    k, t = int(r[1:]), RANGES.index(r)
                    out["D"][sl, t], out["E"][sl, t] = zc[:, :k].mean(1).cpu(), z2[:, :k].mean(1).cpu()
                picks = [zc[:, k - 1] for k in RANKS]
                logs = [torch.log(z[:, k - 1] ** 2 + 0.05) - centre for k in RANKS]
            else:
                t = RANGES.index("r256")
                out["D"][sl, t], out["E"][sl, t] = zc.mean(1).cpu(), z2.mean(1).cpu()
                picks, logs = [zc[:, 0]], [torch.log(z[:, 0] ** 2 + 0.05) - centre]
            a, la = zp[sl].clamp(-3, 3), torch.log(zp[sl] ** 2 + 0.05) - centre
            for t0, (pz, pl) in enumerate(zip(picks, logs)):
                at = t0 if name == "near" else len(RANKS)
                for key, u, v in (("z", a, pz), ("log", la, pl)):
                    cor[key][0, :, at] += (u * v).double().sum(0)
                    cor[key][1, :, at] += (u * u).double().sum(0)
                    cor[key][2, :, at] += (v * v).double().sum(0)
    out["cor"] = {k: (v[0] / torch.sqrt(v[1] * v[2]).clamp_min(1e-12)).cpu().tolist() for k, v in cor.items()}
    return out


def load_rows12(d: dict, near: dict, errs: dict, j: int, cols: list[int], device, every: int = 1) -> dict:
    """probe 11's load_rows on base M plus the ranges' numbers (range M from the group's candidates and weights)."""
    out = P.load_rows(d, j, cols, "M", device, every)
    has = d["valid"].nonzero()[:, 0]
    D, E = errs["D"].clone(), errs["E"].clone()
    top = d["top"][:, j][has].long()                                                          # [n, 16]
    w = d["logw"][has, j].exp()                                                               # [n, 16]
    z = (d["X"][top].float() - d["MU"][top]) * torch.exp(-d["LS"][top])                       # [n, 16, C]
    D[:, 0] = (w[:, :, None] * z.clamp(-3, 3)).sum(1)
    E[:, 0] = (w[:, :, None] * (z ** 2).clamp(max=36)).sum(1)
    out["D"], out["L"] = D[::every][:, :, cols].to(device), torch.log((E[::every][:, :, cols] + 0.05) / 1.05).to(device)
    E[:, 0] = E[:, 1]                                                                         # lall of range M: probe 11's (n16)
    out["Lall"] = torch.log((E[::every].mean(-1) + 0.05) / 1.05).to(device)
    out["r16"] = near["r16"][has][::every][:, cols].float().to(device)
    out["r16all"] = near["r16"][has][::every].float().mean(-1).to(device)
    return out


def stage_fits(cap_gb: float, cache: Path, near_cache: Path, out_path: str, scenes: int, factor: float) -> None:
    from gsclab.fcgs_dict import STREAMS, channel_groups
    from gsclab.fcgs_train import scene_id
    from gsclab.probes.fcgs_self_memory_room import dev_scenes

    P.cap(cap_gb)
    device = "cuda"
    ids = [scene_id(p)[:12] for p in dev_scenes(20)[:scenes]]
    half = len(ids) // 2
    folds = [ids[:half], ids[half:]]
    steps = max(2, round(STEPS * factor))
    kept = Path(out_path + ".groups")
    kept.mkdir(exist_ok=True)
    way = GiveWay(OWN)
    result = {"ids": ids, "steps": steps, "streams": {}, "fits": {}, "correlation": {}}
    t0 = time.time()
    for s in STREAMS:
        groups = channel_groups(s)
        live = P.live_channels(s)
        files = [kept / f"{s}_{j}.json" for j in range(len(groups))]
        stores = None
        for j, members in enumerate(groups):
            if files[j].exists():
                continue
            way.check()
            if stores is None:                                                              # the stream's scenes, on the CPU
                stores = {}
                for sid in ids:
                    d = torch.load(cache / f"{sid}_{s}.pt", weights_only=False)
                    near = torch.load(near_cache / f"{sid}.pt", weights_only=False)[s]
                    stores[sid] = (d, near, errors_by_range(d, near, device))
            cols = [c for c, ch in enumerate(live) if ch in members]
            chunk = max(1, (1 << 22) // (P.K * len(cols)))
            out = {"bits": {}, "fits": {}, "fm": {}}
            for sid in ids:
                d = stores[sid][0]
                b = -torch.log2(P.fm_mass(d["x"][:, cols], d["m"][:, cols], d["ls"][:, cols], d["lw"][:, cols]).clamp_min(1e-9))
                out["fm"][sid] = torch.zeros(4, dtype=torch.float64).index_add_(0, d["stage"].long(), b.double().sum(-1)).tolist()
            for k in range(2):
                t1 = time.time()
                parts = [load_rows12(*stores[sid], j, cols, device, P.EVERY) for sid in folds[k]]
                d = {key: torch.cat([q[key] for q in parts]) for key in parts[0]}
                del parts
                fitted = {"K": fit(d, "K", {}, max(2, round(60 * factor)), chunk)}
                go = dict(fitted["K"][0])
                for form in (*(f"F:{r}" for r in RANGES), "R"):
                    fitted[form] = fit(d, form, go, steps, chunk)
                fitted["F:multi"] = fit_from(d, "F:multi", [go, {**go, **fitted["F:M"][0]}], steps, chunk)
                fitted["F:M+R"] = fit(d, "F:M+R", {**go, **fitted["F:M"][0]}, steps, chunk)
                fitted["ALL"] = fit_from(d, "ALL", [go, {**go, **fitted["F:M"][0]}], steps, chunk)
                fitted["ALL+"] = fit(d, "ALL+", {**go, **fitted["F:multi"][0], **fitted["ALL"][0]}, steps, chunk)
                del d
                for form, (pr, curve) in fitted.items():
                    out["fits"][f"{form}/fold{k}"] = {"curve": curve, **{q: [round(x, 4) for x in v.tolist()] for q, v in pr.items()}}
                for sid in folds[1 - k]:
                    e = load_rows12(*stores[sid], j, cols, device)
                    for form, (pr, _) in (("M", ({}, None)), *fitted.items()):
                        with torch.no_grad():
                            b = torch.cat([form_bits(q, "K" if form == "M" else form, pr).double().sum(-1) for q in pieces(e, chunk)])
                        tot = torch.zeros(4, dtype=torch.float64, device=device).index_add_(0, e["stage"], b)
                        out["bits"].setdefault(form, {})[sid] = tot.tolist()
                    del e
                print(f"[probe 12] {s} group {j} fold {k}: {time.time() - t1:.1f} s", flush=True)
            files[j].with_suffix(".tmp").write_text(json.dumps(out))
            files[j].with_suffix(".tmp").replace(files[j])
            torch.cuda.empty_cache()
        cor = kept / f"{s}_cor.json"
        if stores is not None and not cor.exists():
            cor.write_text(json.dumps({"rows": {sid: [v[0]["part_rows"], int(v[0]["x"].shape[0]), v[0]["check"]] for sid, v in stores.items()},
                                       "correlation": {sid: v[2]["cor"] for sid, v in stores.items()}}))
        del stores
        extra = json.loads(cor.read_text())
        rs = [json.loads(f.read_text()) for f in files]
        result["fits"].update({f"{s}/{j}/{k}": v for j, r in enumerate(rs) for k, v in r["fits"].items()})
        result["correlation"][s] = extra["correlation"]
        result["streams"][s] = {}
        for sid in ids:
            fm = [sum(r["fm"][sid][t] for r in rs) for t in range(4)]
            result["streams"][s][sid] = {"part_rows": extra["rows"][sid][0], "rows": extra["rows"][sid][1], "check": extra["rows"][sid][2],
                                         "fm": fm, **{form: [fm[0]] + [sum(r["bits"][form][sid][t] for r in rs) for t in (1, 2, 3)]
                                                      for form in rs[0]["bits"]}}
        print(f"[probe 12] {s} done; {time.time() - t0:.0f} s", flush=True)
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))
    print("[probe 12] done", result["seconds"], "s; peak", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), "GiB", flush=True)


def stage_test(cache: Path) -> None:
    """On the CPU, probe 11's rows of one scene with made-up ranges: M's bits and form F as probe 11 computes them."""
    torch.manual_seed(0)
    for s in ("geo", "fea"):
        d = torch.load(sorted(cache.glob(f"*_{s}.pt"))[0], weights_only=False)
        n, C = d["x"].shape
        near = {"near": torch.cat([d["near"], torch.randint(0, d["cum"][1], (n, FAR - 16)).int()], 1),
                "rand": torch.randint(0, d["cum"][1], (n, FAR)).int(), "r16": torch.randn(n, C)}
        errs = errors_by_range(d, near, "cpu")
        j, cols = 0, [0, 1, 2] if s == "geo" else [0]
        e = load_rows12(d, near, errs, j, cols, "cpu", 16)
        old = P.load_rows(d, j, cols, "M", "cpu", 16)
        a = (form_bits(e, "K", {}) - P.form_bits(old, "M", "K", {}, None)).abs().max().item()
        pr = {k: 0.2 * torch.randn(len(cols)) for k in KON + SINGLE}
        b = (form_bits(e, "F:M", {**{k: pr[k] for k in KON}, **{f"{k}@M": pr[k] for k in SINGLE}})
             - P.form_bits(old, "M", "F", pr, None)).abs().max().item()
        pr = {k: 0.2 * torch.randn(len(cols)) + START.get(k, 0.0) for k in P.NAMES["ALL"]}
        c = (form_bits(e, "ALL", {**{k: v for k, v in pr.items() if k not in SINGLE}, **{f"{k}@M": pr[k] for k in SINGLE}})
             - P.form_bits(old, "M", "ALL", pr, None)).abs().max().item()
        z = {k: 0.1 * torch.randn(len(cols)) for k in NAMES["ALL+"]}
        moved = form_bits(e, "ALL+", z)
        print(f"{s}: rows {e['x'].shape}, M's bits {a:.1e}, F {b:.1e}, ALL {c:.1e} apart at most; ALL+ finite {bool(torch.isfinite(moved).all())}; "
              f"correlation of z, first channel, by rank {[round(v, 3) for v in errs['cor']['z'][0]]}", flush=True)
        f, curve = fit(e, "F:multi", {}, 6, 4096)
        print(f"{s}: F:multi's fit runs, bits per symbol {curve}", flush=True)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "test":
        stage_test(Path(a[2]))
        sys.exit(0)
    if a[1] == "near":
        stage_near(float(a[2]), Path(a[3]), Path(a[4]), int(a[5]) if len(a) > 5 else 20, int(a[6]) if len(a) > 6 else 10 ** 6)
    else:
        stage_fits(float(a[2]), Path(a[3]), Path(a[4]), a[5], int(a[6]) if len(a) > 6 else 20, float(a[7]) if len(a) > 7 else 1.0)
