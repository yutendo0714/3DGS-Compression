"""E082 (docs/experiments/E082_fcgs_self_memory_room.md): how many bits a memory of the scene's own decoded rows saves
when its nearest rows' distribution is mixed into E069's FM (lambda 4e-4, seed 0, 80,000 steps), beyond the same
memory read at random. The memory is an LZ-style dictionary that the decoder builds as it decodes: the (key, symbols)
pairs of the part's rows in the coding stages before the row's. Descriptive; E081's measurement with the scene's own
rows in place of other scenes' rows.

Rows (the queries): E081's rows: E069's 20 dev scenes, the first part (<= 1M Gaussians), 16,384 random rows per
stream (all when fewer; the scene's generator seeded 81,000 + its dev index, drawn stream by stream in order), so the
rows, FM's masses and E081's forms are paired row for row (the report keeps the base bits to check it).
Memory of a row in coding stage g >= 1 (FCGS's four stages of a part: a random sixth, a sixth, a third and a third
of the rows): every row of the same stream in stages 0 .. g-1 of the part. That is a prefix of the coded order, and
the decoder has those rows' keys and symbols before stage g. A row in stage 0 (or with fewer than k rows before its
stage) has no memory and keeps FM's bits.
Key: E081's (per channel group, the input of FM's extra component's output heads, 512 numbers, single precision),
computed for every coded row stage by stage in chunks; distances squared Euclidean in single precision after the
memory's mean key is subtracted, exact (gsclab.probes.fcgs_knn_room.nearest).
Mixture, kernel and fit as E081: p = (1 - alpha_c) p_FM + alpha_c p_M with
    p_M(x) = sum_i w_i [Phi((x + q/2 - v_i) / h_c) - Phi((x - q/2 - v_i) / h_c)],  h_c = exp(eta_c) q_c,
w = softmax(-d / tau_j), tau_j = exp(theta_j) dbar_j (dbar_j the median nearest distance of the fit's rows); a_c,
eta_c per channel and theta_j per group from a = -8, eta = 0, theta = 0; Adam lr 0.05, 300 steps over the fold's rows
that have a memory; two folds of dev scenes (the dev list's first and second ten), each scene measured with the fold
that did not see it, over all its rows (stage 0's at FM's bits).
Forms: S (the k = 16 nearest rows of the memory), RS (16 rows of the memory drawn uniformly per row and group, equal
weights: the control, the scene's own symbols not chosen by the key).

Stages (resumable): 1. per dev scene and stream (<cache>/dev_<scene>_<stream>.pt): the rows' symbols, FM's masses,
stages, S's distances and symbols, RS's symbols; 2. the fits and the measurements (<out>/self_memory_room.json).

    python -m gsclab.capped --gpu-fraction 0.167 --threads 4 --report-peak gsclab.probes.fcgs_self_memory_room \\
        [--out outputs/E082] [--cache ~/.cache/gsclab/E082] [--trial]
--trial: stage 1 on the largest dev scene (into a temporary folder; the keys of the drawn rows against E081's way of
computing them), stage 2 on made-up data of the full size (one fea group, three fit steps per form); peaks and times;
nothing kept.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import torch

from ..fcgs_dict import STREAMS, _rows, _stream_tensors, channel_groups
from ..fcgs_entropy import Grids, mixture_bits, prepare
from ..fcgs_train import parts_of, scene_id, splits
from ..paths import OUTPUTS
from .fcgs_knn_room import (A_START, DEV_SEED, ELEMENTS, FIRST, FLOOR, K, LR, ROWS, STEPS, base_bits, group_keys,
                            mixed_bits, nearest)

FORMS = ("S", "RS")
RANDOM_SEED = 82000                    # + the dev index: RS's draws, scene by scene, stream and group in order
ROW_CHUNK = 32768                      # rows per chunk when every coded row's keys are computed
KEY_TOLERANCE = 1e-3                   # the key check's largest difference, relative to the largest key
CACHE = Path.home() / ".cache" / "gsclab" / "E082"
OUT = OUTPUTS / "E082"
E081_REPORT = OUTPUTS / "E081" / "knn_room.json"


# ---------------------------------------------------------------- stage 1: rows, keys, the memory's neighbours

@torch.no_grad()
def all_keys(extra, p: dict, stream: str, grids: Grids) -> list[torch.Tensor]:
    """Every coded row's keys, one [n, 512] float32 CPU tensor per channel group, stage by stage in chunks (each
    stage's grids built once, as gsclab.fcgs_dict.stream_bits reads them)."""
    n, groups = grids.n, len(extra.groups)
    out = None
    for g in range(4):
        lo, hi = grids.cum[g], grids.cum[g + 1]
        if hi <= lo:
            continue
        built = grids.build(g) if g > 0 else None
        for i in range(lo, hi, ROW_CHUNK):
            rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                   else grids.xyz.new_zeros(len(rows), 12 * grids.width))
            keys = group_keys(extra, _rows(p, stream, grids, rows, torch.cat([ctx, grids.freq[rows]], -1)))
            if out is None:
                out = [torch.empty(n, keys.shape[-1]) for _ in range(groups)]
            for j in range(groups):
                out[j][i: i + len(rows)] = keys[:, j].float().cpu()
            del keys, ctx
        del built
    return out


def stages_of(idx: torch.Tensor, cum: list[int]) -> torch.Tensor:
    """The coding stage (0..3) of coded rows `idx` (as Grids.group_of)."""
    return torch.bucketize(idx, torch.tensor(cum[1:4], dtype=idx.dtype), right=True)


@torch.no_grad()
def self_neighbours(keys: torch.Tensor, x: torch.Tensor, idx: torch.Tensor, stage: torch.Tensor, cum: list[int],
                    cols: list[int], generator: torch.Generator, device) -> dict:
    """For the drawn rows `idx` (their stages `stage`) and one channel group (keys [n, D] of every coded row, x [n, C]
    every coded row's symbols): S's k nearest rows among the rows of the earlier stages (distances [Q, k], symbols
    [Q, k, C_group]) and RS's k uniform draws among the same rows (symbols); rows without a memory (stage 0, or
    fewer than k rows before their stage) get zeros and has = False."""
    nq = idx.shape[0]
    c = len(cols)
    out = {"has": torch.zeros(nq, dtype=torch.bool), "S_d": torch.zeros(nq, K), "S_v": torch.zeros(nq, K, c),
           "RS_v": torch.zeros(nq, K, c)}
    xc = x[:, cols]
    for g in (1, 2, 3):
        sel = (stage == g).nonzero()[:, 0]
        m = cum[g]
        if len(sel) == 0 or m < K:
            continue
        found = nearest(keys[:m], keys[idx[sel]], K, 0, device)["all"]
        nb, d = found
        out["S_d"][sel] = d
        out["S_v"][sel] = xc[nb.long()]
        drawn = torch.randint(0, m, (len(sel), K), generator=generator)
        out["RS_v"][sel] = xc[drawn]
        out["has"][sel] = True
    return out


@torch.no_grad()
def scene_rows(model, extras: dict, ply: Path, index: int, rows: int, device, check: bool = True) -> dict:
    """Per stream: E081's drawn rows (symbols, steps, FM's masses, FCGS's float32 bits), their stages, the part's
    stage boundaries, and per channel group S's and RS's neighbours; with `check`, the largest relative difference
    between the drawn rows' keys computed with every row (stage by stage) and as E081 computed them."""
    from .fcgs_scene_adapt import fixed_components
    from .fcgs_shape_room import symbol_ends

    xyz, fea, _ = parts_of(ply, device="cpu")
    first = slice(0, FIRST)
    p = prepare(model, xyz[first].cuda(), fea[first].cuda())
    generator = torch.Generator().manual_seed(DEV_SEED + index)      # E081's: the same rows
    drawer = torch.Generator().manual_seed(RANDOM_SEED + index)
    out = {"gaussians": p["n"], "streams": {}}
    for s in STREAMS:
        grids = Grids(model, p, s)
        n = grids.n
        idx = torch.randperm(n, generator=generator)[: min(rows, n)]
        idx_dev = idx.to(grids.xyz.device)
        r = _rows(p, s, grids, idx_dev, grids.context(idx_dev))
        q = r["q"][0]
        if not bool((r["q"] == q).all()):
            raise ValueError(f"{s}: the steps differ between rows")
        comps = fixed_components(model, s, r)
        comps.append(tuple(t.detach() for t in extras[s](r)))
        means, scales, logits = ([c[i] for c in comps] for i in range(3))
        ends = symbol_ends(comps, r["x"], r["q"])
        d = {"part_rows": n, "cum": list(grids.cum), "x": r["x"].float().cpu(), "q": q.float().cpu(),
             "fcgs_bits": mixture_bits(r["x"], means, scales, logits, r["q"]).double().sum().item(),
             "p_fm": ends["u_hi"] - ends["u_lo"], "c_fm": ends["u_lo"] + (1.0 - ends["u_hi"])}
        drawn_keys = group_keys(extras[s], r).float().cpu() if check else None
        del comps, means, scales, logits, ends, r
        keys = all_keys(extras[s], p, s, grids)
        x_all = _stream_tensors(p, s)[1].float().cpu()
        del grids
        torch.cuda.empty_cache()
        if check:
            d["key_check"] = max(((keys[j][idx] - drawn_keys[:, j]).abs().max()
                                  / drawn_keys[:, j].abs().max().clamp_min(1e-12)).item() for j in range(len(keys)))
            if not torch.equal(x_all[idx], d["x"]):
                raise ValueError(f"{s}: the drawn rows' symbols differ from every row's")
            if d["key_check"] > KEY_TOLERANCE:
                raise ValueError(f"{s}: the drawn rows' keys differ from every row's by {d['key_check']:.2e}")
        stage = stages_of(idx, d["cum"])
        d["stage"] = stage.to(torch.int8)
        d["groups"] = {}
        for j, cols in enumerate(channel_groups(s)):
            d["groups"][j] = self_neighbours(keys[j], x_all, idx, stage, d["cum"], cols, drawer, device)
        d["has"] = d["groups"][0]["has"]
        out["streams"][s] = d
        del keys, x_all
        torch.cuda.empty_cache()
    del p
    torch.cuda.empty_cache()
    return out


def dev_scenes(count: int) -> list[Path]:
    return splits()["dev"][:count]


def file_of(cache: Path, sid: str, stream: str) -> Path:
    return cache / f"dev_{sid}_{stream}.pt"


def stage_rows(cache: Path, dev: list[Path], rows: int, device) -> None:
    from .fcgs_scene_adapt import base_model

    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False          # exact float32 products (as E081's search)
    try:
        todo = [(i, ply) for i, ply in enumerate(dev)
                if not all(file_of(cache, scene_id(ply)[:12], s).exists() for s in STREAMS)]
        if not todo:
            return
        model, extras = base_model("FM")
        for i, ply in todo:
            t0 = time.time()
            sid = scene_id(ply)[:12]
            res = scene_rows(model, extras, ply, i, rows, device)
            for s in STREAMS:
                torch.save({"gaussians": res["gaussians"], **res["streams"][s]}, file_of(cache, sid, s))
            print(f"[E082] rows {i} {sid}: {time.time() - t0:.1f} s (key check "
                  f"{max(res['streams'][s]['key_check'] for s in STREAMS):.2e})", flush=True)
        del model, extras
        torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


# ---------------------------------------------------------------- stage 2: fits and measurements

class SelfGroup:
    """One stream's channel group and one form on the device: the dev rows' symbols and FM's masses (float32), which
    rows have a memory, and the form's neighbours' symbols (and S's distances)."""

    def __init__(self, dev: list[dict], j: int, cols: list[int], form: str, device):
        self.form, self.cols = form, cols
        self.x = torch.cat([d["x"][:, cols] for d in dev]).to(device)
        self.p_fm = torch.cat([d["p_fm"][:, cols] for d in dev]).float().to(device)
        self.c_fm = torch.cat([d["c_fm"][:, cols] for d in dev]).float().to(device)
        self.q = dev[0]["q"][cols].to(device)
        self.has = torch.cat([d["groups"][j]["has"] for d in dev]).to(device)
        self.stage = torch.cat([d["stage"].long() for d in dev]).to(device)
        self.v = torch.cat([d["groups"][j][f"{form}_v"] for d in dev]).to(device)
        self.dist = {"S": torch.cat([d["groups"][j]["S_d"] for d in dev]).to(device)} if form == "S" else {}
        self.chunk = max(1, ELEMENTS // (K * len(cols)))

    def bits(self, rows: torch.Tensor, form: str, a, eta, theta, dbar) -> torch.Tensor:
        """[len(rows), C] bits under the form's mixture; FM's bits where a row has no memory."""
        v = self.v[rows]
        if form == "RS":
            w = torch.full((len(rows), K), 1.0 / K, device=v.device)
        else:
            w = torch.softmax(-self.dist["S"][rows] / (torch.exp(theta) * dbar), -1)
        b = mixed_bits(self.x[rows], self.q, self.p_fm[rows], self.c_fm[rows], v, w, torch.sigmoid(a),
                       torch.exp(eta) * self.q)
        return torch.where(self.has[rows, None], b, base_bits(self.p_fm[rows], self.c_fm[rows]))

    def weights_entropy(self, rows: torch.Tensor, theta, dbar) -> float:
        """The mean over rows (with a memory) of exp(entropy of w): the effective number of neighbours."""
        rows = rows[self.has[rows]]
        total = 0.0
        for i in range(0, len(rows), self.chunk):
            rr = rows[i: i + self.chunk]
            w = torch.softmax(-self.dist["S"][rr] / (torch.exp(theta) * dbar), -1)
            total += torch.exp(-(w * torch.log(w.clamp_min(1e-30))).sum(-1)).sum().item()
        return total / max(1, len(rows))


def fit_group(g: SelfGroup, rows: torch.Tensor, steps: int, lr: float) -> dict:
    """E081's fit (Adam on the summed bits, the gradient accumulated over chunks) over the rows with a memory."""
    device = g.x.device
    rows = rows[g.has[rows]]
    c = len(g.cols)
    a = torch.full((c,), A_START, device=device, requires_grad=True)
    eta = torch.zeros(c, device=device, requires_grad=True)
    theta = torch.zeros((), device=device, requires_grad=g.form == "S")
    dbar = g.dist["S"][rows, 0].median().clamp_min(1e-12) if g.form == "S" else None
    optimiser = torch.optim.Adam([a, eta] + ([theta] if g.form == "S" else []), lr=lr)
    n_symbols = max(1, len(rows) * c)
    curve = []
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, len(rows), g.chunk):
            b = g.bits(rows[i: i + g.chunk], g.form, a, eta, theta, dbar).sum() / n_symbols
            b.backward()
            total += b.detach().double()
        optimiser.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total.item(), 6))
    return {"a": a.detach(), "eta": eta.detach(), "theta": theta.detach(), "dbar": dbar, "curve": curve}


@torch.no_grad()
def stage_sums(g: SelfGroup, rows: torch.Tensor, scene_of: torch.Tensor, n_scenes: int, form: str | None,
               fitted: dict | None) -> torch.Tensor:
    """[scene, stage] summed bits (float64) of the rows' symbols: FM's own (form None) or the form's mixture."""
    out = torch.zeros(n_scenes * 4, dtype=torch.float64, device=g.x.device)
    for i in range(0, len(rows), g.chunk):
        rr = rows[i: i + g.chunk]
        if form is None:
            b = base_bits(g.p_fm[rr], g.c_fm[rr])
        else:
            b = g.bits(rr, form, fitted["a"], fitted["eta"], fitted["theta"], fitted["dbar"])
        out.index_add_(0, scene_of[rr] * 4 + g.stage[rr], b.double().sum(-1))
    return out.view(n_scenes, 4)


def load_stream(cache: Path, sids: list[str], stream: str) -> list[dict]:
    return [torch.load(file_of(cache, sid, stream), weights_only=False) for sid in sids]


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
        dev = load_stream(cache, dev_ids, s)
        counts = [d["x"].shape[0] for d in dev]
        scene_of = torch.repeat_interleave(torch.arange(len(dev)), torch.tensor(counts)).to(device)
        fold_rows = [torch.cat([torch.arange(sum(counts[:i]), sum(counts[:i + 1])) for i in f]).to(device)
                     for f in folds]
        all_rows = torch.arange(sum(counts), device=device)
        n = len(dev_ids)
        st = {"scenes": {sid: {"fold": int(i >= half), "rows": counts[i], "part_rows": dev[i]["part_rows"],
                               "gaussians": dev[i]["gaussians"], "fcgs_bits": dev[i]["fcgs_bits"],
                               "cum": dev[i]["cum"], "key_check": dev[i]["key_check"],
                               "stage_rows": [int((dev[i]["stage"] == g).sum()) for g in range(4)],
                               "memory_rows": int(dev[i]["has"].sum()),
                               "base_bits": 0.0, "base_by_stage": [0.0] * 4,
                               "held_out": {f: 0.0 for f in FORMS}, "held_out_by_stage": {f: [0.0] * 4 for f in FORMS},
                               "in_sample": {f: 0.0 for f in FORMS}} for i, sid in enumerate(dev_ids)},
              "fits": {}}
        for j, cols in enumerate(channel_groups(s)):
            for form in FORMS:
                g = SelfGroup(dev, j, cols, form, device)
                if form == FORMS[0]:
                    base = stage_sums(g, all_rows, scene_of, n, None, None).cpu()
                    for i, sid in enumerate(dev_ids):
                        st["scenes"][sid]["base_bits"] += float(base[i].sum())
                        for t in range(4):
                            st["scenes"][sid]["base_by_stage"][t] += float(base[i, t])
                for k, fold in enumerate(folds):
                    t1 = time.time()
                    fitted = fit_group(g, fold_rows[k], steps, LR)
                    held = stage_sums(g, fold_rows[1 - k], scene_of, n, form, fitted).cpu()
                    own = stage_sums(g, fold_rows[k], scene_of, n, form, fitted).cpu()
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
                        **({"tau_over_dbar": torch.exp(fitted["theta"]).item(), "dbar": fitted["dbar"].item(),
                            "effective_neighbours": g.weights_entropy(fold_rows[1 - k], fitted["theta"],
                                                                      fitted["dbar"])}
                           if form == "S" else {}),
                        "seconds": round(time.time() - t1, 1)}
                    print(f"[E082] fit {s} group {j} {form} fold {k}: {time.time() - t1:.1f} s", flush=True)
                del g
                torch.cuda.empty_cache()
        st["seconds"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(st, indent=1))
        report["streams"][s] = st
        del dev
    return report


def e081_base_bits(path: Path = E081_REPORT) -> dict:
    """{scene: {stream: base bits}} from E081's report (empty if it is not there)."""
    if not path.exists():
        return {}
    r = json.loads(path.read_text())
    return {sid: {s: sc["streams"][s]["base_bits"] for s in sc["streams"]} for sid, sc in r["scenes"].items()}


def report_of(fits: dict, dev_ids: list[str], steps: int) -> dict:
    """The probe's report: per scene and stream the bits and the stages; the fits; the settings; the pairing with
    E081's rows (the largest relative difference of FM's bits per scene and stream, when E081's report is there)."""
    out = {"settings": {"rows": ROWS, "k": K, "steps": steps, "lr": LR, "a_start": A_START, "floor": FLOOR,
                        "random_seed": RANDOM_SEED},
           "scenes": {}, "fits": {}}
    for s, st in fits["streams"].items():
        for key, f in st["fits"].items():
            out["fits"][f"{s}/{key}"] = f
        for sid, sc in st["scenes"].items():
            o = out["scenes"].setdefault(sid, {"fold": sc["fold"], "gaussians": sc["gaussians"], "streams": {}})
            o["streams"][s] = {k: sc[k] for k in ("rows", "part_rows", "cum", "stage_rows", "memory_rows",
                                                   "key_check", "fcgs_bits", "base_bits", "base_by_stage",
                                                   "held_out", "held_out_by_stage", "in_sample")}
    e081 = e081_base_bits()
    diffs = [abs(out["scenes"][sid]["streams"][s]["base_bits"] - e081[sid][s]) / e081[sid][s]
             for sid in out["scenes"] if sid in e081 for s in out["scenes"][sid]["streams"] if s in e081[sid]]
    out["pairing_with_e081"] = {"pairs": len(diffs), "max_relative_difference": max(diffs) if diffs else None}
    return out


# ---------------------------------------------------------------- the trial

def peak(label: str, t0: float) -> dict:
    out = {"stage": label, "seconds": round(time.time() - t0, 1),
           "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
           "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
    print(f"[E082] trial {out}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    return out


def trial(dev: list[Path], rows: int) -> list[dict]:
    """Stage 1 on the largest dev scene (a full part of 1M Gaussians: the largest memory; the key check printed);
    stage 2 on made-up data of the full size (one fea group: the most channels per group; three fit steps per
    form)."""
    from ..fcgs_token_train import vertex_count
    from .fcgs_scene_adapt import base_model

    device = "cuda"
    out = []
    largest = max(range(len(dev)), key=lambda i: vertex_count(dev[i]))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, extras = base_model("FM")
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            res = scene_rows(model, extras, dev[largest], largest, rows, device)
            torch.save(res, Path(tmp) / "dev.pt")
            for s in STREAMS:
                d = res["streams"][s]
                print(f"[E082] trial rows {scene_id(dev[largest])[:12]} {s}: part {d['part_rows']} rows, stages "
                      f"{[int((d['stage'] == g).sum()) for g in range(4)]}, with a memory {int(d['has'].sum())}, "
                      f"key check {d['key_check']:.2e}", flush=True)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    del model, extras, res
    torch.cuda.empty_cache()
    out.append(peak("rows and neighbours (the largest dev scene)", t0))

    t0 = time.time()
    generator = torch.Generator().manual_seed(0)
    cols = list(range(64))
    fake = []
    for _ in range(20):
        p_fm = torch.rand(rows, 64, generator=generator, dtype=torch.float64)
        has = torch.rand(rows, generator=generator) > 1 / 6
        fake.append({"x": torch.randint(-20, 20, (rows, 64), generator=generator).float(), "p_fm": p_fm,
                     "c_fm": 1.0 - p_fm, "q": torch.ones(64),
                     "stage": torch.where(has, torch.randint(1, 4, (rows,), generator=generator), 0).to(torch.int8),
                     "groups": {0: {"has": has, "S_d": torch.rand(rows, K, generator=generator),
                                    "S_v": torch.randint(-20, 20, (rows, K, 64), generator=generator).float(),
                                    "RS_v": torch.randint(-20, 20, (rows, K, 64), generator=generator).float()}}})
    n = 20 * rows
    scene_of = torch.repeat_interleave(torch.arange(20), rows).to(device)
    for form in FORMS:
        g = SelfGroup(fake, 0, cols, form, device)
        fitted = fit_group(g, torch.arange(n // 2, device=device), 3, LR)
        stage_sums(g, torch.arange(n, device=device), scene_of, 20, form, fitted)
        del g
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
    (args.out / "self_memory_room.json").write_text(json.dumps(report_of(fits, dev_ids, args.steps), indent=1))
    print(f"[E082] report: {args.out / 'self_memory_room.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
