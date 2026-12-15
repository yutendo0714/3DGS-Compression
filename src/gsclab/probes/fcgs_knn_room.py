"""E081 (docs/experiments/E081_fcgs_knn_memory_room.md): how many bits a non-parametric memory of other scenes' rows
(kNN-LM's datastore: the training scenes' (key, symbols) pairs, kept as they are) saves when its neighbours'
distribution is mixed into E069's FM (lambda 4e-4, seed 0, 80,000 steps), beyond a memory read at random.
Descriptive; the room of a dictionary whose size is the data's, not the parameters', before anything is trained.

Rows: each scene's first part (<= 1M Gaussians), 16,384 random rows per stream (all when fewer): E069's 20 dev scenes
(the queries; the scene's own generator seeded 81,000 + its dev index) and the first 96 of E069's training scenes
(the memory; 81,500 + the index), drawn stream by stream in order.
Key of a row and channel group j (E069's groups: fea 4 x 64, feq 3 x 16, geo 1 x 8): the input of FM's extra
component's output heads, y = [skip(q), post(read(pre(inp(q))))] (512 numbers), q the component's query (the
decoder has it before the group's symbols). Keys are stored in single precision (a few rows' spatial contexts make
keys beyond half precision's range); distances are squared Euclidean in single precision after the memory's mean key
is subtracted, exact (every entry).
Memory distribution of channel c of group j for the k = 16 nearest entries (distances d_i, symbols v_i):
    p_X(x) = sum_i w_i [Phi((x + q/2 - v_i) / h_c) - Phi((x - q/2 - v_i) / h_c)],
    w = softmax(-d / tau_j), tau_j = exp(theta_j) * dbar_j (dbar_j: the median of the fit's rows' nearest distance),
    h_c = exp(eta_c) * q_c;
mixed with FM's mixture mass: p = (1 - alpha_c) p_FM + alpha_c p_X, alpha_c = sigmoid(a_c); bits -log2(max(p, 1e-9))
(1 - p computed apart, so masses near 1 keep their digits). Fitted per stream: a_c, eta_c per channel and theta_j per
group (from a = -8, eta = 0, theta = 0; Adam, lr 0.05, 300 steps, all of a fold's rows each step); two folds of dev
scenes (the dev list's first and second ten), each scene measured with the fold that did not see it.
Forms: X (the 96 scenes), R (16 entries of X's memory drawn uniformly per row and group, equal weights: the control,
a memory not chosen by the key), X24 (X's memory cut to the first 24 scenes; descriptive).

Stages (resumable): 1. rows, keys and symbols of every scene (dev: FM's masses too) under <cache>, one file per
scene and stream and one per scene, stream and group for the keys; 2. the neighbours (X and X24 in one pass) and R's draws; 3. the fits and the measurements
(<out>/knn_room.json).

    python -m gsclab.capped --gpu-fraction 0.167 --threads 4 --report-peak gsclab.probes.fcgs_knn_room \\
        [--out outputs/E081] [--cache ~/.cache/gsclab/E081] [--trial]
--trial: stage 1 on the first dev scene and the largest of the memory's scenes (into a temporary folder), stages 2 and
3 on made-up data of the full size (a few fit steps); peaks and times; nothing kept.
"""
import argparse
import json
import math
import tempfile
import time
from pathlib import Path

import torch

from ..fcgs_dict import STREAMS, _rows, channel_groups
from ..fcgs_entropy import Grids, mixture_bits, prepare
from ..fcgs_train import parts_of, scene_id, splits
from ..paths import OUTPUTS

ROWS = 16384
K = 16
MEMORY_SCENES = 96
SMALL_SCENES = 24
DEV_SEED, MEMORY_SEED, RANDOM_SEED = 81000, 81500, 81
STEPS = 300
LR = 0.05
A_START = -8.0
FLOOR = 1e-9
FIRST = 1_000_000
KEY_CHUNK, QUERY_CHUNK = 32768, 4096
ELEMENTS = 1 << 22                     # rows x neighbours x channels per chunk of the fit and the measurement
VARIANTS = ("X", "R", "X24")
CACHE = Path.home() / ".cache" / "gsclab" / "E081"
OUT = OUTPUTS / "E081"


# ---------------------------------------------------------------- stage 1: rows, keys, symbols

@torch.no_grad()
def group_keys(extra, r: dict) -> torch.Tensor:
    """[rows, groups, 2 x width]: per channel group, the input of the extra component's output heads (as forward)."""
    out = []
    for j in range(len(extra.groups)):
        q = extra.query(r, j)
        x = extra.post(extra.read(extra.pre(extra.inp(q))))
        out.append(torch.cat([extra.skip(q), x], -1))
    return torch.stack(out, 1)


@torch.no_grad()
def scene_rows(model, extras: dict, ply: Path, generator: torch.Generator, rows: int, dev: bool) -> dict:
    """Per stream: the drawn rows' keys (fp16), symbols and steps (one per channel), the part's row count; for a dev
    scene also FM's mass of each symbol's bin and its complement (float64) and FCGS's own float32 bits of the rows."""
    from .fcgs_scene_adapt import fixed_components
    from .fcgs_shape_room import symbol_ends

    xyz, fea, _ = parts_of(ply, device="cpu")
    first = slice(0, FIRST)
    p = prepare(model, xyz[first].cuda(), fea[first].cuda())
    out = {"gaussians": p["n"], "streams": {}}
    for s in STREAMS:
        grids = Grids(model, p, s)
        n = grids.n
        idx = torch.randperm(n, generator=generator)[: min(rows, n)].to(grids.xyz.device)
        r = _rows(p, s, grids, idx, grids.context(idx))
        del grids
        q = r["q"][0]
        if not bool((r["q"] == q).all()):
            raise ValueError(f"{s}: the steps differ between rows")
        d = {"part_rows": n, "keys": group_keys(extras[s], r).float().cpu(), "x": r["x"].float().cpu(),
             "q": q.float().cpu()}
        if dev:
            comps = fixed_components(model, s, r)
            comps.append(tuple(t.detach() for t in extras[s](r)))
            means, scales, logits = ([c[i] for c in comps] for i in range(3))
            d["fcgs_bits"] = mixture_bits(r["x"], means, scales, logits, r["q"]).double().sum().item()
            ends = symbol_ends(comps, r["x"], r["q"])
            d["p_fm"] = ends["u_hi"] - ends["u_lo"]
            d["c_fm"] = ends["u_lo"] + (1.0 - ends["u_hi"])
            del comps, means, scales, logits, ends
        out["streams"][s] = d
        del r
        torch.cuda.empty_cache()
    del p
    torch.cuda.empty_cache()
    return out


def scene_lists(dev_count: int, memory_count: int) -> tuple[list[Path], list[Path]]:
    sp = splits()
    return sp["dev"][:dev_count], sp["train"][:memory_count]


def file_of(cache: Path, kind: str, sid: str, stream: str) -> Path:
    return cache / f"{kind}_{sid}_{stream}.pt"


def keys_of(cache: Path, kind: str, sid: str, stream: str, group: int) -> Path:
    return cache / f"keys_{kind}_{sid}_{stream}_g{group}.pt"


def stage_rows(cache: Path, dev: list[Path], memory: list[Path], rows: int) -> None:
    from .fcgs_scene_adapt import base_model

    todo = [("dev", i, ply) for i, ply in enumerate(dev)] + [("mem", i, ply) for i, ply in enumerate(memory)]
    todo = [t for t in todo if not all(file_of(cache, t[0], scene_id(t[2])[:12], s).exists() for s in STREAMS)]
    # (a stream's main file is written after its key files: present means complete)
    if not todo:
        return
    model, extras = base_model("FM")
    for kind, i, ply in todo:
        t0 = time.time()
        sid = scene_id(ply)[:12]
        generator = torch.Generator().manual_seed((DEV_SEED if kind == "dev" else MEMORY_SEED) + i)
        out = scene_rows(model, extras, ply, generator, rows, dev=kind == "dev")
        for s in STREAMS:
            d = out["streams"][s]
            keys = d.pop("keys")
            for j in range(keys.shape[1]):
                torch.save(keys[:, j].contiguous(), keys_of(cache, kind, sid, s, j))
            torch.save({"gaussians": out["gaussians"], **d}, file_of(cache, kind, sid, s))   # last: the scene's mark
        print(f"[E081] rows {kind} {i} {sid}: {time.time() - t0:.1f} s", flush=True)
    del model, extras
    torch.cuda.empty_cache()


# ---------------------------------------------------------------- stage 2: neighbours

@torch.no_grad()
def nearest(memory: torch.Tensor, queries: torch.Tensor, k: int, limit: int, device,
            key_chunk: int = KEY_CHUNK, query_chunk: int = QUERY_CHUNK) -> dict:
    """The k nearest memory rows of every query (squared Euclidean, float32, after subtracting the memory's mean
    row), over the whole memory ("all") and over its first `limit` rows ("small"): {name: (indices int32 [Q, k],
    distances float32 [Q, k])}, both on the CPU, nearest first."""
    m = memory.shape[0]
    mu = torch.zeros(memory.shape[1], dtype=torch.float64)
    for s in range(0, m, key_chunk):
        mu += memory[s: s + key_chunk].double().sum(0)
    mu = (mu / m).float().to(device)
    qs = queries.to(device).float() - mu
    qn = (qs ** 2).sum(1)
    n = qs.shape[0]
    best = {name: (torch.full((n, k), math.inf, device=device), torch.full((n, k), -1, dtype=torch.long, device=device))
            for name in ("all", "small")}
    for s in range(0, m, key_chunk):
        e = min(s + key_chunk, m)
        kc = memory[s:e].to(device).float() - mu
        kn = (kc ** 2).sum(1)
        for a in range(0, n, query_chunk):
            b = min(a + query_chunk, n)
            d = (qn[a:b, None] + kn[None, :] - 2.0 * (qs[a:b] @ kc.T)).clamp_min_(0)
            for name, end in (("all", e), ("small", min(e, limit))):
                width = end - s
                if width <= 0:
                    continue
                v, i = torch.topk(d[:, :width], min(k, width), dim=1, largest=False)
                bv, bi = best[name]
                cv, ci = torch.cat([bv[a:b], v], 1), torch.cat([bi[a:b], i + s], 1)
                v2, j2 = torch.topk(cv, k, dim=1, largest=False)
                bv[a:b], bi[a:b] = v2, torch.gather(ci, 1, j2)
            del d
        del kc, kn
    return {name: (bi.int().cpu(), bv.cpu()) for name, (bv, bi) in best.items()}


def load_stream(cache: Path, kind: str, sids: list[str], stream: str) -> list[dict]:
    return [torch.load(file_of(cache, kind, sid, stream), weights_only=False) for sid in sids]


def load_keys(cache: Path, kind: str, sids: list[str], stream: str, group: int) -> torch.Tensor:
    return torch.cat([torch.load(keys_of(cache, kind, sid, stream, group), weights_only=False) for sid in sids])


def stage_neighbours(cache: Path, dev_ids: list[str], mem_ids: list[str], device) -> None:
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False          # exact float32 products (TF32 would reorder near ties)
    try:
        for s in STREAMS:
            path = cache / f"neighbours_{s}.pt"
            if path.exists():
                continue
            t0 = time.time()
            rows = [d["x"].shape[0] for d in load_stream(cache, "mem", mem_ids, s)]
            limit = sum(rows[:SMALL_SCENES])
            out = {"limit": limit, "entries": sum(rows), "groups": {}}
            for j in range(len(channel_groups(s))):
                memory = load_keys(cache, "mem", mem_ids, s, j)
                queries = load_keys(cache, "dev", dev_ids, s, j)
                found = nearest(memory, queries, K, limit, device)
                out["groups"][j] = {"X": found["all"], "X24": found["small"]}
                del memory, queries, found
                torch.cuda.empty_cache()
                print(f"[E081] neighbours {s} group {j}: {time.time() - t0:.1f} s", flush=True)
            torch.save(out, path)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old
    path = cache / "random.pt"
    if not path.exists():
        generator = torch.Generator().manual_seed(RANDOM_SEED)
        out = {}
        for s in STREAMS:
            nb = torch.load(cache / f"neighbours_{s}.pt", weights_only=False)
            n = nb["groups"][0]["X"][0].shape[0]
            out[s] = {j: torch.randint(0, nb["entries"], (n, K), generator=generator).int()
                      for j in sorted(nb["groups"])}
        torch.save(out, path)


# ---------------------------------------------------------------- stage 3: fits and measurements

def mixed_bits(x, q, p_fm, c_fm, v, w, alpha, h) -> torch.Tensor:
    """Bits of each symbol under (1 - alpha) p_FM + alpha p_X. x, p_fm, c_fm: [n, C] (c_fm = 1 - p_fm, computed
    apart); q, alpha, h: [C]; v: [n, k, C] the neighbours' symbols; w: [n, k] weights summing to 1."""
    hi = (x[:, None, :] + 0.5 * q - v) / h
    lo = (x[:, None, :] - 0.5 * q - v) / h
    ww = w[:, :, None]
    p_x = (ww * (torch.special.ndtr(hi) - torch.special.ndtr(lo))).sum(1)
    c_x = (ww * (torch.special.ndtr(lo) + torch.special.ndtr(-hi))).sum(1)
    p = (1.0 - alpha) * p_fm + alpha * p_x
    c = ((1.0 - alpha) * c_fm + alpha * c_x).clamp(0.0, 0.5)
    return torch.where(p > 0.5, -torch.log1p(-c), -torch.log(p.clamp_min(FLOOR))) / math.log(2.0)


def base_bits(p_fm, c_fm) -> torch.Tensor:
    return torch.where(p_fm > 0.5, -torch.log1p(-c_fm.clamp(0.0, 0.5)), -torch.log(p_fm.clamp_min(FLOOR))) / math.log(2.0)


class Group:
    """One stream's channel group on the device: the dev rows' symbols and FM's masses (float32), the memory's
    symbols of the group, and each form's neighbours."""

    def __init__(self, dev: list[dict], memory_values: torch.Tensor, cols: list[int], found: dict, drawn: torch.Tensor,
                 device):
        self.cols = cols
        self.x = torch.cat([d["x"][:, cols] for d in dev]).to(device)
        self.p_fm = torch.cat([d["p_fm"][:, cols] for d in dev]).float().to(device)
        self.c_fm = torch.cat([d["c_fm"][:, cols] for d in dev]).float().to(device)
        self.q = dev[0]["q"][cols].to(device)
        self.values = memory_values[:, cols].contiguous().to(device)
        self.idx = {"X": found["X"][0].to(device), "X24": found["X24"][0].to(device), "R": drawn.to(device)}
        self.dist = {"X": found["X"][1].to(device), "X24": found["X24"][1].to(device)}
        self.chunk = max(1, ELEMENTS // (K * len(cols)))

    def bits(self, rows: torch.Tensor, form: str, a, eta, theta, dbar) -> torch.Tensor:
        """[len(rows), C] bits of the rows' symbols under the form's mixture (parameters as given)."""
        v = self.values[self.idx[form][rows].long()]                       # [n, k, C]
        if form == "R":
            w = torch.full((len(rows), K), 1.0 / K, device=v.device)
        else:
            w = torch.softmax(-self.dist[form][rows] / (torch.exp(theta) * dbar), -1)
        return mixed_bits(self.x[rows], self.q, self.p_fm[rows], self.c_fm[rows], v, w, torch.sigmoid(a),
                          torch.exp(eta) * self.q)

    def weights_entropy(self, rows: torch.Tensor, form: str, theta, dbar) -> float:
        """The mean over rows of exp(entropy of w): the effective number of neighbours."""
        total = 0.0
        for i in range(0, len(rows), self.chunk):
            rr = rows[i: i + self.chunk]
            w = torch.softmax(-self.dist[form][rr] / (torch.exp(theta) * dbar), -1)
            total += torch.exp(-(w * torch.log(w.clamp_min(1e-30))).sum(-1)).sum().item()
        return total / max(1, len(rows))


def fit_group(g: Group, rows: torch.Tensor, form: str, steps: int, lr: float) -> dict:
    """Adam on the summed bits of the rows (the gradient accumulated over chunks); returns the parameters."""
    device = g.x.device
    c = len(g.cols)
    a = torch.full((c,), A_START, device=device, requires_grad=True)
    eta = torch.zeros(c, device=device, requires_grad=True)
    theta = torch.zeros((), device=device, requires_grad=form != "R")
    dbar = g.dist[form][rows, 0].median().clamp_min(1e-12) if form != "R" else None
    optimiser = torch.optim.Adam([a, eta] + ([theta] if form != "R" else []), lr=lr)
    n_symbols = len(rows) * c
    curve = []
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        total = torch.zeros((), dtype=torch.float64, device=device)
        for i in range(0, len(rows), g.chunk):
            b = g.bits(rows[i: i + g.chunk], form, a, eta, theta, dbar).sum() / n_symbols
            b.backward()
            total += b.detach().double()
        optimiser.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total.item(), 6))
    return {"a": a.detach(), "eta": eta.detach(), "theta": theta.detach(), "dbar": dbar, "curve": curve}


@torch.no_grad()
def scene_sums(g: Group, rows: torch.Tensor, scene_of: torch.Tensor, n_scenes: int, form: str | None,
               fitted: dict | None) -> torch.Tensor:
    """Per scene, the summed bits (float64) of the rows' symbols: FM's own (form None) or the form's mixture."""
    out = torch.zeros(n_scenes, dtype=torch.float64, device=g.x.device)
    for i in range(0, len(rows), g.chunk):
        rr = rows[i: i + g.chunk]
        if form is None:
            b = base_bits(g.p_fm[rr], g.c_fm[rr])
        else:
            b = g.bits(rr, form, fitted["a"], fitted["eta"], fitted["theta"], fitted["dbar"])
        out.index_add_(0, scene_of[rr], b.double().sum(-1))
    return out


def stage_fits(cache: Path, dev_ids: list[str], mem_ids: list[str], steps: int, device) -> dict:
    """Every stream's fits and measurements; each stream's part is kept in <cache>/fits_<stream>.json."""
    neighbours_random = torch.load(cache / "random.pt", weights_only=False)
    half = len(dev_ids) // 2
    folds = [list(range(half)), list(range(half, len(dev_ids)))]
    report = {"streams": {}}
    for s in STREAMS:
        path = cache / f"fits_{s}.json"
        if path.exists():
            report["streams"][s] = json.loads(path.read_text())
            continue
        t0 = time.time()
        dev = load_stream(cache, "dev", dev_ids, s)
        mem = load_stream(cache, "mem", mem_ids, s)
        values = torch.cat([d["x"] for d in mem])
        nb = torch.load(cache / f"neighbours_{s}.pt", weights_only=False)
        counts = [d["x"].shape[0] for d in dev]
        scene_of = torch.repeat_interleave(torch.arange(len(dev)), torch.tensor(counts)).to(device)
        fold_rows = [torch.cat([torch.arange(sum(counts[:i]), sum(counts[:i + 1])) for i in f]).to(device)
                     for f in folds]
        all_rows = torch.arange(sum(counts), device=device)
        n = len(dev_ids)
        st = {"memory": {"entries": nb["entries"], "entries_small": nb["limit"],
                         "key_bytes": nb["entries"] * len(nb["groups"]) * 512 * 4,      # float32 keys of 512 numbers
                         "value_bytes": nb["entries"] * values.shape[1] * 4},
              "scenes": {sid: {"fold": int(i >= half), "rows": counts[i], "part_rows": dev[i]["part_rows"],
                               "gaussians": dev[i]["gaussians"], "fcgs_bits": dev[i]["fcgs_bits"],
                               "base_bits": 0.0, "held_out": {f: 0.0 for f in VARIANTS},
                               "in_sample": {f: 0.0 for f in VARIANTS}} for i, sid in enumerate(dev_ids)},
              "fits": {}}
        for j, cols in enumerate(channel_groups(s)):
            g = Group(dev, values, cols, nb["groups"][j], neighbours_random[s][j], device)
            base = scene_sums(g, all_rows, scene_of, n, None, None).cpu()
            for i, sid in enumerate(dev_ids):
                st["scenes"][sid]["base_bits"] += float(base[i])
            for form in VARIANTS:
                for k, fold in enumerate(folds):
                    t1 = time.time()
                    fitted = fit_group(g, fold_rows[k], form, steps, LR)
                    held = scene_sums(g, fold_rows[1 - k], scene_of, n, form, fitted).cpu()
                    own = scene_sums(g, fold_rows[k], scene_of, n, form, fitted).cpu()
                    for i in folds[1 - k]:
                        st["scenes"][dev_ids[i]]["held_out"][form] += float(held[i])
                    for i in fold:
                        st["scenes"][dev_ids[i]]["in_sample"][form] += float(own[i])
                    alpha = torch.sigmoid(fitted["a"])
                    st["fits"][f"{form}/fold{k}/group{j}"] = {
                        "curve": fitted["curve"], "alpha_mean": alpha.mean().item(), "alpha_max": alpha.max().item(),
                        "h_over_q_median": torch.exp(fitted["eta"]).median().item(),
                        **({"tau_over_dbar": torch.exp(fitted["theta"]).item(), "dbar": fitted["dbar"].item(),
                            "effective_neighbours": g.weights_entropy(fold_rows[1 - k], form, fitted["theta"],
                                                                      fitted["dbar"])}
                           if form != "R" else {}),
                        "seconds": round(time.time() - t1, 1)}
                    print(f"[E081] fit {s} group {j} {form} fold {k}: {time.time() - t1:.1f} s", flush=True)
            del g
            torch.cuda.empty_cache()
        st["seconds"] = round(time.time() - t0, 1)
        path.write_text(json.dumps(st, indent=1))
        report["streams"][s] = st
        del dev, mem, values, nb
    return report


def report_of(fits: dict, dev_ids: list[str], mem_ids: list[str], steps: int) -> dict:
    """The probe's report: per scene and stream the bits; the fits; the memory; the settings."""
    out = {"settings": {"rows": ROWS, "k": K, "memory_scenes": len(mem_ids), "small_scenes": SMALL_SCENES,
                        "steps": steps, "lr": LR, "a_start": A_START, "floor": FLOOR},
           "memory_scenes": mem_ids, "scenes": {}, "fits": {}, "memory": {}}
    for s, st in fits["streams"].items():
        out["memory"][s] = st["memory"]
        for key, f in st["fits"].items():
            out["fits"][f"{s}/{key}"] = f
        for sid, sc in st["scenes"].items():
            o = out["scenes"].setdefault(sid, {"fold": sc["fold"], "gaussians": sc["gaussians"], "streams": {}})
            o["streams"][s] = {k: sc[k] for k in ("rows", "part_rows", "fcgs_bits", "base_bits", "held_out",
                                                   "in_sample")}
    return out


# ---------------------------------------------------------------- the trial

def peak(label: str, t0: float) -> dict:
    out = {"stage": label, "seconds": round(time.time() - t0, 1),
           "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
           "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2 ** 30, 3)}
    print(f"[E081] trial {out}", flush=True)
    torch.cuda.reset_peak_memory_stats()
    return out


def trial(dev: list[Path], memory: list[Path], rows: int) -> list[dict]:
    """Stage 1 on the first dev scene and the memory's largest scene; stages 2 and 3 on made-up data of the full
    size (one group of fea: the most channels per group; three fit steps). Nothing kept."""
    from ..fcgs_token_train import vertex_count
    from .fcgs_scene_adapt import base_model

    device = "cuda"
    out = []
    largest = max(range(len(memory)), key=lambda i: vertex_count(memory[i]))
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    model, extras = base_model("FM")
    with tempfile.TemporaryDirectory() as tmp:
        for kind, i, ply in (("dev", 0, dev[0]), ("mem", largest, memory[largest])):
            generator = torch.Generator().manual_seed((DEV_SEED if kind == "dev" else MEMORY_SEED) + i)
            res = scene_rows(model, extras, ply, generator, rows, dev=kind == "dev")
            torch.save(res, Path(tmp) / f"{kind}.pt")
            print(f"[E081] trial rows {kind} {scene_id(ply)[:12]} ({res['gaussians']} Gaussians in the part): "
                  f"{ {s: tuple(res['streams'][s]['keys'].shape) for s in STREAMS} }", flush=True)
    del model, extras
    torch.cuda.empty_cache()
    out.append(peak("rows (two scenes)", t0))

    generator = torch.Generator().manual_seed(0)
    m, n = MEMORY_SCENES * rows, 20 * rows
    t0 = time.time()
    memory_keys = torch.randn(m, 512, generator=generator)
    queries = torch.randn(n, 512, generator=generator)
    found = nearest(memory_keys, queries, K, SMALL_SCENES * rows, device)
    del memory_keys, queries
    torch.cuda.empty_cache()
    out.append(peak("neighbours (one group, full size)", t0))

    t0 = time.time()
    cols = list(range(64))
    fake_dev = [{"x": torch.randint(-20, 20, (rows, 64), generator=generator).float(),
                 "p_fm": torch.rand(rows, 64, generator=generator, dtype=torch.float64),
                 "q": torch.ones(64)} for _ in range(20)]
    for d in fake_dev:
        d["c_fm"] = 1.0 - d["p_fm"]
    values = torch.randint(-20, 20, (m, 64), generator=generator).float()
    drawn = torch.randint(0, m, (n, K), generator=generator).int()
    g = Group(fake_dev, values, cols, {"X": found["all"], "X24": found["small"]}, drawn, device)
    rows_fit = torch.arange(n // 2, device=device)
    scene_of = torch.repeat_interleave(torch.arange(20), rows).to(device)
    for form in VARIANTS:
        fitted = fit_group(g, rows_fit, form, 3, LR)
        scene_sums(g, torch.arange(n, device=device), scene_of, 20, form, fitted)
    out.append(peak("fits (one fea group, full size, three steps per form)", t0))
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--memory-scenes", type=int, default=MEMORY_SCENES)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args(argv)
    dev, memory = scene_lists(args.scenes, args.memory_scenes)
    if args.trial:
        trial(dev, memory, args.rows)
        return 0
    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    dev_ids = [scene_id(p)[:12] for p in dev]
    mem_ids = [scene_id(p)[:12] for p in memory]
    stage_rows(args.cache, dev, memory, args.rows)
    stage_neighbours(args.cache, dev_ids, mem_ids, "cuda")
    fits = stage_fits(args.cache, dev_ids, mem_ids, args.steps, "cuda")
    (args.out / "knn_room.json").write_text(json.dumps(report_of(fits, dev_ids, mem_ids, args.steps), indent=1))
    print(f"[E081] report: {args.out / 'knn_room.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
