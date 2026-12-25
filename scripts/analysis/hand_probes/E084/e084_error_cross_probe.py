"""E084 hand probe 13 (descriptive; E084's readings are unchanged), 2026-12-25: whose errors should the reader of the error
memory (E091) be given: at the neighbours, the same channel's only or every channel's; and the row's own at its channel groups
decoded before? On probe 11's rows and cache (no FM, no M: numbers per channel fitted on ten scenes, measured on the other ten).

  z = (v - mu) / sig as in probes 11 and 12; D_c = the mean of clamp(z_c, -3, 3) over the 16 nearest earlier-stage rows.
  Form F of probe 12 with the range n16 (FM's scales, M's width and share linear in the logs of the mean z^2; FM's means
  + del sig_p S), where S is
    own       D_c itself (probe 12's F:n16);
    group     a linear map of D over the row's channel group;
    all       ... over all of the stream's live channels;
    self      a linear map of D_c and of the row's own clamp(z) at its earlier channel groups (fea, feq; geo has one group);
    all+self  of both sets.
  The maps are ridge regressions of the row's own clamp(z_c) without intercept (lambda 1e-3 of the rows), on every row of the
  ten scenes; then K's constants, b1, b2, c1, c2, a1, a2 and del (starting at 1) by probe 12's fit on the bits.

Usage (PYTHONPATH src): python e084_error_cross_probe.py cap_gb cache out.json [scenes [steps factor]]
       python e084_error_cross_probe.py summary out.json [probe 12's report.json]
"""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
sys.path.insert(0, "/workspace/3DGS-Compression/scripts/analysis/hand_probes/ops")
from give_way import GiveWay  # noqa: E402

_spec = importlib.util.spec_from_file_location("p12", "/workspace/3DGS-Compression/scripts/analysis/hand_probes/E084/e084_error_range_probe.py")
P12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P12)
P = P12.P

OWN = "e084_cross"
SETS = ("own", "group", "all", "self", "all+self")
N16 = P12.RANGES.index("n16")
RIDGE = 1e-3


def errors16(d: dict, device) -> dict:
    """Per row with a memory: its own clamp(z), and over its 16 nearest rows D, the log of the mean z^2 and its mean over the
    channels, for every live channel."""
    has = d["valid"].nonzero()[:, 0]
    X, MU, LS = (d[k].to(device) for k in ("X", "MU", "LS"))
    Z = (X.float() - MU) * torch.exp(-LS)
    near = d["near"][has].long().to(device)
    mu_p, ls_p = P.moments(*(d[k][has].to(device) for k in ("m", "ls", "lw")))
    zp = ((d["x"][has].to(device) - mu_p) * torch.exp(-ls_p)).clamp(-3, 3)
    D, E = [], []
    for i in range(0, len(has), 2048):
        z = Z[near[i: i + 2048]]
        D.append(z.clamp(-3, 3).mean(1))
        E.append((z ** 2).clamp(max=36).mean(1))
    D, E = torch.cat(D), torch.cat(E)
    return {"z": zp, "D": D, "L": torch.log((E + 0.05) / 1.05), "Lall": torch.log((E.mean(-1) + 0.05) / 1.05)}


def ridge(F: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    F, T = F.double(), T.double()
    return torch.linalg.solve(F.T @ F + RIDGE * len(F) * torch.eye(F.shape[1], device=F.device, dtype=torch.float64), F.T @ T)


def inputs(e: dict, which: str, cols: list, before: list, c: int) -> torch.Tensor:
    """The regressors of channel `cols[c]` (`self`, own D_c first) or of the whole group."""
    if which == "group":
        return e["D"][:, cols]
    if which == "all":
        return e["D"]
    if which == "self":
        return torch.cat([e["D"][:, cols[c]][:, None], e["z"][:, before]], -1)
    return torch.cat([e["D"], e["z"][:, before]], -1)


def linear(train: list, test: dict, which: str, cols: list, before: list) -> dict:
    """{scene: S [n, c_j]} for the training and the test scenes, of maps fitted on the training scenes; and their R^2 there."""
    every = {**{i: e for i, e in enumerate(train)}, **test}
    if which == "self":
        maps = [ridge(torch.cat([inputs(e, which, cols, before, c) for e in train]), torch.cat([e["z"][:, cols[c]] for e in train])[:, None])
                for c in range(len(cols))]
        return {k: torch.cat([inputs(e, which, cols, before, c).double() @ b for c, b in enumerate(maps)], -1).float() for k, e in every.items()}
    b = ridge(torch.cat([inputs(e, which, cols, before, 0) for e in train]), torch.cat([e["z"][:, cols] for e in train]))
    return {k: (inputs(e, which, cols, before, 0).double() @ b).float() for k, e in every.items()}


def rows_of(d: dict, e: dict, S: torch.Tensor, j: int, cols: list, device, every: int = 1) -> dict:
    """Probe 12's row dictionary with S in the place of D of the range n16."""
    out = P.load_rows(d, j, cols, "M", device, every)
    n, c = out["x"].shape
    D, L, Lall = torch.zeros(n, len(P12.RANGES), c, device=device), torch.zeros(n, len(P12.RANGES), c, device=device), torch.zeros(n, len(P12.RANGES), device=device)
    D[:, N16], L[:, N16], Lall[:, N16] = S[::every], e["L"][::every][:, cols], e["Lall"][::every]
    return {**out, "D": D, "L": L, "Lall": Lall}


def run(cap_gb: float, cache: Path, out_path: str, scenes: int, factor: float) -> None:
    from gsclab.fcgs_dict import STREAMS, channel_groups
    from gsclab.fcgs_train import scene_id
    from gsclab.probes.fcgs_self_memory_room import dev_scenes

    P.cap(cap_gb)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ids = [scene_id(p)[:12] for p in dev_scenes(20)[:scenes]]
    half = len(ids) // 2
    folds = [ids[:half], ids[half:]]
    kept = Path(out_path + ".groups")
    kept.mkdir(exist_ok=True)
    way, t0 = GiveWay(OWN), time.time()
    result = {"ids": ids, "streams": {}, "r2": {}}
    for s in STREAMS:
        groups, live = channel_groups(s), P.live_channels(s)
        files = [kept / f"{s}_{j}.json" for j in range(len(groups))]
        if not all(f.exists() for f in files):
            stores = {sid: torch.load(cache / f"{sid}_{s}.pt", weights_only=False) for sid in ids}
            errs = {sid: errors16(d, device) for sid, d in stores.items()}
        for j, members in enumerate(groups):
            if files[j].exists():
                continue
            way.check()
            cols = [c for c, ch in enumerate(live) if ch in members]
            before = [c for c, ch in enumerate(live) if any(ch in m for m in groups[:j])]
            sets = [w for w in SETS if before or "self" not in w]
            chunk = max(1, (1 << 22) // (P.K * len(cols)))
            out = {"bits": {}, "fm": {}, "rows": {}, "r2": {}}
            for sid, d in stores.items():
                b = -torch.log2(P.fm_mass(d["x"][:, cols], d["m"][:, cols], d["ls"][:, cols], d["lw"][:, cols]).clamp_min(1e-9))
                out["fm"][sid] = torch.zeros(4, dtype=torch.float64).index_add_(0, d["stage"].long(), b.double().sum(-1)).tolist()
                out["rows"][sid] = [d["part_rows"], int(d["x"].shape[0])]
            for k in range(2):
                t1 = time.time()
                S = {"own": {sid: errs[sid]["D"][:, cols] for sid in ids}}
                for which in sets[1:]:
                    got = linear([errs[sid] for sid in folds[k]], {sid: errs[sid] for sid in folds[1 - k]}, which, cols, before)
                    S[which] = {**{sid: got[i] for i, sid in enumerate(folds[k])}, **{sid: got[sid] for sid in folds[1 - k]}}
                    t = torch.cat([errs[sid]["z"][:, cols] for sid in folds[1 - k]])
                    p = torch.cat([S[which][sid] for sid in folds[1 - k]])
                    out["r2"].setdefault(which, []).append((1 - ((t - p) ** 2).sum(0) / (t ** 2).sum(0)).tolist())
                start = None
                for which in sets:
                    parts = [rows_of(stores[sid], errs[sid], S[which][sid], j, cols, device, P.EVERY) for sid in folds[k]]
                    d = {key: torch.cat([q[key] for q in parts]) for key in parts[0]}
                    if start is None:
                        start = P12.fit(d, "K", {}, max(2, round(60 * factor)), chunk)[0]
                    one = torch.ones(len(cols), device=device)
                    pr, _ = P12.fit(d, "F:n16", {**start, "del@n16": one if which != "own" else 0 * one}, max(2, round(P12.STEPS * factor)), chunk)
                    del d, parts
                    for sid in folds[1 - k]:
                        e = rows_of(stores[sid], errs[sid], S[which][sid], j, cols, device)
                        with torch.no_grad():
                            for name, form, numbers in ((which, "F:n16", pr), *((("K", "K", start),) if which == "own" else ())):
                                b = torch.cat([P12.form_bits(q, form, numbers).double().sum(-1) for q in P12.pieces(e, chunk)])
                                out["bits"].setdefault(name, {})[sid] = torch.zeros(4, dtype=torch.float64, device=device).index_add_(0, e["stage"], b).tolist()
                        del e
                print(f"[probe 13] {s} group {j} fold {k}: {time.time() - t1:.1f} s", flush=True)
            for which in SETS:                                          # geo and the first groups: no earlier group
                out["bits"].setdefault(which, out["bits"][{"self": "own", "all+self": "all"}.get(which, which)])
            files[j].with_suffix(".tmp").write_text(json.dumps(out))
            files[j].with_suffix(".tmp").replace(files[j])
        rs = [json.loads(f.read_text()) for f in files]
        result["r2"][s] = [r["r2"] for r in rs]
        result["streams"][s] = {sid: {"part_rows": rs[0]["rows"][sid][0], "rows": rs[0]["rows"][sid][1],
                                      "fm": [sum(r["fm"][sid][t] for r in rs) for t in range(4)],
                                      **{f: [sum(r["fm"][sid][0] for r in rs)] + [sum(r["bits"][f][sid][t] for r in rs) for t in (1, 2, 3)]
                                         for f in rs[0]["bits"]}} for sid in ids}
        print(f"[probe 13] {s} done; {time.time() - t0:.0f} s", flush=True)
    result["seconds"] = round(time.time() - t0)
    json.dump(result, open(out_path, "w"))


def summary(path: str, other: str | None) -> None:
    r = json.load(open(path))
    ids, streams = r["ids"], list(r["streams"])

    def bits(sid, form, ss=None, rep=r):
        return sum(sum(rep["streams"][s][sid][form]) * rep["streams"][s][sid]["part_rows"] / rep["streams"][s][sid]["rows"] for s in (ss or streams))

    def points(a, b, ss=None):
        return [100 * (bits(i, b, ss) - bits(i, a, ss)) / bits(i, "fm", ss) for i in ids]

    def ms(v):
        m = sum(v) / len(v)
        return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)), sum(x > 0 for x in v)

    if other:
        e = json.load(open(other))
        for a, b in (("fm", "fm"), ("K", "K"), ("own", "F:n16")):
            d = [100 * (bits(i, a) - bits(i, b, rep=e)) / bits(i, "fm") for i in ids]
            print(f"check: {a} against probe 12's {b}: {ms(d)[0]:+.4f} points (largest {max(abs(x) for x in d):.4f})")
    print("points of FM's bits (mean +- SE over scenes; scenes with fewer bits)")
    print("  " + "".ljust(16) + "".join(n.rjust(26) for n in ("main", *streams)))
    for a, b in (("own", "K"), ("group", "own"), ("all", "own"), ("self", "own"), ("all+self", "own")):
        print("  " + f"{a} vs {b}".ljust(16) + "".join("{:+.3f} +- {:.3f} ({}/{})".format(*ms(points(a, b, ss)), len(ids)).rjust(26)
                                                       for ss in (None, *((s,) for s in streams))))
    print("R^2 of the row's own clamp(z), held-out scenes, mean over the channels and folds")
    for s in streams:
        for j, g in enumerate(r["r2"][s]):
            print(f"  {s} group {j}: " + ", ".join(f"{k} {sum(sum(x) / len(x) for x in v) / len(v):.4f}" for k, v in g.items()))
    print("fixed readings")
    for name, label in (("all", "(d) every channel's errors at the neighbours"), ("self", "(e) the row's own errors at its earlier channel groups")):
        m, se, k = ms(points(name, "own"))
        ok = m >= 0.1 and m > 2 * se and k >= 0.9 * len(ids)
        print(f"  {label}: {'read them (>= 0.1 points, > 2 SE, >= 18/20)' if ok else 'not read (< 0.1 points or not clear)'}")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        run(float(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 20,
            float(sys.argv[5]) if len(sys.argv) > 5 else 1.0)
