"""E084 hand probe 12, addition (descriptive), 2026-12-25: is the farthest range (the mean over the 256 nearest rows) needed, or
do ranges up to the 64 nearest hold it? The search for 256 neighbours takes three times that for 64 (0.45 against 0.14 s for
8,192 rows of a million on this machine's four threads), in the decoder too.

On probe 12's rows, cache, base M, folds and fit, two forms between its F:M and F:multi:
  F:3   the ranges M, n16 and n64 (each its own b1, c1, a1, del; b2, c2, a2 for n16);
  F:4   ... and n256.

Usage (PYTHONPATH src): python e084_error_far_probe.py cap_gb cache near_cache out.json
       python e084_error_far_probe.py summary out.json probe12.json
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
OWN = "e084_far"


def ranges(names: tuple) -> tuple:
    return P12.KON + tuple(f"{k}@{r}" for r in names for k in ("b1", "c1", "a1", "del")) + ("b2@n16", "c2@n16", "a2@n16")


P12.NAMES["F:3"], P12.NAMES["F:4"] = ranges(("M", "n16", "n64")), ranges(("M", "n16", "n64", "n256"))


def run(cap_gb: float, cache: Path, near_cache: Path, out_path: str) -> None:
    from gsclab.fcgs_dict import STREAMS, channel_groups
    from gsclab.fcgs_train import scene_id
    from gsclab.probes.fcgs_self_memory_room import dev_scenes

    P.cap(cap_gb)
    device = "cuda"
    ids = [scene_id(p)[:12] for p in dev_scenes(20)]
    folds = [ids[:10], ids[10:]]
    kept = Path(out_path + ".groups")
    kept.mkdir(exist_ok=True)
    way, t0 = GiveWay(OWN), time.time()
    for s in STREAMS:
        groups, live, stores = channel_groups(s), P.live_channels(s), None
        for j, members in enumerate(groups):
            f = kept / f"{s}_{j}.json"
            if f.exists():
                continue
            way.check()
            if stores is None:
                stores = {}
                for sid in ids:
                    d = torch.load(cache / f"{sid}_{s}.pt", weights_only=False)
                    near = torch.load(near_cache / f"{sid}.pt", weights_only=False)[s]
                    stores[sid] = (d, near, P12.errors_by_range(d, near, device))
            cols = [c for c, ch in enumerate(live) if ch in members]
            chunk = max(1, (1 << 22) // (P.K * len(cols)))
            out = {}
            for k in range(2):
                t1 = time.time()
                parts = [P12.load_rows12(*stores[sid], j, cols, device, P.EVERY) for sid in folds[k]]
                d = {key: torch.cat([q[key] for q in parts]) for key in parts[0]}
                del parts
                go = P12.fit(d, "K", {}, 60, chunk)[0]
                near_m = {**go, **P12.fit(d, "F:M", go, P12.STEPS, chunk)[0]}
                fitted = {form: P12.fit_from(d, form, [go, near_m], P12.STEPS, chunk)[0] for form in ("F:3", "F:4", "F:multi")}
                del d
                for sid in folds[1 - k]:
                    e = P12.load_rows12(*stores[sid], j, cols, device)
                    for form, pr in fitted.items():
                        with torch.no_grad():
                            out.setdefault(form, {})[sid] = sum(P12.form_bits(q, form, pr).double().sum().item() for q in P12.pieces(e, chunk))
                    del e
                print(f"[probe 12, far] {s} group {j} fold {k}: {time.time() - t1:.1f} s", flush=True)
            f.write_text(json.dumps(out))
        del stores
    res = {s: [json.loads((kept / f"{s}_{j}.json").read_text()) for j in range(len(channel_groups(s)))] for s in STREAMS}
    json.dump({"ids": ids, "bits": {s: {form: {sid: sum(r[form][sid] for r in rs) for sid in ids} for form in rs[0]} for s, rs in res.items()},
               "seconds": round(time.time() - t0)}, open(out_path, "w"))


def summary(path: str, other: str) -> None:
    r, e = json.load(open(path)), json.load(open(other))
    ids, streams = r["ids"], list(e["streams"])

    def past0(sid, form, s):                                             # probe 12's bits of the rows with a memory
        return sum(e["streams"][s][sid][form][1:])

    def points(a, b, ss):
        out = []
        for i in ids:
            w = {s: e["streams"][s][i]["part_rows"] / e["streams"][s][i]["rows"] for s in ss}
            get = lambda f, s: r["bits"][s][f][i] if f in r["bits"][s] and f != "F:multi" else past0(i, f, s)  # noqa: E731
            out.append(100 * sum(w[s] * (get(b, s) - get(a, s)) for s in ss) / sum(w[s] * sum(e["streams"][s][i]["fm"]) for s in ss))
        return out

    def ms(v):
        m = sum(v) / len(v)
        return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)), sum(x > 0 for x in v)

    d = [100 * (r["bits"][s]["F:multi"][i] - past0(i, "F:multi", s)) / sum(e["streams"][s][i]["fm"]) for s in streams for i in ids]
    print(f"check: F:multi fitted again against probe 12's, points of a stream's bits: largest {max(abs(x) for x in d):.4f}")
    print("points of FM's bits".ljust(20) + "".join(n.rjust(26) for n in ("main", *streams)))
    for a, b in (("F:3", "F:M"), ("F:4", "F:3"), ("F:multi", "F:4"), ("F:multi", "F:M")):
        print(f"{a} vs {b}".ljust(20) + "".join("{:+.3f} +- {:.3f} ({}/{})".format(*ms(points(a, b, ss)), len(ids)).rjust(26)
                                                for ss in (streams, *([s] for s in streams))))
    m, se, k = ms(points("F:4", "F:3", streams))
    print("fixed reading:", "the 256 nearest are read too" if m >= 0.05 and m > 2 * se and k >= 18 else "ranges up to the 64 nearest are enough")


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(sys.argv[2], sys.argv[3])
    else:
        run(float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
