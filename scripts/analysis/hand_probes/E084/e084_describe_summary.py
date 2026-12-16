"""Tables of e084_describe_probe.py's output (descriptive): per stream and stage, and per part index.
    python e084_describe_summary.py probe.json"""
import json
import sys
from collections import defaultdict

r = json.load(open(sys.argv[1]))
STREAMS = ("fea", "feq", "geo")
KEYS = ("mass", "eff", "wmax", "eq_near", "eq_top", "eq_any")
NZ = ("nz", "eq_near_nz", "eq_top_nz", "eq_any_nz")
print("run", r["run"], "| worst relative difference from results.json:", r.get("check_worst_relative"),
      "| seconds", r.get("seconds"))

stage = defaultdict(lambda: defaultdict(float))
by_part = defaultdict(lambda: defaultdict(float))
for sid, parts in r["scenes"].items():
    for k, p in enumerate(parts):
        kk = min(k, 3)
        for s in STREAMS:
            for g, st in enumerate(p[s]):
                a = stage[(s, g)]
                for key in ("rows", "memory_rows", "ideal", "fm", *KEYS, *NZ):
                    a[key] += st[key]
                b = by_part[(s, kk)]
                for key in ("rows", "ideal", "fm"):
                    b[key] += st[key]
                t = by_part[("all", kk)]
                for key in ("ideal", "fm"):
                    t[key] += st[key]
            by_part[("gauss", kk)]["n"] += 0
        by_part[("gauss", kk)]["n"] += p["gaussians"]
        by_part[("gauss", kk)]["parts"] += 1

fm_total = sum(v["fm"] for (s, g), v in stage.items())
print("\nper stream and stage (all dev parts): rows | share of FM bits | saving | over rows with memory: "
      "memory mass, exp(H), max weight, = nearest, = one of 16, = one of 64")
for s in STREAMS:
    for g in range(4):
        a = stage[(s, g)]
        m = max(a["memory_rows"], 1)
        print(f"{s} stage {g}: {int(a['rows']):>10,} | {100 * a['fm'] / fm_total:5.2f}% | "
              f"{100 * (1 - a['ideal'] / a['fm']):6.3f}% | " +
              " ".join(f"{a[k] / m:.4f}" for k in KEYS) +
              (f" | not 0: {a['nz'] / (m * 1.0):.2f} per row; = nearest {a['eq_near_nz'] / max(a['nz'], 1):.4f}, "
               f"= one of 16 {a['eq_top_nz'] / max(a['nz'], 1):.4f}, = one of 64 {a['eq_any_nz'] / max(a['nz'], 1):.4f}"
               if a.get("nz") else ""))
    t = {k: sum(stage[(s, g)][k] for g in range(4)) for k in ("ideal", "fm")}
    print(f"{s} all: saving {100 * (1 - t['ideal'] / t['fm']):.3f}%")
print("\nper part index (3 = parts 3 and later): parts, Gaussians, saving per stream and all")
for kk in range(4):
    if ("all", kk) not in by_part:
        continue
    g = by_part[("gauss", kk)]
    print(f"part {kk}: {int(g['parts'])} parts, {int(g['n']):,} G | " +
          " ".join(f"{s} {100 * (1 - by_part[(s, kk)]['ideal'] / by_part[(s, kk)]['fm']):.3f}%" for s in STREAMS) +
          f" | all {100 * (1 - by_part[('all', kk)]['ideal'] / by_part[('all', kk)]['fm']):.3f}%")
print("\nmemory logit and width (steps), sampled rows with memory: mean, quantiles 10/50/90/99, max")
for s, d in r.get("samples", {}).items():
    print(f"{s}: {d['values']:,} values | logit mean {d['logit_mean']:.2f} q {[round(x, 2) for x in d['logit_q']]} "
          f"max {d['logit_max']:.1f} | width q {[round(x, 3) for x in d['width_q']]}")
