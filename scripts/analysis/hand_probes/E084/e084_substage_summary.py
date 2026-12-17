"""Summarise E084's probe 3 (memory inside a stage; descriptive): per stream and variant, the ideal bits' saving
against FM and against M over every part of the dev scenes in the JSON, by stage; per-scene sign counts against M;
memory rows per variant.

    python e084_substage_summary.py e084_substage_probe_M_seed0.json
"""
import json
import math
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
V = d["variants"]
S = ("fea", "feq", "geo")
tot = {s: defaultdict(float) for s in S}
stage = {s: defaultdict(lambda: defaultdict(float)) for s in S}
per_scene = defaultdict(dict)
rows = defaultdict(float)
nparts = 0
for sid, parts in d["scenes"].items():
    sc = defaultdict(float)
    for p in parts:
        nparts += 1
        for s in S:
            for k, st in enumerate(p[s]):
                for key in ["fm", "rows"] + V + [f"rows_{v}" for v in V]:
                    tot[s][key] += st[key]
                    stage[s][k][key] += st[key]
                for v in ["fm"] + V:
                    sc[v] += st[v]
    for v in V:
        per_scene[v][sid] = 100 * (sc["M"] - sc[v]) / sc["M"] if "M" in V else float("nan")
print(f"scenes {len(d['scenes'])}, parts {nparts}; check vs E084's evaluation {d.get('check_worst_relative')}")
allfm = sum(tot[s]["fm"] for s in S)
for s in S:
    fm = tot[s]["fm"]
    print(f"\n{s} ({100 * fm / allfm:.1f} % of FM bits, {tot[s]['rows']:.0f} rows)")
    for v in V:
        line = f"  {v:3s} vs FM {100 * (fm - tot[s][v]) / fm:+.3f} %"
        if "M" in V and v != "M":
            line += f"   vs M {100 * (tot[s]['M'] - tot[s][v]) / tot[s]['M']:+.3f} %"
        line += f"   memory rows {tot[s][f'rows_{v}'] / tot[s]['rows']:.3f}   by stage vs FM: " + " ".join(
            f"g{k} {100 * (stage[s][k]['fm'] - stage[s][k][v]) / max(stage[s][k]['fm'], 1):+.2f}" for k in sorted(stage[s]))
        print(line)
allm = sum(tot[s]["M"] for s in S) if "M" in V else None
for v in V:
    t = sum(tot[s][v] for s in S)
    line = f"\nall streams {v}: vs FM {100 * (allfm - t) / allfm:+.3f} %"
    if allm and v != "M":
        vals = list(per_scene[v].values())
        n = len(vals)
        m = sum(vals) / n
        se = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1) / n) if n > 1 else float("nan")
        line += f", vs M {100 * (allm - t) / allm:+.3f} % (per scene {m:+.3f} +- {se:.3f}, {sum(x > 0 for x in vals)}/{n})"
    print(line, end="")
print()
