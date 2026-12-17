"""Summarise the E084 posterior probe's JSON (descriptive): per stream and variant, bits and savings vs FM and vs M;
by stage; per scene sign counts of (variant better than M)."""
import json
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
V = ["M", "G0.5", "G1.0", "C0.5", "C1.0", "oracle"]
S = ["fea", "feq", "geo"]
tot = {s: defaultdict(float) for s in S}
stage = {s: defaultdict(lambda: defaultdict(float)) for s in S}
scene_best = defaultdict(lambda: defaultdict(int))
nparts = 0
for sid, parts in d["scenes"].items():
    sc = {s: defaultdict(float) for s in S}
    for p in parts:
        nparts += 1
        for s in S:
            for k, st in enumerate(p[s]):
                for key in ["fm"] + V:
                    tot[s][key] += st[key]
                    stage[s][k][key] += st[key]
                    sc[s][key] += st[key]
    for s in S:
        for v in V[1:]:
            scene_best[s][v] += sc[s][v] < sc[s]["M"]
print(f"scenes {len(d['scenes'])}, parts {nparts}")
allfm = sum(tot[s]["fm"] for s in S)
for s in S:
    fm = tot[s]["fm"]
    row = "  ".join(f"{v} {100 * (fm - tot[s][v]) / fm:+.3f}" for v in V)
    rowm = "  ".join(f"{v} {100 * (tot[s]['M'] - tot[s][v]) / tot[s]['M']:+.3f} ({scene_best[s][v]}/{len(d['scenes'])})"
                     for v in V[1:])
    print(f"{s} ({100 * fm / allfm:.1f} % of FM bits) vs FM: {row}")
    print(f"   vs M: {rowm}")
    for k in sorted(stage[s]):
        f = stage[s][k]["fm"]; m = stage[s][k]["M"]
        print(f"   stage {k}: vs FM " + "  ".join(f"{v} {100 * (f - stage[s][k][v]) / f:+.3f}" for v in V[:-1]))
best = {"fea": "C0.5", "feq": "C1.0", "geo": "C1.0"}
for name, pick in (("all C1.0", {s: "C1.0" for s in S}), ("all C0.5", {s: "C0.5" for s in S}),
                   ("M everywhere", {s: "M" for s in S})):
    t = sum(tot[s][pick[s]] for s in S)
    print(f"{name}: vs FM {100 * (allfm - t) / allfm:+.3f} %, vs M {100 * (sum(tot[s]['M'] for s in S) - t) / sum(tot[s]['M'] for s in S):+.3f} %")
