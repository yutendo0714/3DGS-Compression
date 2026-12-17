"""E084 probe 3, more descriptive numbers: per scene min/max of S2/S4 vs M; part 0 vs later parts; how much of the
reduction (M - S) comes from each stage; per stream and stage the share of FM bits.

    python e084_substage_detail.py e084_substage_probe_M_seed0.json
"""
import json
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
S = ("fea", "feq", "geo")
V = ("S2", "S4")
sc = defaultdict(lambda: defaultdict(float))
pos = defaultdict(lambda: defaultdict(float))
stg = defaultdict(lambda: defaultdict(float))
fm_stage = defaultdict(float)
for sid, parts in d["scenes"].items():
    for k, p in enumerate(parts):
        where = "part0" if k == 0 else "parts1+"
        for s in S:
            for g, st in enumerate(p[s]):
                fm_stage[g] += st["fm"]
                for v in ("M",) + V:
                    sc[sid][v] += st[v]
                    pos[where][v] += st[v]
                    stg[g][v] += st[v]
for v in V:
    vals = sorted(100 * (x["M"] - x[v]) / x["M"] for x in sc.values())
    print(f"{v} vs M per scene: min {vals[0]:+.3f} max {vals[-1]:+.3f} median {vals[len(vals) // 2]:+.3f}")
    for w in ("part0", "parts1+"):
        x = pos[w]
        print(f"  {w}: {100 * (x['M'] - x[v]) / x['M']:+.3f} %")
    tot = sum(stg[g]["M"] - stg[g][v] for g in stg)
    print("  share of the reduction by stage: " + " ".join(
        f"g{g} {100 * (stg[g]['M'] - stg[g][v]) / tot:.1f} %" for g in sorted(stg)))
allfm = sum(fm_stage.values())
print("FM bits by stage: " + " ".join(f"g{g} {100 * fm_stage[g] / allfm:.1f} %" for g in sorted(fm_stage)))
print("parts: part0 FM share", f"{100 * sum(pos['part0'][v] for v in ['M']) / (pos['part0']['M'] + pos['parts1+']['M']):.1f} % of M bits")
