"""Summarise E084's posterior probe 2 (descriptive): per stream and variant, the ideal bits' saving against M and FM
over every part of the dev scenes in the JSON; by stage; per-scene sign counts against M; the colour-copy counts of
geo; and the form the next note's rule (E084's note, 12-17 03:25, fixed before this probe ran) picks: feq the fewer
bits of C0.5s4 and F0.5s4, geo the fewest of C0.5s2, F0.5s2 and XF6s2 (fea stays M).

    python e084_posterior2_summary.py e084_posterior2_probe_M_seed0.json
"""
import json
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
S = ("fea", "feq", "geo")
V = [v for v in next(iter(d["scenes"].values()))[0]["fea"][0] if v not in
     ("rows", "memory_rows", "fm", "M_check", "share_M", "share_F0.5", "cells", "mismatch") and not v.startswith("xc_")]
tot = {s: defaultdict(float) for s in S}
stage = {s: defaultdict(lambda: defaultdict(float)) for s in S}
better = {s: defaultdict(int) for s in S}
xc = defaultdict(float)
nparts = 0
for sid, parts in d["scenes"].items():
    sc = {s: defaultdict(float) for s in S}
    for p in parts:
        nparts += 1
        for s in S:
            for k, st in enumerate(p[s]):
                for key in ["fm", "M_check", "share_M", "share_F0.5", "cells", "mismatch", "memory_rows"] + V:
                    tot[s][key] += st[key]
                    sc[s][key] += st[key]
                for key in V + ["fm"]:
                    stage[s][k][key] += st[key]
                if s == "geo":
                    for key in st:
                        if key.startswith("xc_"):
                            xc[key] += st[key]
                    xc["memory_rows"] += st["memory_rows"]
    for s in S:
        for v in V:
            better[s][v] += sc[s][v] < sc[s]["M"]
n = len(d["scenes"])
allfm = sum(tot[s]["fm"] for s in S)
allm = sum(tot[s]["M"] for s in S)
print(f"scenes {n}, parts {nparts}; mismatches {sum(tot[s]['mismatch'] for s in S):.0f}; "
      f"M vs M_check {max(abs(tot[s]['M'] - tot[s]['M_check']) / tot[s]['M_check'] for s in S):.1e}")
for s in S:
    fm, m = tot[s]["fm"], tot[s]["M"]
    print(f"\n{s} ({100 * fm / allfm:.1f} % of FM bits; M saves {100 * (fm - m) / fm:.3f} % of FM): "
          f"share M {tot[s]['share_M'] / tot[s]['cells']:.3f}, F0.5 {tot[s]['share_F0.5'] / tot[s]['cells']:.3f}")
    for v in V:
        if v == "M":
            continue
        print(f"  {v:7s} vs M {100 * (m - tot[s][v]) / m:+.3f} % ({better[s][v]}/{n} scenes)   "
              f"vs FM {100 * (fm - tot[s][v]) / fm:+.3f} %   "
              + " ".join(f"g{k} {100 * (stage[s][k]['M'] - stage[s][k][v]) / max(stage[s][k]['M'], 1):+.2f}"
                         for k in sorted(stage[s]) if k > 0))
if xc["memory_rows"]:
    r = xc["memory_rows"]
    print(f"\ngeo colour copies over {r:.0f} memory rows: any of 64 {xc['xc_rows'] / r:.3f}, in the head's 16 "
          f"{xc['xc_top'] / r:.3f}, with equal geo symbols {xc['xc_geo_equal'] / r:.3f}; those rows' bits: FM "
          f"{xc['xc_bits_fm']:.0f}, M {xc['xc_bits_M']:.0f} ({100 * (xc['xc_bits_fm'] - xc['xc_bits_M']) / xc['xc_bits_fm']:+.2f} %), "
          f"XF6 {xc['xc_bits_XF6']:.0f} ({100 * (xc['xc_bits_M'] - xc['xc_bits_XF6']) / xc['xc_bits_M']:+.2f} % vs M); "
          f"their share of geo's M bits {100 * xc['xc_bits_M'] / tot['geo']['M']:.2f} %")
pick = {"fea": "M", "feq": min(("C0.5s4", "F0.5s4"), key=lambda v: tot["feq"][v]),
        "geo": min(("C0.5s2", "F0.5s2", "XF6s2"), key=lambda v: tot["geo"][v])}
chosen = sum(tot[s][pick[s]] for s in S)
print(f"\nthe rule's pick: {pick}; all streams vs M {100 * (allm - chosen) / allm:+.3f} %, vs FM "
      f"{100 * (allfm - chosen) / allfm:+.3f} % (M vs FM {100 * (allfm - allm) / allfm:+.3f} %)")
best = {s: min(V, key=lambda v: tot[s][v]) for s in S}
print(f"the best per stream (any variant): {best}; vs M "
      f"{100 * (allm - sum(tot[s][best[s]] for s in S)) / allm:+.3f} %")
