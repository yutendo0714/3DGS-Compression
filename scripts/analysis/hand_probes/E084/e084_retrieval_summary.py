"""Summarise E084's probe 4 (cross-scene retrieval for geo; descriptive): over every part of the dev scenes in the
JSON, stages 1-3: the share of rows with an exact copy among the retrieved rows (per projection) and among their
spatial candidates; FM's, M's and each retrieval mixture's bits (saving against FM), overall, by stage and per scene;
the datastore's key statistics and both projections' records (third run's JSON: raw and rob).

    python e084_retrieval_summary.py e084_retrieval_f32_M_seed0.json
"""
import json
import statistics
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
bases = [b for b in ("raw", "rob") if f"copy_ret_{b}" in next(iter(d["scenes"].values()))[0]["1"]]
tot = defaultdict(float)
by_stage = defaultdict(lambda: defaultdict(float))
by_scene = defaultdict(lambda: defaultdict(float))
for sid, parts in d["scenes"].items():
    for p in parts:
        for g, rec in p.items():
            for k, v in rec.items():
                tot[k] += v
                by_stage[g][k] += v
                by_scene[sid][k] += v
ks = d.get("key_stats", {})
print(f"datastore {d['datastore']} rows ({d['train']} training scenes' first parts, keep {d['keep']}); left out "
      f"(non-finite keys) {d.get('left_out')}; dev scenes {len(d['scenes'])}, rows {tot['rows']:.0f}")
if ks:
    big = sum(s["big"] for s in ks.values())
    nonfin = sum(s["nonfinite"] for s in ks.values())
    print(f"keys above 65,504 in some value: {big} rows in {sum(s['big'] > 0 for s in ks.values())} of {len(ks)} "
          f"scenes; not finite: {nonfin}; largest |y| {max(s['max_abs'] for s in ks.values()):.4g}")
if "bases" in d:
    r = d["bases"]
    print(f"projection sample: {r['keys']} keys, median norm {r['median_norm']:.4g}, largest {r['largest_norm']:.4g}, "
          f"outliers {r['outliers']} ({r['outliers'] / r['keys']:.4%})")
    for b in bases:
        x = r[b]
        print(f"  {b}: mean's norm {x['mean_norm']:.4g}, live directions {x['live']}, top 1 / 8 / 64 hold "
              f"{x['share']['1']:.4f} / {x['share']['8']:.4f} / {x['share']['64']:.6f}")
print("exact copy among: " + ", ".join(f"retrieved 16 ({b}) {tot[f'copy_ret_{b}'] / tot['rows']:.5f}" for b in bases)
      + f", spatial 16 {tot['copy_spatial16'] / tot['rows']:.5f}, spatial 64 {tot['copy_spatial64'] / tot['rows']:.5f}")
fm = tot["fm"]
print(f"M vs FM {100 * (fm - tot['M']) / fm:+.3f} %")
for b in bases:
    rs = sorted((k for k in tot if k.startswith("R") and k.endswith("_" + b)), key=lambda k: tot[k])
    print(f"retrieval ({b}), best first: " + ", ".join(f"{k[:-len(b) - 1]} {100 * (fm - tot[k]) / fm:+.3f} %"
                                                      for k in rs))
for g in sorted(by_stage):
    r = by_stage[g]
    line = f"stage {g}: rows {r['rows']:.0f}; M {100 * (r['fm'] - r['M']) / r['fm']:+.3f} %"
    for b in bases:
        best = min((k for k in r if k.startswith("R") and k.endswith("_" + b)), key=lambda k: r[k])
        line += (f"; {b}: copy {r[f'copy_ret_{b}'] / r['rows']:.5f}, best {best[:-len(b) - 1]} "
                 f"{100 * (r['fm'] - r[best]) / r['fm']:+.3f} %")
    print(line)
for b in bases:
    best = min((k for k in tot if k.startswith("R") and k.endswith("_" + b)), key=lambda k: tot[k])
    sav = [100 * (r["fm"] - r[best]) / r["fm"] for r in by_scene.values()]
    se = statistics.stdev(sav) / len(sav) ** 0.5 if len(sav) > 1 else float("nan")
    print(f"per scene ({b}, {best[:-len(b) - 1]} chosen on the total): {statistics.mean(sav):+.3f} +- {se:.3f} %, "
          f"{sum(s > 0 for s in sav)}/{len(sav)} below FM, range {min(sav):+.3f} .. {max(sav):+.3f} %")
