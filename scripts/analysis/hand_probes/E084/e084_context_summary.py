"""Summarise E084's probe 6 (candidates by FM's representation within the scene's own window, against the 3D
neighbours; geo; descriptive). Over every part of the dev scenes in the JSON, stages 1-3: each reader's best grid
point (lam, h) on the total and its saving against FM (overall, by stage, parts 0 and 1+, per scene with the same grid
point); paired per-scene differences between readers; near-copy and channel-match rates; Y16's overlap with M's 64
spatial candidates; YB16's share from the bank; both projections' records.

    python e084_context_summary.py e084_context_probe_M_seed0.json
"""
import json
import statistics
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
readers = d["readers"]
bases = [b for b in ("raw", "rob") if any(r.endswith("_" + b) for r in readers)]
tot = defaultdict(float)
by_stage = defaultdict(lambda: defaultdict(float))
by_scene = defaultdict(lambda: defaultdict(float))
by_part = {"part 0": defaultdict(float), "parts 1+": defaultdict(float)}
for sid, parts in d["scenes"].items():
    for i, p in enumerate(parts):
        for g, rec in p.items():
            for k, v in rec.items():
                tot[k] += v
                by_stage[g][k] += v
                by_scene[sid][k] += v
                by_part["part 0" if i == 0 else "parts 1+"][k] += v


def saving(r, k):
    return 100 * (r["fm"] - r[k]) / r["fm"]


def mean_se(xs):
    return statistics.mean(xs), (statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan"))


best = {rd: min((k for k in tot if k.startswith(rd + "_l")), key=lambda k: tot[k]) for rd in readers}
n_parts = sum(len(p) for p in d["scenes"].values())
print(f"dev scenes {len(d['scenes'])}, parts {n_parts}, rows {tot['rows']:.0f} (stages 1-3); rows without M's "
      f"candidates {tot['no_memory'] / tot['rows']:.5f}; check vs probe 4 {d.get('check_vs_probe4')}")
r = d["bases"]
print(f"projection sample: {r['keys']} keys, median norm {r['median_norm']:.4g}, largest {r['largest_norm']:.4g}, "
      f"outliers {r['outliers']} ({r['outliers'] / r['keys']:.4%})")
for b in bases:
    x = r[b]
    print(f"  {b}: mean's norm {x['mean_norm']:.4g}, live directions {x['live']}, top 1 / 8 / 64 hold "
          f"{x['share']['1']:.4f} / {x['share']['8']:.4f} / {x['share']['64']:.6f}")
print(f"\nM vs FM {saving(tot, 'M'):+.3f} %")
print("reader       best point     all       " + "  ".join(f"stage {g}" for g in sorted(by_stage))
      + "   part 0   parts 1+   per scene (same point)")
for rd in readers:
    k = best[rd]
    sav = [saving(s, k) for s in by_scene.values()]
    m, se = mean_se(sav)
    print(f"{rd:12s} {k[len(rd) + 1:]:13s} {saving(tot, k):+.3f} %  "
          + "  ".join(f"{saving(by_stage[g], k):+.3f}" for g in sorted(by_stage))
          + f"   {saving(by_part['part 0'], k):+.3f}   {saving(by_part['parts 1+'], k):+.3f}   "
          f"{m:+.3f} +- {se:.3f} ({sum(s > 0 for s in sav)}/{len(sav)} below FM)")
print("\npaired per-scene differences (bits saved against FM, each reader at its own best point):")
pairs = [("S16u", f"S16c_{b}") for b in bases]
for b in bases:
    pairs += [(f"Y16c_{b}", f"S16c_{b}"), (f"U16c_{b}", f"S16c_{b}"), (f"U16c_{b}", "S16u"),
              (f"YB16c_{b}", f"Y16c_{b}")]
if len(bases) == 2:
    pairs += [(f"{s}c_rob", f"{s}c_raw") for s in ("S16", "Y16", "U16", "YB16")]
for a, c in pairs:
    diff = [saving(s, best[a]) - saving(s, best[c]) for s in by_scene.values()]
    m, se = mean_se(diff)
    print(f"  {a:10s} - {c:10s}: total {saving(tot, best[a]) - saving(tot, best[c]):+.3f} points; per scene "
          f"{m:+.3f} +- {se:.3f} ({sum(x > 0 for x in diff)}/{len(diff)} > 0)")
print("\nrows with a near copy (8 symbols within one step) / channels with an equal candidate:")
print(f"  S16 {tot['near_S16'] / tot['rows']:.5f} / {tot['chan_S16'] / tot['rows']:.4f}")
for b in bases:
    print(f"  Y16_{b} {tot[f'near_Y16_{b}'] / tot['rows']:.5f} / {tot[f'chan_Y16_{b}'] / tot['rows']:.4f}; YB16_{b} "
          f"{tot[f'near_YB16_{b}'] / tot['rows']:.5f} / {tot[f'chan_YB16_{b}'] / tot['rows']:.4f}; Y16 in M's 64 "
          f"{tot[f'y16_in_m64_{b}'] / tot['rows']:.4f}; YB16 from the bank (parts 1+) "
          f"{by_part['parts 1+'][f'yb16_bank_{b}'] / max(by_part['parts 1+']['rows'], 1):.4f}")
