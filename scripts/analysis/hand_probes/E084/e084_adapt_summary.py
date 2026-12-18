"""Summarise E084's probe 7 (the decoder retrains the output layers of FM's fourth component on the rows it has
decoded; descriptive): each variant's saving against its own reference (FMa_* against FM, Ma_* against M), over all
streams and per stream, per stage, part 0 and parts 1+, and per scene (mean +- SE, scenes below the reference, range);
M against FM for the same rows; the checks.

    python e084_adapt_summary.py e084_adapt_M_seed0.json
"""
import json
import statistics
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
names = d["variants"]
streams = ("fea", "feq", "geo")


def ref_of(n: str) -> str:
    return "fm" if n.startswith("FMa") else "M"


def sav(t: dict, n: str) -> float:
    r = ref_of(n)
    return 100 * (t[r] - t[n]) / t[r]


tot = defaultdict(float)
by_stream = {s: defaultdict(float) for s in streams}
by_stage = defaultdict(lambda: defaultdict(float))
by_part = {"part 0": defaultdict(float), "parts 1+": defaultdict(float)}
by_scene = defaultdict(lambda: defaultdict(float))
by_scene_stream = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
n_parts = 0
for sid, parts in d["scenes"].items():
    for k, rec in enumerate(parts):
        n_parts += 1
        for s, st in rec.items():
            for g, v in st.items():
                for key, x in v.items():
                    tot[key] += x
                    by_stream[s][key] += x
                    by_stage[g][key] += x
                    by_part["part 0" if k == 0 else "parts 1+"][key] += x
                    by_scene[sid][key] += x
                    by_scene_stream[sid][s][key] += x
print(f"{len(d['scenes'])} scenes, {n_parts} parts, rows {tot['rows']:.0f}; {d.get('seconds', '?')} s")
print("check against E084's evaluation (worst relative difference per scene): "
      + ", ".join(f"{sid[:8]} {v:.1e}" for sid, v in d.get("check_vs_e084", {}).items()))
print("the copies' start against FM's fourth (largest difference): "
      + ", ".join(f"{sid[:8]} " + "/".join(f"{v:.0e}" for v in c.values()) for sid, c in d["start_check"].items()))
print("numbers adapted: " + "; ".join(f"{s} " + ", ".join(f"{f} {n:,}" for f, n in v.items())
                                     for s, v in d["numbers"].items()))
print(f"M vs FM {100 * (tot['fm'] - tot['M']) / tot['fm']:+.3f} %  (" + ", ".join(
    f"{s} {100 * (by_stream[s]['fm'] - by_stream[s]['M']) / by_stream[s]['fm']:+.3f} %" for s in streams) + ")")
print()
print("variant         all       " + "  ".join(f"{s:>8}" for s in streams) + "   " + "  ".join(
    f"stage{g}" for g in sorted(by_stage)) + "    part0  parts1+   per scene (mean +- SE, below, range)")
for n in names:
    sc = [sav(by_scene[sid], n) for sid in by_scene]
    se = statistics.stdev(sc) / len(sc) ** 0.5 if len(sc) > 1 else float("nan")
    print(f"{n:<14} {sav(tot, n):+7.3f}   " + "  ".join(f"{sav(by_stream[s], n):+8.3f}" for s in streams) + "   "
          + "  ".join(f"{sav(by_stage[g], n):+6.3f}" for g in sorted(by_stage)) + "  "
          + f"{sav(by_part['part 0'], n):+7.3f}  "
          + (f"{sav(by_part['parts 1+'], n):+7.3f}" if by_part["parts 1+"]["rows"] else "      -")
          + f"   {statistics.mean(sc):+.3f} +- {se:.3f} %, {sum(x > 0 for x in sc)}/{len(sc)}, "
          f"{min(sc):+.3f} .. {max(sc):+.3f}")
print()
print("per scene and stream, the best variant of each target on the total:")
for t in ("FMa", "Ma"):
    best = max((n for n in names if n.startswith(t + "_")), key=lambda n: sav(tot, n))
    for s in streams:
        sc = [sav(by_scene_stream[sid][s], best) for sid in by_scene_stream]
        se = statistics.stdev(sc) / len(sc) ** 0.5 if len(sc) > 1 else float("nan")
        print(f"  {best} {s}: {statistics.mean(sc):+.3f} +- {se:.3f} %, {sum(x > 0 for x in sc)}/{len(sc)} below, "
              f"{min(sc):+.3f} .. {max(sc):+.3f}")
# M with the best Ma variant against FM: the memory and the adaptation together
best_m = max((n for n in names if n.startswith("Ma_")), key=lambda n: sav(tot, n))
best_f = max((n for n in names if n.startswith("FMa_")), key=lambda n: sav(tot, n))
print(f"\nagainst FM: M {100 * (tot['fm'] - tot['M']) / tot['fm']:+.3f} %, {best_f} "
      f"{100 * (tot['fm'] - tot[best_f]) / tot['fm']:+.3f} %, {best_m} {100 * (tot['fm'] - tot[best_m]) / tot['fm']:+.3f} %")
