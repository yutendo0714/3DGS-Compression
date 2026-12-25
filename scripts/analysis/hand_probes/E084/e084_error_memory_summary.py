"""E084 hand probe 11: the tables and the fixed readings (E084's note, 2026-12-25 21:28) from e084_error_memory_probe.py's
report. Streams are scaled to the part's rows (as E083's report); points are of FM's bits.

Usage: python e084_error_memory_summary.py report.json [E083's probe-1 json]
"""
import json
import math
import statistics
import sys

r = json.load(open(sys.argv[1]))
ids, streams = r["ids"], list(r["streams"])
forms = [f for f in ("FK", "FF", "G", "G.K", "G.C", "G.F", "G.CF", "G.S", "G.ALL", "M", "M.K", "M.C", "M.F", "M.CF", "M.S", "M.ALL") if f in r["streams"][streams[0]][ids[0]]]


def bits(sid, form, ss=None, stages=range(4)):
    return sum(sum(r["streams"][s][sid][form][t] for t in stages) * r["streams"][s][sid]["part_rows"] / r["streams"][s][sid]["rows"]
               for s in (ss or streams))


def ms(v):
    m = sum(v) / len(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else float("nan")
    return m, se, sum(x > 0 for x in v)


def points(a, b, ss=None, stages=range(4)):
    """How many points of FM's bits form a has fewer than form b, per scene."""
    return [100 * (bits(i, b, ss, stages) - bits(i, a, ss, stages)) / bits(i, "fm", ss, stages) for i in ids]


print("checks")
for s in streams:
    c = [r["streams"][s][i]["check"] for i in ids]
    live = [abs(sum(r["streams"][s][i]["M"]) - k["m_live"]) / k["m_live"] for i, k in zip(ids, c)]
    fm = [abs(sum(r["streams"][s][i]["fm"]) - k["fm_live"]) / k["fm_live"] for i, k in zip(ids, c)]
    print(f"  {s}: rows as E083's {all(k.get('x_equal', False) for k in c)}; FM's mass off by at most "
          f"{max(k.get('p_fm_max_diff', float('nan')) for k in c):.1e}; sums against E084's group_bits: FM {max(fm):.1e}, M {max(live):.1e}")
if len(sys.argv) > 2 and "G" in forms:
    e = json.load(open(sys.argv[2]))["streams"]
    for s in streams:
        a = [100 * (1 - sum(e[s]["scenes"][i]["held_out_by_stage"]["G"]) / sum(e[s]["scenes"][i]["base_by_stage"])) for i in ids]
        b = [100 * (1 - sum(r["streams"][s][i]["G"]) / sum(r["streams"][s][i]["fm"])) for i in ids]
        print(f"  {s}: G saves {ms(a)[0]:.3f} % in probe 1, {ms(b)[0]:.3f} % here (per scene off by at most {max(abs(x - y) for x, y in zip(a, b)):.3f})")

print("\nsaving against FM, % (mean +- SE over scenes; scenes with fewer bits)")
print("  " + "form".ljust(6) + "".join(n.rjust(26) for n in ("main", *streams)))
for f in forms:
    print("  " + f.ljust(6) + "".join("{:+.3f} +- {:.3f} ({}/{})".format(*ms(points(f, "fm", ss)), len(ids)).rjust(26)
                                    for ss in (None, *((s,) for s in streams))))

print("\npoints of FM's bits (positive: the first has fewer)")
pairs = [("FF", "FK"), ("G.K", "G"), ("G.C", "G.K"), ("G.F", "G.K"), ("G.CF", "G.K"), ("G.F", "FF"), ("G.S", "G.K"),
         ("G.ALL", "G.K"), ("M.K", "M"), ("M.C", "M.K"), ("M.F", "M.K"), ("M.CF", "M.K"), ("M.CF", "M.F"), ("M.S", "M.K"),
         ("M.ALL", "M.K"), ("M.ALL", "M.CF"), ("M.ALL", "M")]
for a, b in [ab for ab in pairs if set(ab) <= set(forms)]:
    print("  " + f"{a} vs {b}".ljust(14) + "".join("{:+.3f} +- {:.3f} ({}/{})".format(*ms(points(a, b, ss)), len(ids)).rjust(26)
                                               for ss in (None, *((s,) for s in streams))))
print("\nby stage (points of the stage's FM bits)")
for a, b in (("M", "fm"), ("M.C", "M.K"), ("M.F", "M.K"), ("M.CF", "M.K"), ("M.S", "M.K"), ("M.ALL", "M.K")):
    print("  " + f"{a} vs {b}".ljust(14) + "".join("stage {}: {:+.3f} +- {:.3f}".format(t, *ms(points(a, b, None, [t]))[:2]).rjust(30) for t in (1, 2, 3)))


def reading(a, b):
    m, se, k = ms(points(a, b))
    if m >= 0.2 and m > 2 * se and k >= 0.9 * len(ids):
        return "there is room (>= 0.2 points, > 2 SE, >= 18/20 scenes)"
    return "no room (< 0.1 points)" if m < 0.1 else "small (between)"


print("\nfixed readings (base M)")
print("  errors kept too (CF vs K):", reading("M.CF", "M.K"))
print("  the averaged kernel (S vs K):", reading("M.S", "M.K"), "| everything (ALL vs K):", reading("M.ALL", "M.K"))
print("  the centre alone (C vs K):", reading("M.C", "M.K"), "| feedback alone (F vs K):", reading("M.F", "M.K"))

print("\ncoefficients, median over the channels and folds (weighted by nothing), per stream")
for base in [b for b in ("G", "M") if b in forms]:
    for form in ("K", "C", "F", "CF", "S", "ALL"):
        for s in streams:
            fits = [v for k, v in r["fits"].items() if k.startswith(s + "/") and f"/{base}.{form}/" in k]
            names = [n for n in fits[0] if n not in ("curve", "theta", "rows")]
            print(f"  {base}.{form} {s}: " + ", ".join(f"{n} {statistics.median([x for v in fits for x in v[n]]):+.2f}" for n in names))
print("\nthe fits' last 50 steps still gained (points of the fit's bits, largest over groups and folds)")
for form in sorted({k.split("/")[2] for k in r["fits"]}):
    gains = []
    for k, v in r["fits"].items():
        if k.split("/")[2] == form:
            curves = [c for c in v["curve"] if isinstance(c, list) and c and isinstance(c[0], float)] or [v["curve"]]
            gains.append(max(100 * (c[-2] - c[-1]) / c[-1] if len(c) > 1 else 0.0 for c in curves))
    print(f"  {form}: {max(gains):+.4f}")
print(f"\n{r['seconds']} s of fits")
