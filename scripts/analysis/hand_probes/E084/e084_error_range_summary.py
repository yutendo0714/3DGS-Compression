"""E084 hand probe 12: the tables and the fixed readings (E084's note, 2026-12-25) from e084_error_range_probe.py's report.
Streams are scaled to the part's rows (as E083's report and probe 11's); points are of FM's bits.

Usage: python e084_error_range_summary.py report.json [probe 11's report.json]
"""
import json
import math
import statistics
import sys

r = json.load(open(sys.argv[1]))
ids, streams = r["ids"], list(r["streams"])
SINGLES = ("F:M", "F:n16", "F:n64", "F:n256", "F:r256")
forms = ("M", "K", *SINGLES, "F:multi", "R", "F:M+R", "ALL", "ALL+")


def bits(sid, form, ss=None, stages=range(4), rep=r):
    return sum(sum(rep["streams"][s][sid][form][t] for t in stages) * rep["streams"][s][sid]["part_rows"] / rep["streams"][s][sid]["rows"]
               for s in (ss or streams))


def ms(v):
    m = sum(v) / len(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else float("nan")
    return m, se, sum(x > 0 for x in v)


def points(a, b, ss=None, stages=range(4)):
    return [100 * (bits(i, b, ss, stages) - bits(i, a, ss, stages)) / bits(i, "fm", ss, stages) for i in ids]


def row(name, values):
    print("  " + name.ljust(18) + "".join("{:+.3f} +- {:.3f} ({}/{})".format(*ms(v), len(v)).rjust(26) for v in values))


print("checks")
for s in streams:
    c = [r["streams"][s][i]["check"] for i in ids]
    live = [abs(sum(r["streams"][s][i]["M"]) - k["m_live"]) / k["m_live"] for i, k in zip(ids, c)]
    print(f"  {s}: M's sums against E084's group_bits {max(live):.1e}")
if len(sys.argv) > 2:
    e = json.load(open(sys.argv[2]))
    for a, b in (("fm", "fm"), ("M", "M"), ("K", "M.K"), ("F:M", "M.F"), ("ALL", "M.ALL")):
        d = [100 * (bits(i, a) - bits(i, b, rep=e)) / bits(i, "fm") for i in ids]
        print(f"  {a} here against probe 11's {b}: {ms(d)[0]:+.4f} points (largest {max(abs(x) for x in d):.4f})")

print("\nsaving against FM, % (mean +- SE over scenes; scenes with fewer bits)")
print("  " + "form".ljust(18) + "".join(n.rjust(26) for n in ("main", *streams)))
for f in forms:
    row(f, [points(f, "fm", ss) for ss in (None, *((s,) for s in streams))])
print("\npoints of FM's bits (positive: the first has fewer)")
best = max(SINGLES[:-1], key=lambda f: ms(points(f, "K"))[0])
pairs = [(f, "K") for f in (*SINGLES, "F:multi", "R", "F:M+R", "ALL", "ALL+")] + [("F:multi", best), (best, "F:r256"), ("F:M+R", "F:M"), ("ALL+", "ALL")]
for a, b in pairs:
    row(f"{a} vs {b}", [points(a, b, ss) for ss in (None, *((s,) for s in streams))])
print("\nby stage (points of the stage's FM bits)")
for a, b in [(f, "K") for f in (*SINGLES, "F:multi", "R")] + [("ALL+", "ALL")]:
    print("  " + f"{a} vs {b}".ljust(18) + "".join("stage {}: {:+.3f} +- {:.3f}".format(t, *ms(points(a, b, None, [t]))[:2]).rjust(30) for t in (1, 2, 3)))


def passes(a, b, width):
    m, se, k = ms(points(a, b))
    return m >= width and m > 2 * se and k >= 0.9 * len(ids)


print("\nfixed readings")
print(f"  (a) the best single range: {best};", "several ranges add >= 0.1 points: read them all (or attend over them)" if passes("F:multi", best, 0.1)
      else "several ranges together add less than 0.1 points: one range is enough")
share = ms(points("F:r256", "K"))[0] / ms(points(best, "K"))[0]
print(f"  (b) rows drawn at random give {100 * share:.0f} % of the best range's gain:", "at least half is the scene's own shift: a control that reads only the scene's errors is needed" if share >= 0.5
      else "most of it is the place's")
print("  (c) the outcome of copying (F:M+R vs F:M):", "worth keeping (>= 0.1 points, > 2 SE, >= 18/20)" if passes("F:M+R", "F:M", 0.1) else "not worth keeping (< 0.1 points or not clear)")

print("\ncorrelation between a row's z and its k-th nearest earlier row's (mean over channels and scenes; last: a random row)")
for s in streams:
    for key in ("z", "log"):
        v = [[statistics.fmean(ch[k] for ch in r["correlation"][s][i][key]) for k in range(10)] for i in ids]
        print(f"  {s} {'z' if key == 'z' else 'log z^2'}: " + "  ".join(f"{lab} {statistics.fmean(x[k] for x in v):+.3f}" for k, lab in enumerate((1, 2, 4, 8, 16, 32, 64, 128, 256, 'random'))))
print("\ncoefficients, median over the channels and folds")
for form in ("F:M", "F:n16", "F:n64", "F:n256", "F:r256", "F:multi", "R", "F:M+R", "ALL+"):
    for s in streams:
        fits = [v for k, v in r["fits"].items() if k.startswith(s + "/") and k.split("/")[2] == form]
        print(f"  {form} {s}: " + ", ".join(f"{n} {statistics.median([x for v in fits for x in v[n]]):+.2f}" for n in fits[0] if n != "curve"))
print(f"\n{r['seconds']} s of fits")
