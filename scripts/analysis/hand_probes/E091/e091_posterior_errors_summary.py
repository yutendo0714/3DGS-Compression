"""E091 hand probe 1: the table and the fixed readings (E091's note, 2026-12-26 01:08). Points of FM's main bits, streams scaled
to the part's rows as in probe 11's summary.

Usage: python e091_posterior_errors_summary.py e091_posterior_errors.json
       python e091_posterior_errors_summary.py e091_posterior_errors_second.json e091_posterior_errors.json     (the addition of 01:30)
"""
import json
import math
import sys

r = json.load(open(sys.argv[1]))
ids, S = r["ids"], ("fea", "feq", "geo")


def bits(i, form, ss=S, stages=range(4)):
    """fea has M and ALL only: the updates leave it as it is."""
    name = {"fea": "ALL" if form.startswith("ALL") else "fm" if form == "fm" else "M"}
    return sum(sum(r["streams"][s][i][name.get(s, form)][t] for t in stages) * r["streams"][s][i]["part_rows"] / r["streams"][s][i]["rows"] for s in ss)


def ms(v):
    m = sum(v) / len(v)
    se = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else float("nan")
    return m, se, sum(x > 0 for x in v)


def points(a, b, ss=S, stages=range(4)):
    return [100 * (bits(i, b, ss, stages) - bits(i, a, ss, stages)) / bits(i, "fm", ss, stages) for i in ids]


def line(a, b):
    cells = [ms(points(a, b, ss)) for ss in (S, ("feq",), ("geo",))]
    print("  " + f"{a} vs {b}".ljust(24) + "".join(f"{m:+.3f} +- {se:.3f} ({k}/{len(ids)})".rjust(26) for m, se, k in cells))


if len(sys.argv) > 2:                                       # the addition: the evidence under M's own mixture
    first = json.load(open(sys.argv[2]))["streams"]
    unequal = [(s, i, f) for s in ("feq", "geo") for i in ids for f in ("M", "ALL", "ALL+Pa") if r["streams"][s][i][f] != first[s][i][f]]
    print(f"M, ALL and ALL+Pa of the two runs, bit for bit: {3 * 2 * len(ids) - len(unequal)} of {3 * 2 * len(ids)} equal", unequal[:3] or "")
    print("\npoints of FM's bits (positive: the first has fewer)" + "main".rjust(8) + "feq".rjust(26) + "geo".rjust(26))
    for a, b in (("ALL+Pa", "ALL"), ("ALL+Pa ev M", "ALL"), ("ALL+Pa", "ALL+Pa ev M")):
        line(a, b)
    for t in (1, 2, 3):
        print(f"  stage {t}: ALL+Pa vs ALL+Pa ev M " + "{:+.3f} +- {:.3f} ({}/{})".format(*ms(points("ALL+Pa", "ALL+Pa ev M", S, [t])), len(ids)))
    m, se, k = ms(points("ALL+Pa", "ALL+Pa ev M"))
    print(f"\nfixed reading: {m:+.3f} +- {se:.3f} ({k}/{len(ids)}):", "at most 0.05: the evidence comes ready-made from M's own mixture" if m <= 0.05
          else "above 0.05: the head is passed twice")
    sys.exit()

print("checks: off from probe 11 at most", {s: {f: f"{max(v['off'][f] for v in r['streams'][s].values()):.1e}" for f in ("M", "ALL")} for s in ("feq", "geo")})
of_m = [100 * (1 - bits(i, "M+P") / bits(i, "M")) for i in ids]
print("M+P against M, % of M's bits: {:+.3f} +- {:.3f} ({}/{}); E084's probe 2, part 0: +1.089".format(*ms(of_m), len(ids)))
print("\npoints of FM's bits (positive: the first has fewer)" + "main".rjust(8) + "feq".rjust(26) + "geo".rjust(26))
for a, b in (("M", "fm"), ("M+P", "M"), ("ALL", "M"), ("ALL+Pc", "ALL"), ("ALL+Pa", "ALL"), ("ALL+Pa", "ALL+Pc"), ("ALL+Pa", "M"), ("ALL+Pa", "M+P"),
             ("ALL+Pa t0.25", "ALL+Pa"), ("ALL+Pa t1", "ALL+Pa")):
    line(a, b)
print("\nby stage: P's gain on M, and on ALL")
for t in (1, 2, 3):
    print(f"  stage {t}: " + "; ".join("{} {:+.3f} +- {:.3f}".format(n, *ms(points(a, b, S, [t]))[:2]) for n, a, b in (("on M", "M+P", "M"), ("on ALL", "ALL+Pa", "ALL"))))
gP, gE, gPE = (sum(points(a, "M")) / len(ids) for a in ("M+P", "ALL", "ALL+Pa"))
ratio = (gPE - gE) / gP
print(f"\nfixed readings: g_P {gP:.3f}, g_E {gE:.3f}, g_PE {gPE:.3f}, r = {ratio:.3f}:",
      "nearly additive (P's update goes into the combined head)" if ratio >= 0.7 else "overlapping (P stays out)" if ratio < 0.3 else "partly overlapping")
m, se, k = ms(points("ALL+Pa", "ALL+Pc"))
print(f"updated weights for the errors too: {m:+.3f} +- {se:.3f} ({k}/{len(ids)}):", "yes" if m >= 0.05 and m > 2 * se and k >= 0.9 * len(ids) else "no, the copies only")
