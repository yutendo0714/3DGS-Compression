"""Summarise E084's probe 5 (candidate sets M, S4, MS, W, each with the mixture and with the posterior; descriptive).

Over every dev part in the JSON: each variant's ideal bits against FM and against M (all streams; per-scene mean +- SE,
sign counts, range), per stream, part 0 against parts 1+ (MS = M and W = S4 on part 0, so the bank acts only on parts
1+), by stage on parts 1+, how far S4's and MS's gains over M add up in W, what the posterior adds on each set, the
share of candidates from the bank, and search times.

    python e084_window_summary.py e084_window_probe_M_seed0.json
"""
import json
import math
import sys
from collections import defaultdict

d = json.load(open(sys.argv[1]))
V = d["variants"]
SETS = [v for v in V if not v.endswith("P")]
S = ("fea", "feq", "geo")


def stat(vals):
    n = len(vals)
    m = sum(vals) / n
    se = math.sqrt(sum((x - m) ** 2 for x in vals) / (n - 1) / n) if n > 1 else float("nan")
    return f"{m:+.3f} +- {se:.3f} ({sum(x > 0 for x in vals)}/{n}, {min(vals):+.3f}..{max(vals):+.3f})"


def sav(ref, x):
    return 100 * (ref - x) / ref


# totals: [subset][stream][key]; subsets all, p0 (part 0), p1 (parts 1+)
tot = {k: {s: defaultdict(float) for s in S} for k in ("all", "p0", "p1")}
stage = {s: defaultdict(lambda: defaultdict(float)) for s in S}          # parts 1+ only
scene = {k: defaultdict(lambda: defaultdict(float)) for k in ("all", "p1")}
nparts = defaultdict(int)
peak, secs = 0.0, 0.0
for sid, parts in d["scenes"].items():
    for pi, p in enumerate(parts):
        sub = "p0" if pi == 0 else "p1"
        nparts[sub] += 1
        peak, secs = max(peak, p["peak_gib"]), secs + p["seconds"]
        for s in S:
            for k, st in enumerate(p[s]):
                for key, val in st.items():
                    for t in ("all", sub):
                        tot[t][s][key] += val
                    if sub == "p1":
                        stage[s][k][key] += val
                for v in ["fm"] + V:
                    scene["all"][sid][v] += st[v]
                    if sub == "p1":
                        scene["p1"][sid][v] += st[v]


def allstreams(t, key):
    return sum(tot[t][s][key] for s in S)


print(f"scenes {len(d['scenes'])}, parts {sum(nparts.values())} (part 0: {nparts['p0']}, parts 1+: {nparts['p1']}); "
      f"peak {peak:.3f} GiB; {secs:,.0f} s")
worst = max((abs(a - b) / b for chk in d["check"].values() for a, b in chk.values()), default=float("nan"))
print(f"check against the references (E084's evaluation, probe 3, cross-part probe, E086's trial): worst {worst:.1e}")
fm_all = allstreams("all", "fm")
print("\nshare of FM bits: " + ", ".join(f"{s} {100 * tot['all'][s]['fm'] / fm_all:.1f} %" for s in S))

for t, label in (("all", "all parts"), ("p0", "part 0"), ("p1", "parts 1+")):
    fm, m = allstreams(t, "fm"), allstreams(t, "M")
    print(f"\n== {label}: all streams")
    for v in V:
        x = allstreams(t, v)
        line = f"  {v:4s} vs FM {sav(fm, x):+.3f} %   vs M {sav(m, x):+.3f} %"
        if t != "p0" and v != "M":
            vals = [sav(sc["M"], sc[v]) for sc in scene[t].values()]
            line += f"   per scene vs M {stat(vals)}"
        print(line)
    print(f"  by stream vs M (fea / feq / geo):")
    for v in V:
        if v == "M":
            continue
        print(f"    {v:4s} " + " / ".join(f"{sav(tot[t][s]['M'], tot[t][s][v]):+.3f}" for s in S)
              + "   vs FM " + " / ".join(f"{sav(tot[t][s]['fm'], tot[t][s][v]):+.3f}" for s in S))

print("\n== additivity on parts 1+ (bits saved against M; W against S4 + MS)")
for s in list(S) + ["all"]:
    get = (lambda key: allstreams("p1", key)) if s == "all" else (lambda key, s=s: tot["p1"][s][key])
    for suf in ("", "P"):
        m = get("M" + suf if suf else "M")
        g = {c: m - get(c + suf) for c in ("S4", "MS", "W")}
        ratio = g["W"] / (g["S4"] + g["MS"]) if g["S4"] + g["MS"] else float("nan")
        print(f"  {s:4s} {'posterior' if suf else 'mixture  '}: S4 {100 * g['S4'] / m:+.3f} %, MS {100 * g['MS'] / m:+.3f} %, "
              f"S4+MS {100 * (g['S4'] + g['MS']) / m:+.3f} %, W {100 * g['W'] / m:+.3f} %; W / (S4 + MS) = {ratio:.3f}")
vals = []
for sc in scene["p1"].values():
    gs4, gms, gw = sc["M"] - sc["S4"], sc["M"] - sc["MS"], sc["M"] - sc["W"]
    vals.append(gw / (gs4 + gms))
print(f"  per scene (scenes with parts 1+) W / (S4 + MS): mean {sum(vals) / len(vals):.3f}, "
      f"{min(vals):.3f}..{max(vals):.3f} ({len(vals)} scenes)")

print("\n== what the posterior adds on each set (vP against v)")
for t, label in (("all", "all parts"), ("p1", "parts 1+")):
    for c in SETS:
        x, y = allstreams(t, c), allstreams(t, c + "P")
        vals = [sav(sc[c], sc[c + "P"]) for sc in scene[t].values()]
        print(f"  {label:9s} {c + 'P':4s} vs {c:3s}: {sav(x, y):+.3f} %   per scene {stat(vals)}   by stream "
              + " / ".join(f"{sav(tot[t][s][c], tot[t][s][c + 'P']):+.3f}" for s in S))

print("\n== by stage on parts 1+ (vs M, %)")
for s in S:
    for v in V:
        if v == "M":
            continue
        print(f"  {s} {v:4s} " + " ".join(f"g{k} {sav(stage[s][k]['M'], stage[s][k][v]):+.3f}" for k in sorted(stage[s])))

print("\n== candidates (all parts): share of rows with candidates; share of candidates from the bank (parts 1+)")
for s in S:
    r = tot["all"][s]["rows"]
    line = f"  {s}: " + ", ".join(f"{c} {tot['all'][s]['rows_' + c] / r:.3f}" for c in SETS)
    r1 = tot["p1"][s]["rows"]
    line += f"; bank share MS {tot['p1'][s]['bank_MS'] / r1:.3f}, W {tot['p1'][s]['bank_W'] / r1:.3f}"
    print(line)
print("\n== search seconds (all parts, all streams)")
print("  " + ", ".join(f"{c} {sum(tot['all'][s]['search_' + c] for s in S):,.0f}" for c in SETS))
