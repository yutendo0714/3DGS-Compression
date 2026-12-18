"""E069 descriptive extras (not for the verdict): per-scene win counts, the coded-bit savings of FD, and whole files
(the shared streams measured once in F0's test runs + each arm's coded main symbols)."""
import math
from gsclab.analysis import fcgs_dictionary as fd

runs = fd.test_runs(tag="_80k")
def stat(sv):
    s = list(sv["scenes"].values()); n = len(s); m = sum(s) / n
    se = math.sqrt(sum((v - m) ** 2 for v in s) / (n - 1) / n)
    return m, se, sum(v > 0 for v in s), n
print("per-scene counts (ideal main):")
for ref in ("FM", "FDr", "FR", "F0"):
    m, se, k, n = stat(fd.savings(runs, ref))
    print(f"  FD vs {ref}: {m:+.3f} ± {se:.3f}, {k}/{n} scenes > 0")
for test, ref in (("FM", "FDr"), ("FM", "FR"), ("FDr", "FR")):
    m, se, k, n = stat(fd.savings(runs, ref, test))
    print(f"  {test} vs {ref}: {m:+.3f} ± {se:.3f}, {k}/{n} scenes > 0")
print("coded main symbols:")
for ref in ("FM", "FDr", "FR"):
    sv = fd.savings(runs, ref, key="coded"); m, se, k, n = stat(sv)
    print(f"  FD vs {ref}: {m:+.3f} ± {se:.3f}, {k}/{n}; per lambda " + " / ".join(f"{sv['per_lambda'][l]:+.3f}" for l in fd.LAMBDAS))
# whole files
side = {lam: {sc: sum(v["side"].values()) for sc, v in runs[("F0", lam, None)].items()} for lam in fd.LAMBDAS}
def whole(arm, lam, seed, sc):
    r = runs[(arm, lam, None if arm == "F0" else seed)][sc]
    return side[lam][sc] + sum(r[s]["coded"] for s in fd.STREAMS)
scenes = sorted(runs[("F0", "0.0004", None)])
print("whole files (shared + coded main), MB per scene (mean over scenes), main share:")
for lam in fd.LAMBDAS:
    for arm in ("F0", "FR", "FD"):
        ws = [whole(arm, lam, 0, sc) / 8 / 1e6 for sc in scenes]
        main = [sum(runs[(arm, lam, None if arm == "F0" else 0)][sc][s]["coded"] for s in fd.STREAMS) / 8 / 1e6 for sc in scenes]
        print(f"  lam {lam} {arm}: {sum(ws)/len(ws):.3f} MB, main {100*sum(main)/sum(ws):.1f}%")
for ref in ("FM", "FDr", "FR", "F0"):
    per = {sc: [] for sc in scenes}; per_l = {}
    for lam in fd.LAMBDAS:
        for seed in fd.SEEDS:
            for sc in scenes:
                a, b = whole(ref, lam, seed, sc), whole("FD", lam, seed, sc)
                v = 100 * (a - b) / a; per[sc].append(v); per_l.setdefault(lam, []).append(v)
    sv = {"scenes": {sc: sum(v) / len(v) for sc, v in per.items()}}
    m, se, k, n = stat(sv)
    print(f"  whole FD vs {ref}: {m:+.3f} ± {se:.3f}, {k}/{n}; per lambda " + " / ".join(f"{sum(v)/len(v):+.3f}" for v in per_l.values()))
