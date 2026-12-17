"""Per-scene saving of the form E084's 12-17 03:25 rule picked (fea M, feq C0.5s4, geo C0.5s2) and of C0.5 (every
channel) against M, ideal bits, from probe 2's JSON (descriptive)."""
import json, sys, math
d = json.load(open(sys.argv[1]))
S = ("fea", "feq", "geo")
forms = {"pick": {"fea": "M", "feq": "C0.5s4", "geo": "C0.5s2"}, "C0.5": {s: "C0.5" for s in S},
         "best": {"fea": "C0.5", "feq": "C0.75", "geo": "XC2"}}
for name, f in forms.items():
    sv = []
    p0 = [0.0, 0.0]; p1 = [0.0, 0.0]
    for sid, parts in d["scenes"].items():
        m = x = 0.0
        for i, p in enumerate(parts):
            pm = sum(st["M"] for s in S for st in p[s]); px = sum(st[f[s]] for s in S for st in p[s])
            m += pm; x += px
            (p0 if i == 0 else p1)[0] += pm; (p0 if i == 0 else p1)[1] += px
        sv.append(100 * (m - x) / m)
    n = len(sv); mu = sum(sv) / n; se = math.sqrt(sum((v - mu) ** 2 for v in sv) / (n - 1) / n)
    print(f"{name}: per scene {mu:+.3f} ± {se:.3f} % ({sum(v > 0 for v in sv)}/{n}, min {min(sv):.3f}, max {max(sv):.3f}); "
          f"part 0 {100 * (p0[0] - p0[1]) / p0[0]:+.3f} %, parts 1+ {100 * (p1[0] - p1[1]) / p1[0]:+.3f} %")
