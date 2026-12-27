"""choose.py <folder of the first scene's looks> <folder of the second's>: every way of learning looked at on both dev scenes (E093's rule): the bits it takes off the still head, in points of FM's bits of
the stream, on the first scene (one part), on the second (two parts) and on both together; the steps it took. A way's name is taken from its words, so that looks with other names meet."""
import json, sys
from pathlib import Path
SKIP = ("FM", "rows", "stage", "seconds", "still", "steps taken", "level")
P = "head=1e-3+fm=1e-4+ramp=64+mean=1"
NAMES = {"r0": "plain", "r0s": "plain, stages apart", "r0t": "plain, thin 131072", "w3cd": "white 3x", "w3cds": "white 3x, stages apart", "t128": "white 3x, thin 131072", "w3cdt2": "white 3x, thin 262144",
         "w1cd": "white 1x", "w1cds": "white 1x, stages apart", "w1cdt": "white 1x, thin 131072", "w1cdt2": "white 1x, thin 262144", "w1cdt5": "white 1x, thin 524288", "w1cdst": "white 1x, stages apart, thin 131072",
         "f1": "fresh 1e-3, 1 replay", "f1h": "fresh 3e-3, 1 replay", "f3": "fresh 1e-3, 3 replays", "f3h": "fresh 3e-3, 3 replays", "f3d": "fresh 1e-2 falling (300), 3 replays",
         "f3hd": "fresh 3e-3 falling (1000), 3 replays"}
got = {}
for at, folder in enumerate(sys.argv[1:3]):
    for f in sorted(Path(folder).glob("*.json")):
        if f.stem.startswith("check"):
            continue
        for sid, rec in json.loads(f.read_text()).items():
            for s, v in rec.items():
                still, fm = sum(v["still"]), sum(v["FM"])
                for a in v:
                    if a in SKIP or not a.endswith("~"):
                        continue
                    n = a[:-1]
                    new = (still - sum(v[a]), fm, v.get("steps taken", {}).get(n), still)
                    old = got.setdefault((s, NAMES.get(n, n)), {}).get(at)
                    if old and abs(old[0] - new[0]) > 1:
                        print("two looks of", s, n, "differ by", old[0] - new[0], "bits")
                    got[(s, NAMES.get(n, n))][at] = new
total = {}
for s in ("fea", "feq", "geo"):
    rows = [(n, v) for (t, n), v in got.items() if t == s]
    print(f"\n{s}: still " + " / ".join(f"{100 * (1 - r[3] / r[1]):.2f}" for r in [next((v[k] for _, v in rows if k in v), None) for k in (0, 1)] if r))
    for n, v in sorted(rows, key=lambda r: -sum(x[0] for x in r[1].values()) / sum(x[1] for x in r[1].values())):
        both = f"{100 * sum(x[0] for x in v.values()) / sum(x[1] for x in v.values()):+.3f}" if len(v) == 2 else "      "
        print(f"  {n:38s} first {100 * v[0][0] / v[0][1]:+.3f}" if 0 in v else f"  {n:38s} first       ", f" second {100 * v[1][0] / v[1][1]:+.3f}" if 1 in v else " second       ", f" both {both}  steps",
              " / ".join(str(v[k][2]) if k in v else "-" for k in (0, 1)))

if len(sys.argv) > 3:
    import math
    names = sorted({n for _, n in got}, key=lambda n: (n.startswith("fresh"), n))
    def cell(s, n):
        v = got.get((s, n))
        if not v:
            return "—"
        one = " / ".join(f"{100 * v[k][0] / v[k][1]:+.2f}" if k in v else "—" for k in (0, 1))
        both = f" → **{100 * sum(x[0] for x in v.values()) / sum(x[1] for x in v.values()):+.2f}**" if len(v) == 2 else ""
        return one + both + " (" + "・".join(str(v[k][2]) for k in sorted(v)) + ")"
    print()
    for n in names:
        print(f"| {n} | " + " | ".join(cell(s, n) for s in ("fea", "feq", "geo")) + " |")
    # the three streams together, for one way a stream: python3 choose.py a b markdown "white 1x;white 1x;white 1x"
    for way in sys.argv[4:]:
        each = dict(zip(("fea", "feq", "geo"), way.split(";")))
        for k, where in ((0, "first"), (1, "second"), (None, "both")):
            ks = (0, 1) if k is None else (k,)
            v = [got[(s, n)][q] for s, n in each.items() if (s, n) in got for q in ks if q in got[(s, n)]]
            if len(v) < 3 * len(ks):
                continue
            gain, fm, still = sum(x[0] for x in v), sum(x[1] for x in v), sum(x[3] for x in v)
            print(way, where, f"{100 * gain / fm:+.3f} points of FM's bits, {100 * gain / still:+.3f} % of the still head's; still {100 * (1 - still / fm):.2f}; steps", sum(x[2] for x in v))
