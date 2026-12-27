"""start_cost.py <folder of the first scene's looks> <folder of the second's>: what it costs to begin a dev scene with a head that no scene has taught (E093's `fresh`: three replays) and not with the
trained one (E093's `learning`): kilobytes in each quarter of a scene's rows, the gain of both learners over the still trained head in those quarters, and the same curves laid on scenes of other sizes."""
import bisect, json, sys
from pathlib import Path
WAYS = {"fea": ("w1cdt2", "f3"), "feq": ("w1cdt2", "f3"), "geo": ("w1cdt5", "f3h")}    # the looks' names of the two ways that E093's addendum fixed
got = {}
for k, folder in enumerate(sys.argv[1:3]):
    for f in sorted(Path(folder).glob("*.json")):
        if not f.stem.startswith("check"):
            for rec in json.loads(f.read_text()).values():
                for s, v in rec.items():
                    for a in WAYS[s]:
                        if a + "~" in v:
                            got[(k, s, a)] = (v["FM"], v["still"], v[a + "~"], v["rows"])
curves = {}
for k in (0, 1):
    sums = [0.0] * 4
    for s, (t, u) in WAYS.items():
        fm, still, taught, rows = got[(k, s, t)]
        fresh, n = got[(k, s, u)][2], sum(rows)
        cost, gains, c, xs, ys = [0.0] * 4, [[0.0, 0.0, 0.0] for _ in range(4)], 0, [0], [0.0]
        for i in range(len(rows)):
            q = min(3, int(4 * c / n))
            cost[q] += (fresh[i] - taught[i]) / 8000
            for j, x in enumerate((still[i] - taught[i], still[i] - fresh[i], fm[i])):
                gains[q][j] += x
            c += rows[i]; xs.append(c); ys.append(ys[-1] + (fresh[i] - taught[i]) / 8000)
        curves[(k, s)] = (xs, ys, sum(still) / 8000)
        print(f"scene {k + 1} {s}: untaught - taught learner {sum(cost):6.1f} kB, by quarters of the rows", " ".join(f"{x:+6.1f}" for x in cost),
              "| gain over the still head in points of FM's bits: taught", " ".join(f"{100 * a / b:+.2f}" for a, _, b in gains), "; untaught", " ".join(f"{100 * a / b:+.2f}" for _, a, b in gains))
        sums = [a + b for a, b in zip(sums, (sum(fm), sum(still), sum(taught), sum(fresh)))]
    print(f"scene {k + 1}, all: FM {sums[0] / 8e6:.3f} MB, still {sums[1] / 8e6:.3f}, taught learner {sums[2] / 8e6:.3f}, untaught {sums[3] / 8e6:.3f}; untaught - taught {(sums[3] - sums[2]) / 8000:.1f} kB")


def at(xs, ys, x):
    if x >= xs[-1]:                                       # beyond the scene that was measured: on along its last quarter
        return ys[-1] + (x - xs[-1]) * (ys[-1] - ys[-(len(ys) // 4)]) / (xs[-1] - xs[-(len(xs) // 4)])
    i = bisect.bisect_left(xs, x)
    return ys[i] if i == 0 else ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])


share = {s: curves[(1, s)][0][-1] / curves[(1, "geo")][0][-1] for s in WAYS}
print("\nthe same curves on scenes of other sizes (untaught - taught learner, of the still head's bytes), by the first scene's and by the second's:")
for m in (0.2, 0.3, 0.5, 0.8, 1.28, 2.35, 5.19):
    out = []
    for k in (0, 1):
        d = sum(at(*curves[(k, s)][:2], m * 1e6 * share[s]) for s in WAYS)
        b = sum(curves[(k, s)][2] / curves[(k, s)][0][-1] * m * 1e6 * share[s] for s in WAYS)
        out.append(f"{d:5.0f} kB = {100 * d / b:.2f} %")
    print(f"  {m:.2f} M Gaussians:", " | ".join(out))
