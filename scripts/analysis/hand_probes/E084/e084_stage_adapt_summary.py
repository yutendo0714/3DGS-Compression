"""Summary of E084 hand probe 9 (e084_stage_adapt_probe.py; descriptive). Gains are 100 * (1 - variant / base) %:
positive means fewer bits.

    python e084_stage_adapt_summary.py full.json [smoke.json]

Prints the checks (FM, M and rows against E084's evaluation; the copies' start against FM's fourth; FMa1 and Ma1
against probe 7's FMa_H_0.0001 and Ma_H_0.0001), the numbers adapted, then
  - every variant against its own base (FMa* against FM, Ma* against M): all, per stream, per stage, part 0 and the
    later parts, per scene (paired over the scenes: mean +- SE, how many scenes below, range);
  - the reading written before the run: 2 and 4 copies against 1 copy (FMa2 and FMa4 against FMa1, Ma2 and Ma4
    against Ma1) at stages 1-3; also all stages, per stage, per stream and stage, per part index and stage, per scene;
  - per part index, every variant against its own base.
A smoke JSON, if given, is summarised by its checks only.
"""
import json
import sys
from collections import defaultdict

import numpy as np

STREAMS = ("fea", "feq", "geo")


def gain(new, base):
    return 100.0 * (1.0 - new / base)


def paired(vals):
    a = np.array(vals)
    se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
    return f"{a.mean():+.3f} +- {se:.3f} %, {(a > 0).sum()}/{len(a)} below, {a.min():+.3f} .. {a.max():+.3f}"


def base_of(name):
    return "fm" if name.startswith("FMa") else "M"


def checks(d, label):
    for key, what in (("check_vs_e084", "FM, M and rows against E084's evaluation"),
                      ("check_vs_probe7", "FMa1 and Ma1 against probe 7")):
        c = d.get(key, {})
        print(f"  {label} {what}: " + (f"worst {max(c.values()):.1e} over {len(c)} scenes; "
                                       + ", ".join(f"{k[:8]} {v:.1e}" for k, v in c.items()) if c else "none"))
    sc = d.get("start_check", {})
    vals = [v for x in sc.values() for v in x.values()]
    print(f"  {label} the copies' start against FM's fourth: worst " + (f"{max(vals):.1e}" if vals else "none")
          + f" ({len(vals)} scene-streams)")


def main(argv):
    d = json.load(open(argv[0]))
    names = list(d["variants"])
    scenes = d["scenes"]
    recs = [(sid, i, s, int(g), r) for sid, parts in scenes.items() for i, p in enumerate(parts)
            for s, stages in p.items() for g, r in stages.items()]

    def tot(flt=lambda sid, i, s, g: True):
        t = defaultdict(float)
        for sid, i, s, g, r in recs:
            if flt(sid, i, s, g):
                for k, v in r.items():
                    t[k] += v
        return t

    allt = tot()
    print(f"{len(scenes)} scenes, {sum(len(p) for p in scenes.values())} parts, rows {allt['rows']:.0f}; "
          f"{d.get('seconds')} s; copies {d.get('copies')}, lr {d.get('lr')}")
    print("checks (worst relative difference per scene):")
    checks(d, "full:")
    for path in argv[1:]:
        checks(json.load(open(path)), path.rsplit("/", 1)[-1] + ":")
    print("numbers adapted: " + "; ".join(f"{s} " + ", ".join(f"{n} {v:,}" for n, v in d["numbers"][s].items())
                                          for s in STREAMS))
    print(f"M against FM: {gain(allt['M'], allt['fm']):+.3f} %")
    share = {g: tot(lambda sid, i, s, x, g=g: x == g)["rows"] / allt["rows"] for g in range(4)}
    print("rows per stage: " + ", ".join(f"{g}: {100 * v:.1f} %" for g, v in share.items()))

    def row(new, base, flt=lambda *a: True):
        t = tot(flt)
        return gain(t[new], t[base])

    def per_scene(new, base, flt=lambda *a: True):
        return [row(new, base, lambda sid, i, s, g, x=x: sid == x and flt(sid, i, s, g)) for x in scenes]

    print("\nevery variant against its own base (FMa* vs FM, Ma* vs M):")
    print(f"{'variant':8s} {'all':>7s} {'fea':>7s} {'feq':>7s} {'geo':>7s} {'stage0':>7s} {'stage1':>7s} "
          f"{'stage2':>7s} {'stage3':>7s} {'part0':>7s} {'parts1+':>7s}   per scene")
    for n in names:
        b = base_of(n)
        cols = [row(n, b)] + [row(n, b, lambda sid, i, s, g, x=x: s == x) for x in STREAMS] \
            + [row(n, b, lambda sid, i, s, g, x=x: g == x) for x in range(4)] \
            + [row(n, b, lambda sid, i, s, g: i == 0), row(n, b, lambda sid, i, s, g: i > 0)]
        print(f"{n:8s} " + " ".join(f"{c:+7.3f}" for c in cols) + "   " + paired(per_scene(n, b)))

    later = lambda sid, i, s, g: g > 0                                   # noqa: E731
    print("\nthe reading (written before the run): 2 and 4 copies against 1 copy, at stages 1-3:")
    for t in ("FMa", "Ma"):
        one = f"{t}1"
        for k in ("2", "4"):
            n = f"{t}{k}"
            if n not in names:
                continue
            print(f"  {n} vs {one}: stages 1-3 {row(n, one, later):+.3f} % (per scene "
                  f"{paired(per_scene(n, one, later))}); all stages {row(n, one):+.3f} % (per scene "
                  f"{paired(per_scene(n, one))})")
            print("      per stage: " + ", ".join(
                f"{g}: {row(n, one, lambda sid, i, s, x, g=g: x == g):+.3f}" for g in range(4)))
            for s in STREAMS:
                print(f"      {s}: stages 1-3 {row(n, one, lambda sid, i, x, g, s=s: x == s and g > 0):+.3f}; "
                      + ", ".join(f"{g}: {row(n, one, lambda sid, i, x, y, s=s, g=g: x == s and y == g):+.3f}"
                                  for g in range(4)))
            for label, flt in (("part 0", lambda i: i == 0), ("part 1", lambda i: i == 1),
                               ("parts 2+", lambda i: i >= 2)):
                print(f"      {label}: " + ", ".join(
                    f"{g}: {row(n, one, lambda sid, i, s, x, g=g, flt=flt: flt(i) and x == g):+.3f}"
                    for g in range(4)))
    print("\nper stage against the own base, beside 1 copy (stages 1-3 are where the copies differ in use):")
    for n in names:
        b = base_of(n)
        print(f"  {n}: " + ", ".join(f"{g}: {row(n, b, lambda sid, i, s, x, g=g: x == g):+.3f}" for g in range(4)))
    print("\nby part index (scenes with that part), against the own base:")
    top = max(len(p) for p in scenes.values())
    for n in names:
        b = base_of(n)
        print(f"  {n} vs {b}: " + ", ".join(
            f"{i}: {row(n, b, lambda sid, x, s, g, i=i: x == i):+.3f} % ({sum(len(p) > i for p in scenes.values())})"
            for i in range(top)))
    sec = d.get("scene_seconds", {})
    if sec:
        print("scene seconds:", ", ".join(f"{k[:8]} {v:.0f}" for k, v in sec.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
