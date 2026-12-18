"""Summary of E084 hand probe 10 (e084_window_adapt_probe.py; descriptive). Gains are 100 * (1 - new / base) %:
positive means fewer bits.

    python e084_window_adapt_summary.py full.json [smoke.json]

Prints the checks (FM, M and rows against E084's evaluation; W and WP against probe 5; Ma1 against probe 7; the
copies' start), the numbers adapted, then
  - every measured mixture against FM: all, per stream, per stage, part 0 and the later parts, per scene (paired over
    the scenes: mean +- SE, how many scenes below, range);
  - the reading written before the run: the adaptation on its own mixture (Ma1 vs M, Wa1 vs W, WPa1 vs WP; the ratio
    of the window's to M's), the two copies on the window (Wa2 vs Wa1, WPa2 vs WPa1); per stream, per stage, per part
    index, per scene;
  - the window's candidates: rows with candidates, the bank's share of them.
A smoke JSON, if given, is summarised by its checks only.
"""
import json
import sys
from collections import defaultdict

import numpy as np

STREAMS = ("fea", "feq", "geo")
MIXTURES = ("M", "W", "WP", "Ma1", "Wa1", "WPa1", "Wa2", "WPa2")
READING = (("Ma1", "M"), ("Wa1", "W"), ("WPa1", "WP"), ("Wa2", "W"), ("WPa2", "WP"), ("Wa2", "Wa1"),
           ("WPa2", "WPa1"), ("W", "M"), ("WP", "W"))


def gain(new, base):
    return 100.0 * (1.0 - new / base)


def paired(vals):
    a = np.array(vals)
    se = a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
    return f"{a.mean():+.3f} +- {se:.3f} %, {(a > 0).sum()}/{len(a)} below, {a.min():+.3f} .. {a.max():+.3f}"


def checks(d, label):
    for key, what in (("check_vs_e084", "FM, M and rows against E084's evaluation"),
                      ("check_vs_probe5", "W and WP against probe 5"), ("check_vs_probe7", "Ma1 against probe 7")):
        c = d.get(key, {})
        print(f"  {label} {what}: " + (f"worst {max(c.values()):.1e} over {len(c)} scenes; "
                                       + ", ".join(f"{k[:8]} {v:.1e}" for k, v in c.items()) if c else "none"))
    vals = [v for x in d.get("start_check", {}).values() for v in x.values()]
    print(f"  {label} the copies' start against FM's fourth: worst " + (f"{max(vals):.1e}" if vals else "none")
          + f" ({len(vals)} scene-streams)")


def main(argv):
    d = json.load(open(argv[0]))
    scenes = d["scenes"]
    recs = [(sid, i, s, int(g), r) for sid, parts in scenes.items() for i, p in enumerate(parts) for s in STREAMS
            for g, r in p[s].items()]

    def tot(flt=lambda sid, i, s, g: True):
        t = defaultdict(float)
        for sid, i, s, g, r in recs:
            if flt(sid, i, s, g):
                for k, v in r.items():
                    t[k] += v
        return t

    def row(new, base, flt=lambda *a: True):
        t = tot(flt)
        return gain(t[new], t[base])

    def per_scene(new, base, flt=lambda *a: True):
        return [row(new, base, lambda sid, i, s, g, x=x: sid == x and flt(sid, i, s, g)) for x in scenes]

    allt = tot()
    print(f"{len(scenes)} scenes, {sum(len(p) for p in scenes.values())} parts, rows {allt['rows']:.0f}; "
          f"{d.get('seconds')} s; learners {d.get('learners')}, copies {d.get('copies')}, lr {d.get('lr')}")
    print("checks (worst relative difference per scene):")
    checks(d, "full:")
    for path in argv[1:]:
        checks(json.load(open(path)), path.rsplit("/", 1)[-1] + ":")
    print("numbers adapted: " + "; ".join(f"{s} " + ", ".join(f"{n} {v:,}" for n, v in d["numbers"][s].items())
                                          for s in STREAMS))
    print(f"the window's candidates: rows with candidates {100 * allt['rows_W'] / allt['rows']:.2f} %, the bank's "
          f"share of their candidates {100 * allt['bank_W'] / max(allt['rows_W'], 1):.2f} %")

    print("\nagainst FM:")
    print(f"{'mixture':8s} {'all':>7s} {'fea':>7s} {'feq':>7s} {'geo':>7s} {'stage0':>7s} {'stage1':>7s} "
          f"{'stage2':>7s} {'stage3':>7s} {'part0':>7s} {'parts1+':>7s}   per scene")
    for n in MIXTURES:
        cols = [row(n, "fm")] + [row(n, "fm", lambda sid, i, s, g, x=x: s == x) for x in STREAMS] \
            + [row(n, "fm", lambda sid, i, s, g, x=x: g == x) for x in range(4)] \
            + [row(n, "fm", lambda sid, i, s, g: i == 0), row(n, "fm", lambda sid, i, s, g: i > 0)]
        print(f"{n:8s} " + " ".join(f"{c:+7.3f}" for c in cols) + "   " + paired(per_scene(n, "fm")))

    print("\nthe reading (written before the run): the adaptation on its own mixture, and the copies on the window:")
    top = max(len(p) for p in scenes.values())
    for new, base in READING:
        print(f"  {new} vs {base}: all {row(new, base):+.3f} % (per scene {paired(per_scene(new, base))})")
        print("      per stream: " + ", ".join(f"{s} {row(new, base, lambda sid, i, x, g, s=s: x == s):+.3f}"
                                               for s in STREAMS)
              + "; per stage: " + ", ".join(f"{g}: {row(new, base, lambda sid, i, s, x, g=g: x == g):+.3f}"
                                           for g in range(4)))
        print("      per part index: " + ", ".join(
            f"{i}: {row(new, base, lambda sid, x, s, g, i=i: x == i):+.3f} ({sum(len(p) > i for p in scenes.values())})"
            for i in range(top)))
    m_gain, w_gain, wp_gain = row("Ma1", "M"), row("Wa1", "W"), row("WPa1", "WP")
    print(f"\nratios: the adaptation on W / on M {w_gain / m_gain:.2f}; on WP / on M {wp_gain / m_gain:.2f}")
    a, b = np.array(per_scene("Ma1", "M")), np.array(per_scene("Wa1", "W"))
    c = np.array(per_scene("W", "M"))
    if len(a) > 2:
        print(f"correlations over the scenes: the adaptation's gain on M and on W {np.corrcoef(a, b)[0, 1]:+.2f}; "
              f"W's gain on M and the adaptation's on W {np.corrcoef(c, b)[0, 1]:+.2f}")
    print("\nper stream and stage, the adaptation on its own mixture (Ma1 vs M | Wa1 vs W | WPa1 vs WP):")
    for s in STREAMS:
        print(f"  {s}: " + "; ".join(
            f"{g}: " + " | ".join(f"{row(n, b, lambda sid, i, x, y, s=s, g=g: x == s and y == g):+.3f}"
                                  for n, b in (("Ma1", "M"), ("Wa1", "W"), ("WPa1", "WP")))
            for g in range(4)))
    sec = d.get("scene_seconds", {})
    if sec:
        print("scene seconds:", ", ".join(f"{k[:8]} {v:.0f}" for k, v in sec.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
