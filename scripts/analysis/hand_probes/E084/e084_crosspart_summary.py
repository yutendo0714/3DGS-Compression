"""Summary of e084_crosspart_probe.py's output (descriptive): per stream and stage, and per part index, the savings
of `within` (the part's own candidates) and `cross` (with the earlier parts' rows too) over FM alone, on the later
parts of the dev scenes; the share of the candidates from earlier parts; the check that `within` equals the describe
probe's bits part by part.
Usage: python e084_crosspart_summary.py crosspart.json [describe.json]
"""
import json
import sys

import numpy as np

STREAMS = ("fea", "feq", "geo")
d = json.load(open(sys.argv[1]))
desc = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else None
print(f"run {d['run']} | seconds {d.get('seconds')}")

acc = {s: np.zeros((4, 4)) for s in STREAMS}           # stage x (rows, fm, within, cross)
bank = {s: np.zeros(4) for s in STREAMS}
by_part = {}                                            # part index (3 = 3 and later) -> stream -> (fm, within, cross)
worst = 0.0
n_parts = 0
peaks = []
for sid, parts in d["scenes"].items():
    for k, rec in parts.items():
        k = int(k)
        n_parts += 1
        peaks.append(rec["peak_gib"])
        key = min(k, 3)
        for s in STREAMS:
            for g, st in enumerate(rec[s]):
                acc[s][g] += (st["rows"], st["fm"], st["within"], st["cross"])
                bank[s][g] += st["bank"]
            tot = by_part.setdefault(key, {}).setdefault(s, np.zeros(3))
            tot += [sum(st[a] for st in rec[s]) for a in ("fm", "within", "cross")]
            if desc is not None:
                dp = desc["scenes"][sid][k][s]
                for a, b in (("fm", "fm"), ("within", "ideal")):
                    x, y = sum(st[a] for st in rec[s]), sum(st[b] for st in dp)
                    worst = max(worst, abs(x - y) / y)
print(f"later parts {n_parts} | peak {min(peaks)}-{max(peaks)} GiB"
      + (f" | worst relative difference from the describe probe {worst:.3g}" if desc is not None else ""))

print("\nper stream and stage (later parts): rows | saving within | saving cross | cross - within (points)"
      " | share of candidates from earlier parts")
all_fm = sum(acc[s][:, 1].sum() for s in STREAMS)
for s in STREAMS:
    for g in range(4):
        rows, fm, w, c = acc[s][g]
        if rows == 0:
            continue
        sw, sc = 100 * (1 - w / fm), 100 * (1 - c / fm)
        print(f"{s} stage {g}: {int(rows):>10,} | {sw:6.3f}% | {sc:6.3f}% | {sc - sw:+6.3f} | "
              f"{bank[s][g] / rows:.3f} | share of FM bits {100 * fm / all_fm:5.2f}%")
    fm, w, c = acc[s][:, 1].sum(), acc[s][:, 2].sum(), acc[s][:, 3].sum()
    print(f"{s} all: within {100 * (1 - w / fm):.3f}% cross {100 * (1 - c / fm):.3f}%")
fm = sum(acc[s][:, 1].sum() for s in STREAMS)
w = sum(acc[s][:, 2].sum() for s in STREAMS)
c = sum(acc[s][:, 3].sum() for s in STREAMS)
print(f"all streams: within {100 * (1 - w / fm):.3f}% cross {100 * (1 - c / fm):.3f}% "
      f"(cross - within {100 * (w - c) / fm:+.3f} points)")

print("\nper part index (3 = parts 3 and later): saving within / cross per stream and all")
for key in sorted(by_part):
    t = by_part[key]
    line = " | ".join(f"{s} {100 * (1 - t[s][1] / t[s][0]):.3f}% / {100 * (1 - t[s][2] / t[s][0]):.3f}%"
                      for s in STREAMS)
    fm = sum(t[s][0] for s in STREAMS)
    w = sum(t[s][1] for s in STREAMS)
    c = sum(t[s][2] for s in STREAMS)
    print(f"part {key}: {line} | all {100 * (1 - w / fm):.3f}% / {100 * (1 - c / fm):.3f}%")

print("\nper scene (later parts together): saving within / cross, all streams")
for sid, parts in d["scenes"].items():
    if not parts:
        continue
    fm = sum(sum(st["fm"] for st in rec[s]) for rec in parts.values() for s in STREAMS)
    w = sum(sum(st["within"] for st in rec[s]) for rec in parts.values() for s in STREAMS)
    c = sum(sum(st["cross"] for st in rec[s]) for rec in parts.values() for s in STREAMS)
    print(f"{sid[:8]} ({len(parts)} later parts): {100 * (1 - w / fm):.3f}% / {100 * (1 - c / fm):.3f}% "
          f"({100 * (w - c) / fm:+.3f})")
