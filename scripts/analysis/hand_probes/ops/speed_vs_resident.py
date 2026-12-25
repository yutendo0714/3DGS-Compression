"""How fast E074's trainings ran, by the hours since the machine's last boot and by the GPU memory that was resident
(2026-12-25; machine records only, no experiment).

Hour by hour: the median memory nvidia-smi reported in use (logs/gpu_reservations/_decisions.log: every queue's check
writes one), the reservations at the time, and the steps per hour of every E074 training running then (metrics.jsonl and
launch.json; the runs a reboot stopped are in logs/failed_runs). All of E074's trainings draw 16,384 rows a step and are
alike in cost; they shared the card with three or four other jobs most of the time.

    python3 scripts/analysis/hand_probes/ops/speed_vs_resident.py [--hours]
"""
import argparse
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
BOOTS = [datetime(2026, 12, 3, 9, 0), datetime(2026, 12, 11, 17, 0), datetime(2026, 12, 18, 13, 23), datetime(2026, 12, 25, 17, 9)]
RUNS = ("outputs/E074/phase2/lmb*/*_seed?", "outputs/E084/phase1/lmb0.0004/*_40k", "outputs/E085/phase1/lmb0.0004/S_seed?_40k",
        "logs/failed_runs/E074/*", "logs/failed_runs/E084/*", "logs/failed_runs/E085/*")
LINE = re.compile(rb"^(2026-12-\d\dT\d\d):\d\d:\d\d \S+ need \S+ held (\S+) used (\S+) ")


def median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


def memory() -> dict:
    out = defaultdict(list)
    with (ROOT / "logs/gpu_reservations/_decisions.log").open("rb") as f:
        for line in f:
            m = LINE.match(line)
            if m:
                out[datetime.strptime(m.group(1).decode(), "%Y-%m-%dT%H")].append((float(m.group(2)), float(m.group(3))))
    return {h: (median(x[0] for x in v), median(x[1] for x in v), len(v)) for h, v in out.items()}


def speeds() -> dict:
    """{hour: {run: steps per hour}}, hours with at least 40 minutes between a run's first and last record in it."""
    out = defaultdict(dict)
    for p in (p for g in RUNS for p in ROOT.glob(g)):
        f, l = p / "metrics.jsonl", p / "launch.json"
        if not f.exists() or not l.exists():
            continue
        start = datetime.fromisoformat(json.loads(l.read_text())["started"][:19])
        points = []
        for line in f.read_text().splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if "seconds" in d:
                points.append((start + timedelta(seconds=d["seconds"]), d["iteration"]))
        for (t0, i0), (t1, i1) in zip(points, points[1:]):      # spread each step interval over the hours it covers
            if t1 <= t0 or i1 <= i0:
                continue
            rate = (i1 - i0) / ((t1 - t0).total_seconds())
            t = t0
            while t < t1:
                h = t.replace(minute=0, second=0, microsecond=0)
                end = min(t1, h + timedelta(hours=1))
                steps, secs = out[h].get(str(p), (0.0, 0.0))
                out[h][str(p)] = (steps + rate * (end - t).total_seconds(), secs + (end - t).total_seconds())
                t = end
    return {h: {r: 3600 * s / w for r, (s, w) in v.items() if w >= 2400} for h, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hours", action="store_true", help="also every hour")
    a = p.parse_args()
    mem, spd = memory(), speeds()
    rows = []                                      # (hour, hours since the boot, reserved, in use, steps per hour, run)
    for h in sorted(set(mem) & set(spd)):
        held, used, n = mem[h]
        boot = max(b for b in BOOTS if b <= h + timedelta(hours=1))
        if n >= 5 and held >= 18:                  # a full card's worth of reservations, so hours compare
            rows += [(h, boot, held, used, s, r) for r, s in spd[h].items() if "/E074/" in r]
    if a.hours:
        for h, boot, held, used, s, r in rows:
            print(f"{h:%m-%d %H}  up {(h - boot).total_seconds() / 3600:5.0f} h  held {held:4.1f}  used {used:4.1f}  "
                  f"{s:6.0f} steps/h  {'/'.join(r.split('/')[-2:])}")
    print(f"{len(rows)} training-hours of E074 with at least 18 GB reserved")
    for boot in BOOTS:
        v = [r for r in rows if r[1] == boot]
        if not v:
            continue
        print(f"boot {boot:%m-%d %H:%M}:  hours since it   training-hours   steps/h (median)   s per step   in use / reserved")
        for lo, hi in ((0, 12), (12, 24), (24, 36), (36, 48), (48, 72), (72, 96), (96, 120), (120, 144), (144, 170)):
            w = [r for r in v if lo <= (r[0] - boot).total_seconds() / 3600 < hi]
            if w:
                m = median(r[4] for r in w)
                print(f"{lo:29d}-{hi:3d}   {len(w):14d}   {m:16.0f}   {3600 / m:10.2f}   {sum(r[3] / r[2] for r in w) / len(w):17.2f}")
    print("memory in use / reserved   training-hours   steps/h: median (10-90 %)")
    for lo, hi in ((0, .45), (.45, .5), (.5, .55), (.55, .6), (.6, .7), (.7, .8), (.8, 1.01)):
        w = sorted(r[4] for r in rows if lo <= r[3] / r[2] < hi)
        if w:
            print(f"  {lo:.2f}-{hi:.2f}   {len(w):24d}   {w[len(w) // 2]:6.0f} ({w[int(.1 * len(w))]:.0f}-{w[min(len(w) - 1, int(.9 * len(w)))]:.0f})")


if __name__ == "__main__":
    main()
