"""Does the slowdown of the GPU follow the hours since the machine's boot, or the number of nvidia-smi launches since it?
(2026-12-25; machine records only, no experiment.)

Why: WSL issues 12756 and 42371 report that every launch of nvidia-smi inside WSL leaves 13 to 42 allocations in Windows'
NVIDIA driver that only a reboot of Windows frees, and that the driver gets slower with their number. Every check of
gsclab.gpuroom launched nvidia-smi twice, 5,000 to 9,000 checks a day, until commit 20bc3f0 of 2026-12-25.

Two records tell how slow the driver was:
- the time one check took: a refused queue sleeps 120 s and asks again (logs/gpu_reservations/_decisions.log), so the
  interval between two refusals of the same queue less 120 s is one start of Python and two nvidia-smi calls;
- the steps per hour of E074's trainings (metrics.jsonl), which all draw 16,384 rows a step and cost the same.

For each boot: when the check time first reaches a level (running median of 301 checks), in hours and in checks. Then how
well a curve over hours, or over checks, taken from the other boots predicts a boot's check times and training speeds.

    .venv/bin/python scripts/analysis/hand_probes/ops/slowdown_vs_launches.py
"""
import bisect
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[4]
#: boots after which the check time was back at 0 s; the restart of 12-03 21:5x is not one (see the output's last lines)
BOOTS = [datetime(2026, 12, 6, 3, 2), datetime(2026, 12, 11, 20, 11), datetime(2026, 12, 18, 13, 23),
         datetime(2026, 12, 25, 17, 9)]
LINE = re.compile(rb"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d) (\S+) need .*-> (\w+)")
RUNS = ("outputs/E074/phase2/lmb*/*_seed?", "logs/failed_runs/E074/*")    # all of E074's trainings cost the same per step


def boot_of(t):
    i = bisect.bisect_right(BOOTS, t) - 1
    return i if i >= 0 else None


def checks():
    """Every check: (time), and (time, seconds it took) for those after a refusal of the same queue."""
    times, took, last = [], [], {}
    with (ROOT / "logs/gpu_reservations/_decisions.log").open("rb") as f:
        for line in f:
            m = LINE.match(line)
            if not m:
                continue
            t, q = datetime.strptime(m[1].decode(), "%Y-%m-%dT%H:%M:%S"), m[2]
            times.append(t)
            if q in last and last[q][1] == b"wait":
                d = (t - last[q][0]).total_seconds() - 120
                if 0 <= d < 900:
                    took.append((t, d))
            last[q] = (t, m[3])
    return times, took


def speeds():
    """(run, middle of the interval, steps per hour) over six-hour pieces of every training's metrics.jsonl."""
    out = []
    for p in sorted({p for g in RUNS for p in ROOT.glob(g)}):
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
            if "seconds" in d and "iteration" in d and (not points or d["seconds"] > points[-1][0]):
                points.append((d["seconds"], d["iteration"]))
        i = 0
        while i < len(points) - 1:
            j = i + 1
            while j < len(points) - 1 and points[j][0] - points[i][0] < 6 * 3600:
                j += 1
            (s0, k0), (s1, k1) = points[i], points[j]
            if s1 - s0 >= 3 * 3600 and k1 > k0:
                out.append((str(p.relative_to(ROOT)), start + timedelta(seconds=(s0 + s1) / 2), (k1 - k0) / (s1 - s0) * 3600))
            i = j
    return out


def curve(points, bins):
    """Mean of y over bins of x, as a function (nearest filled bin)."""
    cells = defaultdict(list)
    for x, y in points:
        cells[int(x // bins)].append(y)
    level = {k: mean(v) for k, v in cells.items() if len(v) >= 3}
    return lambda x: level[min(level, key=lambda k: abs(k - int(x // bins)))]


def main():
    times, took = checks()
    since = [[t for t in times if boot_of(t) == b] for b in range(len(BOOTS))]
    count = lambda b, t: bisect.bisect_right(since[b], t)
    print("When one check first took this long (running median of 301 checks), after each reboot of the machine")
    print("  boot          " + "".join(f"{s:>5d} s: hours / checks" for s in (5, 10, 20, 40)))
    for b, start in enumerate(BOOTS):
        rows, cells = [(t, d) for t, d in took if boot_of(t) == b], []
        window = [median(d for _, d in rows[i: i + 301]) for i in range(0, max(len(rows) - 301, 0), 20)]
        for s in (5, 10, 20, 40):
            i = next((i for i, w in enumerate(window) if w >= s and i * 20 > 1500), None)
            if i is None:
                cells.append(f"{'-':>24s}")
            else:
                t = rows[i * 20 + 150][0]
                cells.append(f"{(t - start).total_seconds() / 3600:>14.0f} / {count(b, t):6d}")
        print(f"  {start:%m-%d %H:%M}  " + " ".join(cells))
    data = {"seconds per check, log(1 + s)": [(b, (t - BOOTS[b]).total_seconds() / 3600, count(b, t), math.log1p(d))
                                             for t, d in took if (b := boot_of(t)) is not None and b < 3]}
    data["steps per hour of E074's trainings, log"] = [
        (b, (t - BOOTS[b]).total_seconds() / 3600, count(b, t), math.log(v)) for _, t, v in speeds()
        if (b := boot_of(t)) is not None and b < 3]
    for name, rows in data.items():
        print(f"\n{name}: {len(rows)} values. Error (rms) when the curve comes from the other boots")
        for b in sorted({x[0] for x in rows}):
            mine, rest = [x for x in rows if x[0] == b], [x for x in rows if x[0] != b]
            if len(rest) < 10:
                continue
            cells = []
            for i, bins in ((1, 12.0), (2, 3000.0)):
                f = curve([(x[i], x[3]) for x in rest], bins)
                cells.append(math.sqrt(mean((x[3] - f(x[i])) ** 2 for x in mine)))
            level = mean(x[3] for x in rest)
            print(f"  boot {BOOTS[b]:%m-%d}: {len(mine):5d} values   by hours {cells[0]:.3f}   by checks {cells[1]:.3f}   "
                  f"by neither {math.sqrt(mean((x[3] - level) ** 2 for x in mine)):.3f}")
    rows = data["steps per hour of E074's trainings, log"]
    for name, i, step, top in (("checks", 2, 5000, 55000), ("hours", 1, 24, 180)):
        print(f"\nE074's seconds per step (geometric mean; n pieces of about six hours) by {name} since the reboot")
        print(" " * 18 + "  ".join(f"boot {b:%m-%d}   " for b in BOOTS[1:3]))
        for lo in range(0, top, step):
            cells = [[x[3] for x in rows if x[0] == b and lo <= x[i] < lo + step] for b in (1, 2)]
            if any(cells):
                print(f"  {lo:6d}-{lo + step:6d}  " +
                      "  ".join(f"{3600 / math.exp(mean(c)):5.2f} (n {len(c):2d})" if c else " " * 12 for c in cells))
    before = [d for t, d in took if datetime(2026, 12, 3, 12) <= t < datetime(2026, 12, 3, 21, 50)]
    after = [d for t, d in took if datetime(2026, 12, 3, 22) <= t < datetime(2026, 12, 4, 10)]
    print(f"\nThe restart of 12-03 21:52-21:56: one check took {median(before):.0f} s in the 10 hours before it and {median(after):.0f} s "
          f"in the 12 hours after it (after the four reboots above: 0-6 s)")


if __name__ == "__main__":
    main()
