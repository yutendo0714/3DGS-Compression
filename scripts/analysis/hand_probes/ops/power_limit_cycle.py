"""How much of the time the card spends at its low power limit (55 W instead of 160 W), by the hour, from W&B's system metrics of runs of this project.

    .venv/bin/python scripts/analysis/hand_probes/ops/power_limit_cycle.py <run id> ...

The laptop's cooling control: when the GPU reaches about 78 C the limit falls to 55 W, and it comes back at about 62 C (a cycle of one to three minutes, unseen in means over a quarter of an hour). Read
from the records W&B keeps anyway: nothing here asks the driver."""
import datetime as D
import sys

import wandb

UTC, LOW = D.timezone.utc, 100.0
PROJECT = "mayuyuto0714-waseda-university/3dgs-compression-cosa"
KEYS = [f"system.gpu.0.{k}" for k in ("enforcedPowerLimitWatts", "smClock", "temp", "powerWatts")]


def samples(run: str) -> list:
    rows = wandb.Api(timeout=60).run(f"{PROJECT}/{run}").history(stream="events", samples=10000, pandas=False)
    return sorted((r["_timestamp"], *(r[k] for k in KEYS)) for r in rows if r.get("_timestamp") and all(r.get(k) for k in KEYS))


def main() -> None:
    hours, at, ends = {}, {True: [], False: []}, {True: [], False: []}
    for run in sys.argv[1:]:
        rows = samples(run)
        for a, b in zip(rows, rows[1:]):
            low = a[1] < LOW
            hours.setdefault(int(a[0] // 3600), []).append((low, a[2]))
            at[low].append(a[2])
            if b[0] - a[0] < 20 and low != (b[1] < LOW):
                ends[low].append(a[3])                                  # the last temperature read before the limit changes
    middle = lambda v: sorted(v)[len(v) // 2] if v else float("nan")      # noqa: E731
    print(f"clock at the high limit {middle(at[False]):.0f} MHz, at the low one {middle(at[True]):.0f} MHz (medians); the limit falls at {middle(ends[False]):.0f} C and comes back at {middle(ends[True]):.0f} C")
    for h, v in sorted(hours.items()):
        t = D.datetime.fromtimestamp(h * 3600, UTC)
        print(f"{t:%m-%d %H}h UTC ({(t + D.timedelta(hours=9)):%H}h in Japan): {100 * sum(x[0] for x in v) / len(v):3.0f} % of the time at the low limit, mean clock {sum(x[1] for x in v) / len(v):4.0f} MHz ({len(v)} samples)")


if __name__ == "__main__":
    main()
