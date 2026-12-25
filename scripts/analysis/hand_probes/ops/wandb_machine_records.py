"""The machine records W&B kept beside our runs (GPU use, clock, power, PCIe traffic; one every 15 s, at most 700 a run
here), by half days: 10 / 50 / 90 % (2026-12-25; reads W&B only).

    .venv/bin/python scripts/analysis/hand_probes/ops/wandb_machine_records.py <run id> [<run id> ...]
"""
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import wandb

PROJECT = "mayuyuto0714-waseda-university/3dgs-compression-cosa/"
GPU = "system.gpu.0."


def records(run_id: str) -> tuple:
    run = wandb.Api(timeout=40).run(PROJECT + run_id)
    return run_id, run.name, run.history(stream="events", samples=700, pandas=False)


def span(values: list) -> str:
    v = sorted(x for x in values if x is not None and x == x)
    return f"{len(v):4d} " + (" ".join(f"{v[min(len(v) - 1, int(q * len(v)))]:7.0f}" for q in (.1, .5, .9)) if v else " " * 23)


def main():
    bins = defaultdict(list)
    with ThreadPoolExecutor(6) as pool:
        for run_id, name, rows in pool.map(records, sys.argv[1:]):
            print(f"{run_id} {name}: {len(rows)} records")
            for d in rows:
                if d.get("_timestamp"):
                    t = datetime.fromtimestamp(d["_timestamp"], timezone.utc)
                    bins[f"{t:%m-%d} " + ("00-12" if t.hour < 12 else "12-24")].append(d)
    print("UTC          n     use %                  n     clock MHz              n     power W                n     PCIe received MB/s")
    for k in sorted(bins):
        r = bins[k]
        print(k, " ", "  ".join(span([d.get(GPU + f) for d in r]) for f in ("gpu", "smClock", "powerWatts")), " ",
              span([d[GPU + "pcieRxBytes"] / 1e6 for d in r if d.get(GPU + "pcieRxBytes") is not None]))


if __name__ == "__main__":
    main()
