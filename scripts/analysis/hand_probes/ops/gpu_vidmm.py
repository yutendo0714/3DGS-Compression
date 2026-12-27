"""What Windows' video memory manager does with the card, minute by minute, appended to logs/gpu_vidmm.jsonl (no part of any
experiment; read only; no GPU memory: it asks the host through WSL's libdxcore, without a CUDA context).

Why (2026-12-25): the trainings slow down 2-6 times after one or two days of uptime while the GPU idles, and the memory in
use then falls to about half of what the jobs hold. Two numbers say whether the host pages the jobs' memory in and out:

- the budget: how much of the card Windows lets a process keep (D3DKMTQueryVideoMemoryInfo; what is above it may be paged
  out). 22.8 GB is the whole card; on 12-25 it fell to 9-10 GB for 4 to 5 s now and then;
- the counters of the card's memory segment (D3DKMTQueryStatistics): bytes committed, bytes resident, and the total of
  bytes evicted since the boot. In the fast state everything committed is resident, and the only evictions are the
  trainings' own torch.cuda.empty_cache() at every refresh (3.3 and 4.1 GB at once from E074's VM and VD): Windows counts
  memory given back as evicted.

One line a minute: the budget's lowest value and the share of the time it is below 15 GB (4 readings a second), resident
memory (min, median, max of 1 reading a second), the least resident / committed, the GB evicted and the number of seconds
with more than 0.5 GB evicted. --events prints every change of the budget and every such second instead.

    python3 scripts/analysis/hand_probes/ops/gpu_vidmm.py [--minutes N] [--events]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from gsclab.wddm import Card                                     # noqa: E402

OUT = ROOT / "logs" / "gpu_vidmm.jsonl"
LOW = 15.0                       # GB: a budget below this counts as low


def minute(card: Card, events: bool) -> dict:
    budgets, rows, last, end = [], [], card.segment(card.own), time.time() + 60
    start, level = last, None
    while time.time() < end:
        for _ in range(4):
            b = card.budget()
            budgets.append(b)
            if events and (level is None or abs(b - level) > 0.2):
                print(time.strftime("%H:%M:%S", time.gmtime()), f"budget {b:.2f} GB", flush=True)
                level = b
            time.sleep(0.25)
        s = card.segment(card.own)
        rows.append((s["committed"], s["resident"], s["evicted"] - last["evicted"]))
        if events and rows[-1][2] > 0.5:
            print(time.strftime("%H:%M:%S", time.gmtime()), f"evicted {rows[-1][2]:.2f} GB; resident {s['resident']:.2f} of "
                  f"{s['committed']:.2f} GB, {s['allocations']} allocations", flush=True)
        last = s
    v = sorted(r[1] for r in rows)
    return {"at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()),
            "uptime_h": round(float(open("/proc/uptime").read().split()[0]) / 3600, 2),
            "budget_min": round(min(budgets), 2), "budget_low": round(sum(b < LOW for b in budgets) / len(budgets), 3),
            "resident": [round(v[0], 2), round(v[len(v) // 2], 2), round(v[-1], 2)],
            "resident_of_committed_min": round(min(r[1] / r[0] for r in rows if r[0] > 0), 3),
            "evicted_gb": round(last["evicted"] - start["evicted"], 2), "evicting_s": sum(r[2] > 0.5 for r in rows),
            "allocations": last["allocations"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--minutes", type=int, default=0, help="stop after this many minutes; 0: never")
    p.add_argument("--events", action="store_true", help="print the events, keep nothing")
    a = p.parse_args()
    card, n = Card(), 0
    while a.minutes == 0 or n < a.minutes:
        try:
            r = minute(card, a.events)
        except OSError as e:                     # a driver that did not answer though asked again (gsclab.wddm; 2026-12-27 10:00): this minute is left out
            print(time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), e, flush=True)
            time.sleep(5)
            continue
        n += 1
        if a.events:
            print(json.dumps(r), flush=True)
        else:
            with OUT.open("a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
