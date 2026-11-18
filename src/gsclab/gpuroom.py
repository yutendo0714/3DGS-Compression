"""Whether a probe of a given size fits on the GPU next to a running gsclab.pool (exit 0) or not (exit 1).

The pool reserves every running job's estimated peak and counts any other GPU process at its --external-gb, so
it will not start a job that a probe would push over its budget. It cannot stop a probe from starting when its
own jobs already fill the budget. A queue of probes beside the pool asks this module first: the probe fits when
both

- the reservations of the pool's running jobs (the jobs of its job file whose process is alive), plus those of
  other long jobs beside the pool (--reservations: one JSON file {"pid": ..., "gb": ...} per job, counted while
  that pid is alive), plus `need`, and
- the memory the GPU reports in use plus `need`

stay within `budget`. With --wait the check repeats every --poll seconds until it fits or the wait runs out.

    python -m gsclab.gpuroom --jobs scripts/train/E023.jobs.jsonl --need 2.7 && python -m gsclab.capped ...
"""
import argparse
import json
import os
import time
from pathlib import Path

from .paths import LOGS
from .pool import gpu_state, read_jobs

RESERVATIONS = LOGS / "gpu_reservations"


def fits(reserved_gb: float, used_gb: float, need_gb: float, budget_gb: float) -> bool:
    return reserved_gb + need_gb <= budget_gb and used_gb + need_gb <= budget_gb


def reserved(jobs: Path) -> float:
    """GB the pool reserves now: the estimated peaks of its jobs whose process is alive."""
    return sum(spec.gb for spec in read_jobs(jobs) if spec.running_elsewhere())


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def external(directory: Path = RESERVATIONS) -> float:
    """GB reserved by the other long jobs beside the pool: the files of `directory` whose pid is alive."""
    total = 0.0
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else ():
        try:
            entry = json.loads(path.read_text())
            total += float(entry["gb"]) if alive(int(entry["pid"])) else 0.0
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return total


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=Path, required=True, help="the running pool's job file")
    parser.add_argument("--need", type=float, required=True, help="GB the probe may use (its memory cap)")
    parser.add_argument("--budget", type=float, default=21.5, help="GB of the card that may be in use (the pool's)")
    parser.add_argument("--wait", type=float, default=0.0, help="seconds to keep trying (0: check once)")
    parser.add_argument("--poll", type=float, default=60.0)
    parser.add_argument("--reservations", type=Path, default=RESERVATIONS,
                        help="directory of {pid, gb} files of other long jobs beside the pool")
    args = parser.parse_args(argv)
    deadline = time.time() + args.wait
    while True:
        held = reserved(args.jobs) + external(args.reservations)
        used, _ = gpu_state()
        if fits(held, used, args.need, args.budget):
            print(f"gpuroom: fits (pool and long jobs reserve {held:.1f} GB, GPU {used:.1f} GB in use, need {args.need:.1f} GB)")
            return 0
        if time.time() + args.poll > deadline:
            print(f"gpuroom: no room (pool and long jobs reserve {held:.1f} GB, GPU {used:.1f} GB in use, need {args.need:.1f} GB)")
            return 1
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
