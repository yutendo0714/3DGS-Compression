"""Run a list of jobs on the one GPU, as many at a time as its memory allows.

Three COSA runs of a small scene fill most of the 24.5 GB card, and a large scene (garden, bicycle:
11-15 GB) fits next to one small run at most. Under WSL2 an oversubscribed GPU spills into shared
memory instead of failing, and every job then runs ~20x slower. Fixed tmux queues cannot avoid that
once scenes differ in size, so this pool admits a job only when its memory fits:

- every running job of the pool reserves its estimated peak (`gb`, GB) until it exits;
- a queue outside the pool can hold memory until its log prints a line (`--hold LOG:TEXT:GB`); it
  reserves GB until then, also between its runs, when its process is briefly off the GPU;
- every other process holding the GPU (a probe, a queue without a hold) reserves `--external-gb`;
- a job starts when fewer than `--slots` jobs run, the reservations plus its own stay within
  `--budget`, and the memory the GPU reports in use plus its own stays within `--budget` as well;
- jobs start in file order. When the next job does not fit, the pool waits (no backfill: a large
  job cannot be starved by small ones).

The job file (JSON lines: {"id", "gb", "argv", "output"}) is re-read before every start, so jobs
appended later are picked up. A job whose `output` already has results.json is skipped, so a
restarted pool resumes. A started job leaves `<output>.pool.pid`; while that process lives, a
restarted pool counts the job as running elsewhere (its memory is then reserved through the external
processes on the GPU) and does not start it twice. A job that fails is not retried until the pool is
restarted. After every job the `--after` commands run (to refresh the experiment notes' tables).

    python -m gsclab.pool scripts/train/jobs_E023.jsonl --slots 3 --budget 21.5 \
        --after "python -m gsclab.analysis.heldout"
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import wddm
from .paths import LOGS, ROOT

GB = 2 ** 30


@dataclass
class Spec:
    id: str
    gb: float
    argv: list
    output: str = ""

    def done(self) -> bool:
        return bool(self.output) and (Path(self.output) / "results.json").exists()

    def lock(self) -> Path | None:
        return Path(self.output + ".pool.pid") if self.output else None

    def running_elsewhere(self) -> bool:
        """Whether a process started for this job (by this or an earlier pool) is still alive."""
        lock = self.lock()
        if lock is None or not lock.exists():
            return False
        try:
            pid = int(lock.read_text().split()[0])
            command = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (OSError, ValueError, IndexError):
            return False
        return self.output in command          # the same job, not a later process that reused the pid


def read_jobs(path: Path) -> list[Spec]:
    jobs = [Spec(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]
    ids = [j.id for j in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate job ids")
    return jobs


def gpu_memory() -> float:
    """Memory in use on GPU 0 in GB. Under WSL Windows is asked directly: every launch of nvidia-smi there leaks in the
    host's driver and slows the card down until the next reboot (gsclab.wddm; since 2026-12-25)."""
    used = wddm.in_use()
    if used is not None:
        return used
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                         capture_output=True, text=True, check=True).stdout.split()[0]
    return float(out) * 2 ** 20 / GB


def gpu_state() -> tuple[float, list[int]]:
    """(memory in use on GPU 0 in GB, pids of the processes holding it)."""
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                          capture_output=True, text=True, check=True).stdout.split()
    return gpu_memory(), [int(p) for p in apps if p.strip().isdigit()]


def ancestors(pid: int) -> set[int]:
    chain = set()
    while pid > 1 and pid not in chain:
        chain.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            break
        pid = int(stat.rsplit(")", 1)[1].split()[1])      # field 4 (ppid), after the parenthesised name
    return chain


def admits(spec: Spec, running: list[Spec], external: int, used_gb: float, slots: int, budget: float,
           external_gb: float, held: list[float] = ()) -> bool:
    """Whether `spec` may start now (the admission rule of the module docstring). `external` counts the GPU
    processes the pool did not start; up to len(held) of them belong to the holding queues."""
    if len(running) + len(held) >= slots:
        return False
    reserved = sum(r.gb for r in running) + sum(held) + max(0, external - len(held)) * external_gb
    return reserved + spec.gb <= budget and used_gb + spec.gb <= budget


def active_holds(holds: list[str], released: set) -> list[float]:
    """GB of every `LOG:TEXT:GB` hold whose log does not end with TEXT yet (within its last 256 KiB).
    Released holds are remembered in `released` and not read again."""
    active = []
    for hold in holds:
        if hold in released:
            continue
        log_path, text, gb = hold.rsplit(":", 2)
        path = Path(log_path) if Path(log_path).is_absolute() else ROOT / log_path
        tail = b""
        if path.exists():
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 2 ** 18))
                tail = f.read()
        if text.encode() in tail:
            released.add(hold)
            log(f"hold released: {hold}")
        else:
            active.append(float(gb))
    return active


def shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def log(message: str) -> None:
    print(f"[{datetime.now(timezone.utc).isoformat(timespec='seconds')}] {message}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--slots", type=int, default=3)
    parser.add_argument("--budget", type=float, default=21.5, help="GB of the card the jobs may reserve")
    parser.add_argument("--external-gb", type=float, default=6.5,
                        help="reservation for each GPU process the pool did not start")
    parser.add_argument("--hold", action="append", default=[], metavar="LOG:TEXT:GB",
                        help="a queue outside the pool that holds GB (and a slot) until LOG contains TEXT (repeatable)")
    parser.add_argument("--after", action="append", default=[], help="command run after every job (repeatable)")
    parser.add_argument("--poll", type=float, default=30.0, help="seconds between admission checks")
    parser.add_argument("--stagger", type=float, default=120.0, help="seconds to wait after a start")
    parser.add_argument("--name", default=None, help="log folder below logs/pool/ (default: the job file's stem)")
    args = parser.parse_args(argv)

    log_dir = LOGS / "pool" / (args.name or args.jobs.stem)
    log_dir.mkdir(parents=True, exist_ok=True)
    running: dict[str, tuple[Spec, subprocess.Popen]] = {}
    finished, failed, released = set(), set(), set()
    waiting_for, last_status = None, 0.0
    log(f"pool {args.jobs}: slots {args.slots}, budget {args.budget} GB, external {args.external_gb} GB each")
    while True:
        for job_id, (spec, process) in list(running.items()):
            if process.poll() is None:
                continue
            del running[job_id]
            (finished if process.returncode == 0 else failed).add(job_id)
            log(f"{'done' if process.returncode == 0 else f'FAILED ({process.returncode})'}: {job_id}")
            for command in args.after:
                subprocess.run(command, shell=True, cwd=ROOT)
        try:
            jobs = read_jobs(args.jobs)
        except (OSError, ValueError, TypeError) as error:       # a job file being edited: try again later
            log(f"cannot read {args.jobs}: {error}")
            time.sleep(args.poll)
            continue
        pending = [j for j in jobs if j.id not in running and j.id not in finished | failed and not j.done()
                   and not j.running_elsewhere()]
        if not pending and not running:
            log(f"pool {args.jobs} done: {len(finished)} finished, {len(failed)} failed"
                + (f" ({', '.join(sorted(failed))})" if failed else ""))
            return 1 if failed else 0
        if time.time() - last_status > 600:
            last_status = time.time()
            try:
                log(f"status: GPU {gpu_memory():.1f} GB; running {sorted(running)}; {len(pending)} pending")
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
                log(f"status: nvidia-smi failed ({error})")
        if pending:
            spec = pending[0]
            try:
                used, pids = gpu_state()
            except (OSError, subprocess.SubprocessError, ValueError, IndexError) as error:
                log(f"nvidia-smi failed ({error}); not starting anything this round")
                time.sleep(args.poll)
                continue
            children = {p.pid for _, p in running.values()}
            external = sum(1 for pid in pids if not ancestors(pid) & children)
            held = active_holds(args.hold, released)
            state = f"running {len(running)}, held {len(held)}, external {external}, GPU {used:.1f} GB"
            if admits(spec, [s for s, _ in running.values()], external, used, args.slots, args.budget,
                      args.external_gb, held):
                path = log_dir / (spec.id.replace("/", "__") + ".log")
                with path.open("a") as out:
                    process = subprocess.Popen(spec.argv, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT)
                running[spec.id] = (spec, process)
                if spec.lock() is not None:
                    try:
                        spec.lock().parent.mkdir(parents=True, exist_ok=True)
                        spec.lock().write_text(f"{process.pid}\n")
                    except OSError as error:
                        log(f"cannot write {spec.lock()}: {error}")
                waiting_for = None
                log(f"start ({spec.gb:g} GB; {state}): {spec.id} -> {shown(path)}")
                time.sleep(args.stagger)
                continue
            if waiting_for != spec.id:
                waiting_for = spec.id
                log(f"waiting ({spec.gb:g} GB; {state}): {spec.id}")
        time.sleep(args.poll)


def job_line(spec_id: str, gb: float, argv: list, output: str = "") -> str:
    """One line of a job file."""
    return json.dumps({"id": spec_id, "gb": gb, "argv": [str(a) for a in argv], "output": str(output)})


if __name__ == "__main__":
    sys.exit(main())
