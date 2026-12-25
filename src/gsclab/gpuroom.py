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

Queues take turns by a priority order (configs/gpu_order.txt: one queue name per line, first = first served; a
queue is the lower-case name of its script scripts/train/queue_<NAME>.sh or scripts/analysis/queue_<NAME>.sh,
NAME = E<digits> with at most one letter after them for a part of an experiment, e.g. E043a; it is also its
reservation file's name). A queue that
asks is refused, even where its need fits, while queues ahead of it hold a claim that its start would leave no
room for. A queue holds a claim while its script runs and

- it holds no reservation and was refused within the last ten minutes (it is waiting: the claim is what it asked
  for), or
- it holds no reservation and was granted room since its script started (it is between two of its jobs: the
  claim is the largest room it was granted since then, not only its last grant, which may be a short probe's), or
- it holds a reservation smaller than that largest room (it runs a short probe between two of its jobs: the claim
  is the difference),

until it declares itself idle (--idle: it waits for something other than the GPU, such as another queue's runs).
Before 2026-12-01 a queue between two jobs claimed only its last grant and a queue with a reservation claimed
nothing: while e049 ran its 1.5 GB probes between runs, e052, ranked after it, took four turns (11-30).

A check that the reservations alone refuse does not ask the card (since 2026-12-25): whatever the card reports, it is
refused, and about 20 waiting queues asked it more than ten thousand times a day while every GPU call was getting slower
with the machine's uptime. Its line in _decisions.log then shows the last value on file (_gpu_used.json, at most ten
minutes old). A grant always rests on a value read at that moment; under WSL it is read without nvidia-smi, whose every
launch leaks in Windows' driver (gsclab.wddm).

The caller is found in the process tree (the queue script above this process). Anything else is a probe started
by hand: short, so no queue's claim refuses it (only the budget does), and it claims nothing. Grants and refusals
are kept in logs/gpu_reservations/_queue_state.json.

    python -m gsclab.gpuroom --jobs scripts/train/E023.jobs.jsonl --need 2.7 && python -m gsclab.capped ...
"""
import argparse
import fcntl
import json
import os
import re
import time
from pathlib import Path

from .paths import CONFIGS, LOGS
from .pool import gpu_memory, read_jobs

RESERVATIONS = LOGS / "gpu_reservations"
ORDER = CONFIGS / "gpu_order.txt"
STATE_NAME = "_queue_state.json"
USED_NAME = "_gpu_used.json"
USED_AGE_S = 600.0
WAITING_S = 600.0
QUEUE_SCRIPT = re.compile(r"scripts/(?:train|analysis)/queue_(E\d+[a-z]?)\.sh")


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


def live_reservations(directory: Path = RESERVATIONS) -> dict[str, float]:
    """{name: GB} of the long jobs beside the pool: the {pid, gb} files of `directory` whose pid is alive."""
    live = {}
    for path in sorted(directory.glob("*.json")) if directory.is_dir() else ():
        if path.name.startswith("_"):
            continue
        try:
            entry = json.loads(path.read_text())
            if alive(int(entry["pid"])):
                live[path.stem] = float(entry["gb"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return live


def external(directory: Path = RESERVATIONS) -> float:
    """GB reserved by the other long jobs beside the pool: the files of `directory` whose pid is alive."""
    return sum(live_reservations(directory).values())


# ---------------------------------------------------------------- the queues' priority order

def order(path: Path = ORDER) -> list[str]:
    """Queue names, first served first (blank lines and # comments skipped); [] without the file."""
    if not path.exists():
        return []
    names = [line.split("#", 1)[0].strip().lower() for line in path.read_text().splitlines()]
    return [n for n in names if n]


def _cmdline(pid) -> str:
    """The command line of `pid` when it is a shell (a queue script runs in bash), else ""."""
    parts = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if not parts or os.path.basename(parts[0].decode(errors="replace")) not in ("bash", "sh"):
        return ""
    return b" ".join(parts).decode(errors="replace")


def _start_time(pid) -> float:
    """Epoch seconds at which process `pid` started."""
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    boot = next(float(line.split()[1]) for line in Path("/proc/stat").read_text().splitlines()
                if line.startswith("btime "))
    return boot + int(fields[19]) / os.sysconf("SC_CLK_TCK")


def caller_queue(pid: int | None = None) -> str | None:
    """The queue whose script is above process `pid` (default: this process's parent), or None."""
    pid = os.getppid() if pid is None else pid
    seen = set()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            match = QUEUE_SCRIPT.search(_cmdline(pid))
            if match:
                return match.group(1).lower()
            pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            return None
    return None


def running_queues() -> dict[str, float]:
    """{queue: start time of its oldest process} for every queue script running now."""
    found = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            match = QUEUE_SCRIPT.search(_cmdline(entry.name))
            if match:
                name, started = match.group(1).lower(), _start_time(entry.name)
                found[name] = min(found.get(name, started), started)
        except (OSError, ValueError, IndexError, StopIteration):
            continue
    return found


def claims(state: dict, live: dict, running: dict, now: float) -> dict[str, float]:
    """{queue: GB} the queues without a reservation are about to ask for (see the module's docstring)."""
    out = {}
    for name, started in running.items():
        waiting = state.get("waiting", {}).get(name)
        granted = state.get("granted", {}).get(name)
        largest = state.get("largest", {}).get(name) or granted       # no record yet: the last grant
        job = float(largest[1]) if largest and largest[0] >= started else 0.0
        if name in live:
            if job > live[name]:
                out[name] = job - live[name]
            continue
        if waiting and now - waiting[0] <= WAITING_S:
            out[name] = float(waiting[1])
        elif granted and granted[0] >= started:
            out[name] = max(float(granted[1]), job)
    return out


def ahead_of(caller: str | None, ranking: list[str], claimed: dict[str, float]) -> dict[str, float]:
    """The claims of the queues ranked before `caller` (unlisted queues rank last; a probe, caller None, is short
    and ranks first)."""
    if caller is None:
        return {}
    rank = {name: i for i, name in enumerate(ranking)}
    mine = rank.get(caller, len(ranking))
    return {name: gb for name, gb in claimed.items() if name != caller and rank.get(name, len(ranking)) < mine}


def _with_state(directory: Path, update) -> dict:
    """Apply `update` to the queue state under a file lock and return the state as it was before."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / STATE_NAME
    with open(directory / "_queue_state.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            state = json.loads(path.read_text()) if path.exists() else {}
        except ValueError:
            state = {}
        before = json.loads(json.dumps(state))
        update(state)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=1))
        os.replace(temporary, path)
    return before


def gpu_used(refused: bool, directory: Path = RESERVATIONS, now: float | None = None) -> float:
    """GB in use on the GPU: read now, or, for a check the reservations already refuse, the last value read if it is
    at most USED_AGE_S old (only the log shows it)."""
    path = directory / USED_NAME
    now = time.time() if now is None else now
    if refused:
        try:
            last = json.loads(path.read_text())
            if 0 <= now - float(last["at"]) <= USED_AGE_S:
                return float(last["used"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    used = gpu_memory()
    try:
        temporary = path.with_name(f"{USED_NAME}.{os.getpid()}.tmp")
        temporary.write_text(json.dumps({"at": now, "used": used}))
        os.replace(temporary, path)
    except OSError:
        pass                                  # the file only spares calls
    return used


def decide(caller, need, held, used, budget, directory, ranking, running, now, pool=None,
           fresh: bool = True) -> tuple[bool, dict]:
    """(granted, the claims ahead that refused it), recording the grant or the refusal for `caller`.

    Not `fresh`: `used` was not read for this check (the reservations refused it before the lock), so it is never
    granted here, even if a reservation ended in between: the caller's next check reads the GPU.

    With `pool` (the GB of the pool's own running jobs), `held` is counted again under the state's lock: `pool` plus
    the live reservation files, the same files the claims are read against. A queue that writes its reservation
    after the caller first counted them is then counted once, as held; read outside the lock it was counted
    nowhere (neither held nor a claim: 2026-11-25, two queues reserved in the same second and the second, e047a,
    went past e043a, which was ranked before it).
    """
    decision = {}

    def update(state):
        nonlocal held
        live = live_reservations(directory)
        if pool is not None:
            held = pool + sum(live.values())
        claimed = claims(state, live, running, now)
        ahead = ahead_of(caller, ranking, claimed)
        ok = fresh and fits(held, used, need, budget) and held + need + sum(ahead.values()) <= budget
        decision.update(ok=ok, ahead=ahead if fits(held, used, need, budget) else {})
        if caller is not None:
            state.setdefault("waiting", {}).pop(caller, None)
            if ok:
                granted, largest = state.setdefault("granted", {}), state.setdefault("largest", {})
                prior = largest.get(caller) or granted.get(caller)
                started = running.get(caller)
                keep = prior and (started is None or prior[0] >= started) and float(prior[1]) >= need
                largest[caller] = prior if keep else [now, need]
                granted[caller] = [now, need]
            else:
                state["waiting"][caller] = [now, need]
        _log_decision(directory, now, caller, need, held, used, live, claimed, ok)

    _with_state(directory, update)
    return decision["ok"], decision["ahead"]


DECISIONS_NAME = "_decisions.log"


def _log_decision(directory, now, caller, need, held, used, live, claimed, ok) -> None:
    """One line per decision, written under the state's lock (the queues send gpuroom's output to /dev/null, so
    without it a grant out of turn can only be inferred afterwards). A failure to write never changes a decision."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(now))
    line = (f"{stamp} {caller or 'probe'} need {need:g} held {held:.1f} used {used:.1f} "
            f"live {json.dumps(live, sort_keys=True)} claims {json.dumps(claimed, sort_keys=True)} "
            f"-> {'grant' if ok else 'wait'}\n")
    try:
        with open(directory / DECISIONS_NAME, "a") as log:
            log.write(line)
    except OSError:
        pass


def idle(caller: str, directory: Path = RESERVATIONS) -> None:
    """Drop `caller`'s grant and refusal: it now waits for something other than the GPU and claims nothing until
    it asks again."""
    def update(state):
        for key in ("waiting", "granted", "largest"):
            state.get(key, {}).pop(caller, None)

    _with_state(directory, update)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=Path, required=True, help="the running pool's job file")
    parser.add_argument("--need", type=float, help="GB the probe may use (its memory cap); required unless --idle")
    parser.add_argument("--budget", type=float, default=21.5, help="GB of the card that may be in use (the pool's)")
    parser.add_argument("--wait", type=float, default=0.0, help="seconds to keep trying (0: check once)")
    parser.add_argument("--poll", type=float, default=60.0)
    parser.add_argument("--reservations", type=Path, default=RESERVATIONS,
                        help="directory of {pid, gb} files of other long jobs beside the pool")
    parser.add_argument("--order", type=Path, default=ORDER, help="the queues' priority order")
    parser.add_argument("--queue", help="the asking queue's name (default: found in the process tree)")
    parser.add_argument("--idle", action="store_true",
                        help="the asking queue waits for something other than the GPU: drop its claim and exit")
    args = parser.parse_args(argv)
    caller = args.queue.lower() if args.queue else caller_queue()
    if args.idle:
        if caller is None:
            parser.error("--idle needs a queue (run it from a queue script, or give --queue)")
        idle(caller, args.reservations)
        print(f"gpuroom: {caller} is idle (no claim until it asks again)")
        return 0
    if args.need is None:
        parser.error("--need is required")
    deadline = time.time() + args.wait
    while True:
        pool = reserved(args.jobs)
        held = pool + external(args.reservations)
        refused = held + args.need > args.budget
        used = gpu_used(refused, args.reservations)
        ok, ahead = decide(caller, args.need, held, used, args.budget, args.reservations, order(args.order),
                           running_queues(), time.time(), pool=pool, fresh=not refused)
        state = f"pool and long jobs reserve {held:.1f} GB, GPU {used:.1f} GB in use, need {args.need:.1f} GB"
        if ok:
            print(f"gpuroom: fits ({state}; asked by {caller or 'a probe'})")
            return 0
        if time.time() + args.poll > deadline:
            waits = "; waiting ahead: " + ", ".join(f"{q} {gb:g} GB" for q, gb in ahead.items()) if ahead else ""
            print(f"gpuroom: no room ({state}; asked by {caller or 'a probe'}{waits})")
            return 1
        time.sleep(args.poll)


if __name__ == "__main__":
    raise SystemExit(main())
