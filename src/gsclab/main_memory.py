"""The computer's main memory is shared by all jobs, as the card is, and nothing reserves it (gsclab.gpuroom asks about the card only). When a job takes what is left, another one dies: on 2026-12-27
at 18:15, with 2 to 4 GB still available, a read of E093's head training failed ("Cannot allocate memory") beside a large scene's measurement and the production of row files. So a job whose use grows
with the scene waits here before it reads the next one, until the scene's part and a margin are available. Only where the environment asks for it: GSCLAB_RAM_MARGIN=<GB that stay free>.

What is available now is not all free: a job that has just been let through fills its part over minutes. So it states a claim (a small file in CLAIMS, gone after a reboot): how many GB it and what it
started may take beside what they held then. The next one counts off what the others' claims still owe. A claim ends with its process, or when the job asks for its next scene; a job that reads its next
scene while it works on the last one says for how long the last claim is still good (`grace`), so that no two waiting jobs hold each other up with memory that neither will take. Such a job claims
what the next scene and the last one need, never more (until 2026-12-27 21:10 what it had not taken was carried on from scene to scene: 3.0, 5.7, 9.6 GB for a job that held 2.4).

Who goes first: GSCLAB_RAM_RANK (0, the best, if it is not set). What a job is waiting for is noted beside the claims, and a job of a worse rank leaves that much as well: productions of files that
nothing waits for yet do not take the memory from a measurement, scene after scene.

    python -m gsclab.main_memory                               what is available, and what the claims owe
    python -m gsclab.main_memory state <pid> <GB>              a claim for a job that does not ask itself (a queue's script): it and what it starts will hold up to that much, now and after a restart
    python -m gsclab.main_memory drop <pid>                    ends it
    python -m gsclab.main_memory room <GB>                     for a script: the exit status is 0 if <GB> and the margin are free; nothing is claimed
    python -m gsclab.main_memory wait <pid> <GB> <what>        for a script: returns once <GB> and the margin are free, and states the claim for <pid>"""
from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
import time
from pathlib import Path

CLAIMS = Path("/dev/shm/gsclab_main_memory")


def available() -> float:
    """GB that can be had without swapping (the kernel's own estimate)."""
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1048576


def processes() -> dict[int, tuple[int, int, float]]:
    """{pid: (its parent, its start time, the GB it holds)}."""
    out, page = {}, os.sysconf("SC_PAGE_SIZE") / 2 ** 30
    for name in os.listdir("/proc"):
        if name.isdigit():
            try:
                with open(f"/proc/{name}/stat") as f:
                    fields = f.read().rsplit(")", 1)[1].split()         # (from the third field on: state, parent, ...)
                out[int(name)] = int(fields[1]), int(fields[19]), int(fields[21]) * page
            except (OSError, IndexError):
                continue                                                # (it ended meanwhile)
    return out


def held(pid: int, there: dict) -> float:
    """GB that a process and everything that it started hold."""
    children = {}
    for p, (parent, *_) in there.items():
        children.setdefault(parent, []).append(p)
    total, todo = 0.0, [pid]
    while todo:
        p = todo.pop()
        total += there[p][2]
        todo += children.get(p, [])
    return total


def owed(claim: dict, there: dict) -> float:
    """GB that a claim's job may still take; none once it has ended or its claim has run out."""
    p = there.get(claim["pid"])
    if p is None or p[1] != claim["started"] or (claim["until"] and time.time() > claim["until"]):
        return 0.0
    return max(0.0, claim["gb"] - (held(claim["pid"], there) - claim["held"]))


def claims() -> dict[int, dict]:
    out = {}
    for f in CLAIMS.glob("*.json"):
        with contextlib.suppress(OSError, ValueError, KeyError):
            c = json.loads(f.read_text())
            out[int(c["pid"])] = c
    return out


@contextlib.contextmanager
def alone():
    """One job at a time looks and states its claim."""
    CLAIMS.mkdir(parents=True, exist_ok=True)
    with open(CLAIMS / "lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def write(path: Path, content: dict) -> None:
    path.with_suffix(".tmp").write_text(json.dumps(content))
    os.replace(path.with_suffix(".tmp"), path)


def state(pid: int, gb: float, base: float | None = None, until: float | None = None, scene: float | None = None) -> None:
    """The claim of `pid`: `gb` more than `base` (what it holds now), from now on or until then; `scene`: how much of it is for what the job asked for last."""
    there = processes()
    write(CLAIMS / f"{pid}.json", {"pid": pid, "started": there[pid][1], "gb": gb, "held": held(pid, there) if base is None else base, "until": until,
                                   "scene": gb if scene is None else scene})


def drop(pid: int) -> None:
    (CLAIMS / f"{pid}.json").unlink(missing_ok=True)


def own_rank() -> int:
    return int(os.environ.get("GSCLAB_RAM_RANK") or 0)


def ahead(rank: int, there: dict) -> float:
    """GB that jobs of a better rank are waiting for."""
    total = 0.0
    for f in CLAIMS.glob("*.waits"):
        with contextlib.suppress(OSError, ValueError, KeyError):
            w = json.loads(f.read_text())
            p = there.get(w["pid"])
            if p is not None and p[1] == w["started"] and w["rank"] < rank:
                total += w["gb"]
    return total


def free(but: int | None = None, rank: int | None = None) -> float:
    """GB that no job has taken or claimed (`but`: a job's own claim is not counted off), nor waits for with a better rank than `rank` (this process's)."""
    there = processes()
    return available() - sum(owed(c, there) for pid, c in claims().items() if pid != but) - ahead(own_rank() if rank is None else rank, there)


def wait_for(gb: float, what: str, every: float = 15.0, grace: float = 0.0, pid: int | None = None) -> float:
    """Returns once `gb` and the margin are free, with the claim stated for this process (or `pid`): the seconds that took. grace: the job still works on what it asked for last, for up to so many
    seconds, and what that may still take is counted beside `gb`."""
    margin, t0, told, pid = float(os.environ.get("GSCLAB_RAM_MARGIN") or 0), time.time(), False, pid or os.getpid()
    if not margin:
        return 0.0
    note = CLAIMS / f"{pid}.waits"
    with alone():                                                       # the last claim ends here, or is good for the rest of what it was asked for (not of the claims before it)
        last, there = claims().get(pid), processes()
        rest = min(owed(last, there), last.get("scene", last["gb"])) if last and grace else 0.0
        state(pid, rest, until=t0 + grace) if rest else drop(pid)
    while True:
        with alone():
            mine, there = claims().get(pid), processes()
            rest, room = owed(mine, there) if mine else 0.0, free(but=pid)
            if room >= gb + rest + margin:
                state(pid, gb + rest, scene=gb)
                note.unlink(missing_ok=True)
                break
            write(note, {"pid": pid, "started": there[pid][1], "gb": gb + rest, "rank": own_rank()})
        if not told:
            print(f"[memory] {what} waits for {gb + rest:.1f} GB of main memory and {margin:.1f} beside it ({room:.1f} are free)", flush=True)
            told = True
        time.sleep(every)
    if told:
        print(f"[memory] {what} goes on after {time.time() - t0:.0f} s", flush=True)
    return time.time() - t0


def main(argv: list[str]) -> int:
    if not argv:
        there, names = processes(), claims()
        print(f"{available():.1f} GB available, {free():.1f} free of claims")
        for pid, c in sorted(names.items()):
            line = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:100] if pid in there else "ended"
            print(f"  {pid}: up to {c['gb']:.1f} GB beside {c['held']:.1f}, holds {held(pid, there) if pid in there else 0.0:.1f}, owes {owed(c, there):.1f}  {line}")
        for f in sorted(CLAIMS.glob("*.waits")):
            w = json.loads(f.read_text())
            if w["pid"] in there and there[w["pid"]][1] == w["started"]:
                print(f"  {w['pid']} waits for {w['gb']:.1f} GB (rank {w['rank']})")
        return 0
    if argv[0] == "state":
        with alone():
            state(int(argv[1]), float(argv[2]), base=0.0)
    elif argv[0] == "drop":
        drop(int(argv[1]))
    elif argv[0] == "room":
        return int(free() < float(argv[1]) + float(os.environ.get("GSCLAB_RAM_MARGIN") or 0))
    elif argv[0] == "wait":
        wait_for(float(argv[2]), " ".join(argv[3:]) or "a job", pid=int(argv[1]))
    else:
        raise SystemExit(__doc__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
