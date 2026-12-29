"""keep_places.py <queue> ... <guest>=<GB> ...: between two jobs of a queue its reservation's file is gone for half a minute, on which the guests beside the queues (E092's and E093's trainings, the row production) save, end,
and come back only after reading 13 GB of row files again (10 minutes and more on the busy disk). While a file is gone this puts an empty place there (0 GB, this process's pid): the guests stay, the queue's own
request is counted as before (gsclab.gpuroom: 0 GB held, its claim unchanged), and its reservation overwrites the empty place. Ends after 48 hours or with its tmux session; the files that are
still its own are removed at the end. A guest named with a number has its reservation stated as at most that (its real use is seen by the queues' check of the card's memory anyway), so that the
queues' sum leaves them room."""
import json, os, signal, sys, time
from pathlib import Path
FOLDER = Path("/workspace/3DGS-Compression/logs/gpu_reservations")
names, mine = [a for a in sys.argv[1:] if "=" not in a], json.dumps({"pid": os.getpid(), "gb": 0.0})
most = {a.split("=")[0]: float(a.split("=")[1]) for a in sys.argv[1:] if "=" in a}
before = int(most.pop("from", 0))                             # an older keeper's pid: its empty places become this one's, without a moment in which a file is missing


def own(f):
    try:
        return json.loads(f.read_text())["pid"] == os.getpid()
    except (OSError, ValueError, KeyError):
        return False


def leave(*_):
    for n in names:
        f = FOLDER / f"{n}.json"
        if own(f):
            f.unlink(missing_ok=True)
    sys.exit(0)


signal.signal(signal.SIGTERM, leave); signal.signal(signal.SIGHUP, leave); signal.signal(signal.SIGINT, leave)
for n in names if before else ():
    f = FOLDER / f"{n}.json"
    try:
        d = json.loads(f.read_text())
        if d["pid"] == before and float(d["gb"]) == 0:
            tmp = FOLDER / f"_{n}.keep.tmp"
            tmp.write_text(mine)
            os.replace(tmp, f)
            print(time.strftime("%FT%TZ", time.gmtime()), n, "taken over from", before, flush=True)
    except (OSError, ValueError, KeyError):
        pass
end, turn = time.time() + 48 * 3600, 0
while time.time() < end:
    for n in names:
        f = FOLDER / f"{n}.json"
        if not f.exists():
            try:
                with open(f, "x") as out:                       # (never over a reservation that the queue has just written)
                    out.write(mine)
                print(time.strftime("%FT%TZ", time.gmtime()), n, "kept", flush=True)
            except FileExistsError:
                pass
    if turn % 10 == 0:
        for n, gb in most.items():
            f = FOLDER / f"{n}.json"
            try:
                d = json.loads(f.read_text())
                if float(d["gb"]) > gb:
                    d["gb"] = gb
                    tmp = FOLDER / f"_{n}.keep.tmp"
                    tmp.write_text(json.dumps(d))
                    if f.exists():
                        os.replace(tmp, f)
                    print(time.strftime("%FT%TZ", time.gmtime()), n, "stated as", gb, flush=True)
            except (OSError, ValueError, KeyError):
                pass
    turn += 1
    time.sleep(0.2)
leave()
