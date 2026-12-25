"""One record of how the shared GPU is doing, appended to logs/gpu_health.jsonl (about half a minute; 0.5 GB of the card for
a few seconds; no part of any experiment).

Why (2026-12-25): the same five trainings and evaluations ran 2 to 6 times faster right after a reboot than right before
it, and before it nvidia-smi showed about 9.5 GB in use where the same jobs hold about 17 GB (W&B's machine records: use
of the GPU 1-4 % against 98 %, PCIe traffic up to tens of GB/s): memory the jobs hold was being moved in and out of the
card. This keeps what is needed to say when that starts and what goes with it:

- nvidia-smi over 10 s: memory in use, use, clock, power, PCIe traffic; the reservations of the running queues;
- the machine: uptime, load, memory, the largest kernel caches, a fixed loop on one CPU core, how many processes have the
  GPU device open;
- a new process on the GPU: seconds to start, the memory the driver offers it (torch.cuda.mem_get_info; since 2026-12-25
  18:45 also 40 times in 20 s: Windows gives a process a budget that moves, and freezes or pages out what is above it:
  22.5 GB offered in most records, 9.1 GB in one, next to the 9.5 GB in use of the slow days), a tiny kernel
  with a wait for it, many tiny kernels, copies to the card, a matrix product; since 2026-12-25 18:40 also 64 MB taken
  from the driver and given back, with PyTorch's usual allocator and with the jobs' (expandable segments): every refresh of
  a training's buffer does that for gigabytes (torch.cuda.empty_cache());
- the speed of the running trainings from their metrics.jsonl (steps per hour between the last two records), what their
  main threads wait for, and the dataset drive's speed.

    .venv/bin/python scripts/analysis/hand_probes/ops/gpu_health.py [--every 1800] [--no-gpu]
"""
import argparse
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "logs" / "gpu_health.jsonl"
FIELDS = ["memory.used", "memory.free", "utilization.gpu", "utilization.memory", "clocks.sm", "power.draw"]


def smi(samples: int = 10) -> dict:
    """nvidia-smi's fields (min, mean, max of one sample a second from one process) and the seconds one call takes. Few
    processes on purpose: whether asking the card often slows it down with uptime is one of the questions."""
    t = time.time()
    subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader"], capture_output=True, timeout=600)
    out = {"call_s": round(time.time() - t, 3)}
    p = subprocess.Popen(["nvidia-smi", "--query-gpu=" + ",".join(FIELDS), "--format=csv,noheader,nounits", "-lms", "1000"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    rows, end = [], time.time() + 60
    while len(rows) < samples and time.time() < end:
        cells = [c.strip() for c in p.stdout.readline().strip().split(",")]
        if len(cells) == len(FIELDS):
            rows.append([float(c) if re.fullmatch(r"-?[\d.]+", c) else float("nan") for c in cells])
    p.terminate()
    p.wait(60)
    out["samples"] = len(rows)
    for i, f in enumerate(FIELDS):
        v = sorted(r[i] for r in rows if r[i] == r[i])
        if v:
            out[f] = [round(v[0], 1), round(sum(v) / len(v), 1), round(v[-1], 1)]        # min, mean, max
    try:
        r = subprocess.run(["nvidia-smi", "dmon", "-s", "t", "-c", "5"], capture_output=True, text=True, timeout=60)
        v = [[float(x) for x in line.split()[1:3]] for line in r.stdout.splitlines()
             if line.strip() and not line.startswith("#") and "-" not in line.split()[1:3]]
        if v:
            out["pcie_rx_tx_mb_s"] = [round(sum(x[k] for x in v) / len(v)) for k in (0, 1)]
    except (subprocess.TimeoutExpired, ValueError, IndexError):
        pass
    return out


def slabs(top: int = 12) -> dict:
    """The kernel caches that hold the most memory now: {name: [objects, MB]} (a driver that keeps something for every
    call would show here)."""
    out = {}
    try:
        for line in open("/proc/slabinfo"):
            c = line.split()
            if len(c) > 4 and c[1].isdigit():
                out[c[0]] = [int(c[1]), round(int(c[2]) * int(c[3]) / 1e6, 1)]
    except OSError:
        return {}
    return dict(sorted(out.items(), key=lambda kv: -kv[1][1])[:top])


def cpu_loop() -> float:
    """Seconds of a fixed loop on one CPU core (the best of three)."""
    best = float("inf")
    for _ in range(3):
        t, x = time.perf_counter(), 0
        for i in range(3_000_000):
            x += i
        best = min(best, time.perf_counter() - t)
    return round(best, 4)


def machine() -> dict:
    mem = {k: int(v.split()[0]) for k, v in (line.split(":") for line in open("/proc/meminfo") if ":" in line)}
    opened = 0
    for p in Path("/proc").glob("[0-9]*"):
        try:
            opened += any(os.readlink(f) == "/dev/dxg" for f in (p / "fd").iterdir())
        except OSError:
            continue
    return {"uptime_h": round(float(open("/proc/uptime").read().split()[0]) / 3600, 2),
            "load": [float(x) for x in open("/proc/loadavg").read().split()[:3]],
            "gb": {k: round(mem[k] / 1048576, 2) for k in
                   ("MemFree", "MemAvailable", "Cached", "AnonPages", "Shmem", "Slab", "SUnreclaim", "PageTables")},
            "processes_with_gpu_open": opened}


def reservations() -> dict:
    out = {}
    for f in sorted((ROOT / "logs" / "gpu_reservations").glob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            r = json.loads(f.read_text())
            os.kill(int(r["pid"]), 0)
            out[f.stem] = r["gb"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return out


def speeds() -> dict:
    """Steps per hour of every process with data.model_path=<folder with metrics.jsonl>, between its last two records
    with seconds, and the age of the last one."""
    out = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        path = next((a.decode()[16:] for a in args if a.startswith(b"data.model_path=")), None)
        if path is None or b"gsclab.launch" in args:
            continue
        f = Path(path) / "metrics.jsonl"
        if not f.exists():
            continue
        with f.open("rb") as h:
            h.seek(max(0, f.stat().st_size - 20000))
            tail = h.read().decode("utf-8", "replace").splitlines()
        rec = []
        for line in tail:
            try:
                r = json.loads(line)
                if "seconds" in r and "iteration" in r:
                    rec.append(r)
            except ValueError:
                continue
        name = path.split("/outputs/")[-1]
        out[name] = {"step": rec[-1]["iteration"] if rec else None, "age_s": round(time.time() - f.stat().st_mtime)}
        if len(rec) >= 2 and rec[-1]["seconds"] > rec[-2]["seconds"]:
            out[name]["steps_per_h"] = round(3600 * (rec[-1]["iteration"] - rec[-2]["iteration"])
                                             / (rec[-1]["seconds"] - rec[-2]["seconds"]))
    return out


def waits(seconds: float = 10.0) -> dict:
    """Where the running trainings' and evaluations' main threads are, five samples a second: running (which includes
    spinning on the GPU), or the kernel function they sleep in; and their loader threads' share in the drive's reads."""
    pids = {}
    for p in Path("/proc").glob("[0-9]*"):
        try:
            args = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        path = next((a.decode()[16:] for a in args if a.startswith(b"data.model_path=")), None)
        if path and b"gsclab.launch" not in args:
            pids[p] = path.split("/outputs/")[-1]
    main, reading, n, end = {}, {}, 0, time.time() + seconds
    while time.time() < end:
        n += 1
        for p, name in pids.items():
            for t in (p / "task").glob("*"):
                try:
                    state = (t / "stat").read_text().rsplit(")", 1)[1].split()[0]
                    where = "run" if state == "R" else ((t / "wchan").read_text() or "?")
                except OSError:
                    continue
                if t.name == p.name:
                    main.setdefault(name, {}).setdefault(where, 0)
                    main[name][where] += 1
                elif where.startswith("p9_"):
                    reading[name] = reading.get(name, 0) + 1
        time.sleep(0.2)
    return {name: {**{w: round(c / n, 2) for w, c in sorted(v.items(), key=lambda kv: -kv[1])[:4]},
                   "loader_reading": round(reading.get(name, 0) / n, 2)} for name, v in main.items()}


def drive(mb: int = 32) -> dict:
    """Reading from the dataset drive (9p): one lookup in ms and MB/s, on a random scene file at a random place."""
    root = Path("/datasets/DL3DV-GS-960P/3DGS/5K")
    try:
        f = root / random.choice(sorted(os.listdir(root))) / "point_cloud/iteration_30000/point_cloud.ply"
        t = time.perf_counter()
        size = f.stat().st_size
        look = time.perf_counter() - t
        with open(f, "rb", buffering=0) as h:
            h.seek(random.randrange(max(1, size - mb * 2 ** 20)))
            t, got = time.perf_counter(), 0
            while got < mb * 2 ** 20 and (b := h.read(4 * 2 ** 20)):
                got += len(b)
        return {"stat_ms": round(1e3 * look, 1), "read_mb_s": round(got / 1e6 / (time.perf_counter() - t), 1)}
    except OSError as e:
        return {"error": repr(e)[:200]}


PROBE = """
import json, time
t0 = time.time()
import torch
out = {"import_s": round(time.time() - t0, 1)}
t = time.time(); x = torch.ones(8, device="cuda"); torch.cuda.synchronize(); out["start_s"] = round(time.time() - t, 2)
free, total = torch.cuda.mem_get_info(); out["driver_free_total_gb"] = [round(free / 2**30, 2), round(total / 2**30, 2)]
offered = []                                   # the same number twice a second for 20 s: Windows' memory budget moves
for _ in range(40):
    offered.append(round(torch.cuda.mem_get_info()[0] / 2**30, 1)); time.sleep(0.5)
out["driver_free_20s_gb"] = {str(v): offered.count(v) for v in sorted(set(offered))}
def timed(f, n):
    v = []
    for _ in range(n):
        t = time.perf_counter(); f(); v.append(time.perf_counter() - t)
    v.sort(); return [round(1e3 * v[len(v) // 2], 3), round(1e3 * v[int(0.9 * len(v))], 3)]      # ms: median, 90 %
out["tiny_wait_ms"] = timed(lambda: float(x.add_(1)[0]), 200)
def many():
    for _ in range(500): x.add_(1)
    torch.cuda.synchronize()
out["tiny500_ms"] = timed(many, 5)
h = torch.ones(16 * 2**20)
out["copy64mb_ms"] = timed(lambda: (h.to("cuda"), torch.cuda.synchronize()), 9)
a = torch.randn(2048, 2048, device="cuda")
def mm():
    b = a
    for _ in range(20): b = (a @ b) * 1e-3
    torch.cuda.synchronize()
out["matmul2048x20_ms"] = timed(mm, 5)
def churn():
    y = torch.empty(16 * 2**20, device="cuda"); del y; torch.cuda.empty_cache()
out["alloc_free64mb_ms"] = timed(churn, 20)
torch.cuda.memory._set_allocator_settings("expandable_segments:True")                 # as the jobs run
out["map_unmap64mb_ms"] = timed(churn, 20)
print(json.dumps(out))
"""


def fresh_process(python: str) -> dict:
    try:
        r = subprocess.run([python, "-c", PROBE], capture_output=True, text=True, timeout=600)
        return json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {"error": r.stderr[-300:]}
    except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
        return {"error": repr(e)[:300]}


def record(gpu: bool) -> dict:
    r = {"at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()), **machine(), "cpu_loop_s": cpu_loop(),
         "slab_top": slabs(), "smi": smi(), "reservations": reservations(), "speeds": speeds(), "waits": waits(), "drive": drive()}
    used = r["smi"].get("memory.used")
    if gpu and used and used[2] < 22000:                # not when the card is nearly full
        r["fresh"] = fresh_process(str(ROOT / ".venv" / "bin" / "python"))
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--every", type=float, default=0.0, help="seconds between records; 0: one record")
    p.add_argument("--no-gpu", action="store_true", help="leave out the new process on the GPU")
    a = p.parse_args()
    while True:
        t = time.time()
        r = record(not a.no_gpu)
        with OUT.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(json.dumps(r), flush=True)
        if a.every <= 0:
            return
        time.sleep(max(60.0, a.every - (time.time() - t)))


if __name__ == "__main__":
    main()
