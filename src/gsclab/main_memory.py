"""The computer's main memory is shared by all jobs, as the card is, and nothing reserves it (gsclab.gpuroom asks about the card only). When a job takes what is left, another one dies: on 2026-12-27
at 18:15, with 2 to 4 GB still available, a read of E093's head training failed ("Cannot allocate memory") beside a large scene's measurement and the production of row files. So a job whose use grows
with the scene waits here before it reads the next one, until the scene's part and a margin are available. Only where the environment asks for it: GSCLAB_RAM_MARGIN=<GB that stay free>."""
from __future__ import annotations

import os
import time


def available() -> float:
    """GB that can be had without swapping (the kernel's own estimate)."""
    with open("/proc/meminfo") as f:
        return next(int(line.split()[1]) for line in f if line.startswith("MemAvailable")) / 1048576


def wait_for(gb: float, what: str, every: float = 15.0) -> float:
    """Returns once `gb` and the margin are available: the seconds that took."""
    margin, t0 = float(os.environ.get("GSCLAB_RAM_MARGIN") or 0), time.time()
    if margin and available() < gb + margin:
        print(f"[memory] {what} waits for {gb:.1f} GB of main memory and {margin:.1f} beside it ({available():.1f} are available)", flush=True)
        while available() < gb + margin:
            time.sleep(every)
        print(f"[memory] {what} goes on after {time.time() - t0:.0f} s", flush=True)
    return time.time() - t0
