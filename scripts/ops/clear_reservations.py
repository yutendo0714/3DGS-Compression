"""Reservations on the card whose jobs are gone (written before the machine's start, or by a process that no longer lives) are taken away: after a restart of the machine they would hold room for nobody."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from gsclab import gpuroom as G  # noqa: E402

started = G._start_time(1)
for f in sorted(G.RESERVATIONS.glob("[!_]*.json")):
    entry = json.loads(f.read_text())
    if f.stat().st_mtime < started or not G.alive(int(entry["pid"])):
        print(f"stale reservation removed: {f.name} {entry}", flush=True)
        f.unlink()
