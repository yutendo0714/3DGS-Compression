"""Let a hand probe give way to the queues: a queue whose job ends drops its file in logs/gpu_reservations/ and waits for
room for the next one, which the probe's own reservation may take. A probe that keeps its finished pieces asks between
pieces:

    way = GiveWay(own="my_probe")          # remembers the queues that hold a reservation now
    for piece in pieces:
        way.check()                        # one of them has let go: exit 75 (patient_run.sh starts the probe again later)
        ...
"""
import json
import os
import sys
from pathlib import Path

FOLDER = Path(__file__).resolve().parents[4] / "logs" / "gpu_reservations"
ORDER = Path(__file__).resolve().parents[4] / "configs" / "gpu_order.txt"
AGAIN = 75                                  # EX_TEMPFAIL


def queues(path: Path = ORDER) -> set[str]:
    """The queues' names (gsclab.gpuroom.order; this file imports nothing of the project's)."""
    names = (line.split("#", 1)[0].strip().lower() for line in path.read_text().splitlines())
    return {n for n in names if n}


def holding(folder: Path = FOLDER) -> set[str]:
    """The queues whose reservation belongs to a live process. Other hand probes' reservations do not count (2026-12-25:
    a probe gave way because another one had ended)."""
    out, known = set(), queues()
    for f in folder.glob("*.json"):
        if f.name.startswith("_") or f.stem not in known:
            continue
        try:
            pid = int(json.loads(f.read_text())["pid"])
        except (OSError, ValueError, KeyError):
            continue                        # being written or removed
        if os.path.exists(f"/proc/{pid}"):
            out.add(f.stem)
    return out


class GiveWay:
    def __init__(self, own: str, folder: Path = FOLDER):
        self.folder = folder
        self.queues = holding(folder) - {own}

    def gone(self) -> list[str]:
        """The queues that let go since (a training asks, saves its state and exits with AGAIN by itself)."""
        return sorted(self.queues - holding(self.folder))

    def check(self) -> None:
        gone = self.gone()
        if gone:
            print(f"giving way: {', '.join(gone)} let go of the card", flush=True)
            sys.exit(AGAIN)
