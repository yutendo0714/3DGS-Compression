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
AGAIN = 75                                  # EX_TEMPFAIL


def holding(folder: Path = FOLDER) -> set[str]:
    """The names whose reservation belongs to a live process."""
    out = set()
    for f in folder.glob("*.json"):
        if f.name.startswith("_"):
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

    def check(self) -> None:
        gone = self.queues - holding(self.folder)
        if gone:
            print(f"giving way: {', '.join(sorted(gone))} let go of the card", flush=True)
            sys.exit(AGAIN)
