"""E084 (docs/experiments/E084_fcgs_memory_form.md), descriptive only (no reading uses it): each phase-1 run's
learning curve per stream, from gsclab.fcgs_memory_train's metrics.jsonl (outputs/E084/phase1/lmb0.0004/<run>/).

Written 2026-12-16 after M seed 0's feq memory started only at ~7,000 steps (the note's 04:26 entry): a start that
differs between arms or seeds would mix into phase 1's arm comparisons, so the phase-1 description lays the curves
side by side. This module is separate from gsclab.analysis.fcgs_memory_form (the readings the queue runs), which is
left as it was registered.

Per run and stream: the batch saving against FM (the training log's saving_<stream>, %) at a few steps, and the
start: the first logged step from which the mean of that record and the next WINDOW - 1 records is at least START %.
The dev curve (test_dev_saving: the first part of dev's first 5 scenes, ideal bits) at the steps it was measured.

    python -m gsclab.analysis.fcgs_memory_curves            # a markdown table on stdout
"""
import json
from pathlib import Path

from ..paths import OUTPUTS

PHASE1 = OUTPUTS / "E084" / "phase1" / "lmb0.0004"
STREAMS = ("fea", "feq", "geo")
STEPS = (500, 1000, 2000, 5000, 10000, 15000, 20000, 30000, 40000)
START = 0.5          # %, the batch saving a stream must hold to count as started
WINDOW = 5           # records (the log writes one every 100 steps: 500 steps)


def records(run: Path) -> tuple[list, list]:
    """(training records with per-stream savings, dev records) of a run's metrics.jsonl, in step order."""
    f = run / "metrics.jsonl"
    rows = [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []
    train = sorted((r for r in rows if "saving_fea" in r), key=lambda r: r["iteration"])
    dev = sorted((r for r in rows if "test_dev_saving" in r), key=lambda r: r["iteration"])
    return train, dev


def start_step(train: list, stream: str, start: float = START, window: int = WINDOW) -> int | None:
    """The first logged step from which the mean saving over `window` records is >= `start` % (None: never)."""
    s = [r[f"saving_{stream}"] for r in train]
    for i in range(len(s) - window + 1):
        if sum(s[i:i + window]) / window >= start:
            return train[i]["iteration"]
    return None


def at(train: list, stream: str, step: int) -> float | None:
    """The saving of the last record at or before `step` (None: the run has not reached it)."""
    last = None
    for r in train:
        if r["iteration"] > step:
            break
        last = r
    if last is None or train[-1]["iteration"] < step:
        return None
    return last[f"saving_{stream}"]


def table(root: Path = PHASE1) -> str:
    runs = sorted(p for p in root.iterdir() if (p / "metrics.jsonl").exists()) if root.exists() else []
    out = ["| run | stream | start（回） | " + " | ".join(f"{s:,}回" for s in STEPS) + " |",
           "|---|---|---|" + "---|" * len(STEPS)]
    devs = []
    for run in runs:
        train, dev = records(run)
        if not train:
            continue
        for s in STREAMS:
            cells = [at(train, s, k) for k in STEPS]
            st = start_step(train, s)
            out.append(f"| {run.name} | {s} | {'—' if st is None else f'{st:,}'} | "
                       + " | ".join("" if c is None else f"{c:.2f}%" for c in cells) + " |")
        if dev:
            devs.append(f"- {run.name}：" + "、".join(f"{r['iteration']:,}回で{r['test_dev_saving']:.3f}%" for r in dev))
    text = "\n".join(out)
    if devs:
        text += "\n\ndevの最初の5シーンの最初の部分（理想のビット、FMに対する節約）：\n" + "\n".join(devs)
    return text


if __name__ == "__main__":
    print(table())
