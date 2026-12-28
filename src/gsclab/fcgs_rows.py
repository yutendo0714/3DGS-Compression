"""gsclab.fcgs_combined_train mode=rows (the row files that the heads learn from), with as little of the main memory as a scene's rows need, and only once it is there.

A training scene gives the rows of one drawn part; their candidates may lie in every part before it, so those wait in memory with it. Until 2026-12-28 they waited as FCGS computes with them (3.0 GB for a
scene that draws its first part and 2.5 more for each part before the drawn one: 18 for the seventh), the next scene was read while the card worked on the last one, and the wait for its memory counted
both. Now

- a part is put away small once FCGS has seen it (gsclab.fcgs_compact: the same bits in a third of the memory);
- of a training scene only the parts up to the drawn one are read;
- a scene is asked for (gsclab.main_memory: the environment names the margin) and read when the one before it is done: reading is short now, and one scene's memory is asked for at a time.

The scenes that need the least memory come first, so that a large one waits for room when little else is left to do. What it writes is the same, byte for byte (E092's note, 2026-12-28): a scene's part and
rows come from a generator of its own.

Usage: python -m gsclab.fcgs_rows <config> mode=rows ... (as fcgs_combined_train)"""
from __future__ import annotations

import threading
import time
from collections import deque

from . import fcgs_combined_train as CT
from . import fcgs_error_train as ET
from . import fcgs_lean as lean
from . import fcgs_scene_errors as SE
from . import fcgs_train as T
from . import main_memory
from .fcgs_bridge import STEP
from .fcgs_compact import Bank, Compact, bank_view, first_gaussians, stream_view

FIRST, FURTHER = 2.8, 1.3                                              # GB beside what the process holds already: a scene that draws its first part, and each part before the drawn one (2026-12-28: 3.5
                                                                       # for the second part, 6.0 for the fourth)
FILES, DRAWN, config = ET.row_files, SE.drawn_rows, {}
order, done, over = deque(), threading.Event(), threading.Event()      # the last parts of the scenes that are read and not done; the scene before the next one is done; there will be no next one


class Small:
    """fcgs_lean for make_rows and drawn_rows: what is parked is put away small, and a stream's view has that stream's tables only."""

    model, stream_view = None, staticmethod(stream_view)

    def __getattr__(self, name: str):
        return getattr(lean, name)

    def prepared(self, model, *a, **k) -> dict:
        self.model = model
        return lean.prepared(model, *a, **k)

    def parked(self, p: dict) -> Compact:
        return Compact(self.model, lean.parked(p))


def parts(ply) -> int:
    return -(-int((ply.stat().st_size - 1500) / 248) // STEP)          # (62 floats a Gaussian; the header is below 1,500 bytes)


def last_part(ply) -> int:
    """The last part of a scene that its row files need: dev's scenes give all their parts, a training scene the one that is drawn."""
    return parts(ply) - 1 if config["split"] == "dev" else ET.draw_of(int(config["seed"]), T.scene_id(ply), parts(ply))[0]


def row_files(cfg: dict, split: str) -> list:
    return sorted(FILES(cfg, split), key=lambda f: last_part(f[1]))


def held_most() -> float:
    """GB: the most that this process held since the last call."""
    with open("/proc/self/status") as f:
        got = next(int(line.split()[1]) for line in f if line.startswith("VmHWM"))
    with open("/proc/self/clear_refs", "w") as f:
        f.write("5")
    return got * 1024 / 1e9


def parts_of(ply, device: str) -> tuple:
    """The scene's Gaussians up to the last part that is needed, and how many parts it has (make_rows's reading thread)."""
    done.wait()
    done.clear()
    if over.is_set():
        raise RuntimeError("the production has ended")
    if order:
        time.sleep(2)                                                   # (make_rows lets the last scene go)
        order.popleft()
    before, last = held_most(), last_part(ply)
    main_memory.wait_for(FIRST + FURTHER * last, f"{T.scene_id(ply)[:12]} (its part {last + 1})")
    t0 = time.time()
    xyz, fea = first_gaussians(ply, (last + 1) * STEP)
    print(f"[read] {T.scene_id(ply)[:12]}: {len(xyz)} rows in {time.time() - t0:.0f} s; the most held for the scene before it: {before:.1f} GB", flush=True)
    order.append(last)
    return xyz, fea, parts(ply)


def drawn_rows(model, extras: dict, heads: dict, scene: list, frames: list, part: int, *rest, **more) -> dict:
    out = DRAWN(model, extras, heads, scene, frames, part, *rest, **more)
    if part == order[0]:
        done.set()
    return out


def main(argv: list[str]) -> int:
    config.update(T.load_config(argv[0], argv[1:]))
    assert config["mode"] == "rows" and not config.get("rows_from"), config["mode"]
    CT.parts_of, ET.row_files, SE.drawn_rows, SE.bank_view, SE.SM.Bank = parts_of, row_files, drawn_rows, bank_view, Bank
    CT.lean = SE.lean = Small()
    order.clear()
    over.clear()
    done.set()
    try:
        return CT.main(argv)
    finally:
        over.set()
        done.set()                                                      # (a reader that waits for the end of a scene that failed: the exit waits for the reader)


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
