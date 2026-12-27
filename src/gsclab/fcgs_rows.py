"""gsclab.fcgs_combined_train mode=rows (the row files that the heads learn from), each scene read only once the main memory has room for it (gsclab.main_memory: the environment names the margin). The
parts before a training scene's drawn one wait in memory with it, and one scene is read ahead: on 2026-12-27 the process held 4.5 GB where the first part is drawn, 7.5 for the second and 13 for the
fourth. What it writes is the same: a scene's part and rows come from a generator of its own.

Usage: python -m gsclab.fcgs_rows <config> mode=rows ... (as fcgs_combined_train)"""
from __future__ import annotations

from . import fcgs_combined_train as CT
from . import fcgs_error_train as ET
from . import fcgs_train as T
from . import main_memory

FIRST, FURTHER = 3.0, 2.5                                              # GB beside what the process holds already: a scene that draws its first part, and each part before the drawn one
READ, config = CT.parts_of, {}


def parts_of(ply, device: str = "cuda") -> tuple:
    count = -(-int((ply.stat().st_size - 1500) / 248) // 1000000)      # (62 floats a Gaussian; the header is below 1,500 bytes)
    last = count - 1 if config["split"] == "dev" else ET.draw_of(int(config["seed"]), T.scene_id(ply), count)[0]
    main_memory.wait_for(FIRST + FURTHER * last, f"{T.scene_id(ply)[:12]} (its part {last + 1})")
    return READ(ply, device)


def main(argv: list[str]) -> int:
    config.update(T.load_config(argv[0], argv[1:]))
    assert config["mode"] == "rows", config["mode"]
    CT.parts_of = parts_of
    return CT.main(argv)


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
