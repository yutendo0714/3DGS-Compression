"""FCGS as published on a named set of scenes, by what its own coder writes: per scene the bits of the three streams that the experiments' arms change (fea, feq, geo) and of what all arms share
("side": positions by G-PCC, mask, hyperpriors), as E069's F0 runs measured FCGS's own test list (gsclab.fcgs_train mode=test, whose functions these are). Any set of
gsclab.fcgs_combined_train.plys_of: "standard" for the 13 scenes of 3DGS's public models (docs/experiments/E095_fcgs_standard_scenes.md).

    python -m gsclab.launch --exp E095 --name base/lmb0.0004 --module gsclab.fcgs_base_bits --config configs/fcgs/e095.yaml --output outputs/E095/base/lmb0.0004 -- lam=0.0004 scene_set=standard

Scenes are kept as they are measured (gsclab.scene_store): a stopped run goes on.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

from . import fcgs_bridge as fb
from . import fcgs_train as T
from . import main_memory
from .fcgs_combined_train import plys_of
from .fcgs_memory_train import load_config
from .scene_store import SceneStore

PER_MILLION = 1.0                                              # GB of main memory asked for a million Gaussians (the ply holds 0.25 GB of them, the reader a second copy)


def scenes_of(cfg: dict) -> list[Path]:
    plys = plys_of(str(cfg["scene_set"]))
    if cfg.get("scene"):
        plys = [p for p in plys if T.scene_id(p).startswith(tuple(str(cfg["scene"]).split(",")))]
    missing = [str(p) for p in plys if not p.exists()]
    assert plys and not missing, f"no scenes or missing plys {missing[:3]}"
    return plys


def measure(cfg: dict) -> dict:
    lam, plys = float(cfg["lam"]), scenes_of(cfg)
    model, extras = T.trained({"arm": "F0", "lam": lam, "seed": 0})
    fb.fcgs(gpcc=True)                                          # the shared streams are coded, not estimated
    store = SceneStore(cfg["data.model_path"], cfg, plys, [fb.FCGS_ROOT / "checkpoints" / f"checkpoint_{lam}.pkl"])
    for ply in plys:                                            # (one at a time, so that a scene is said as it is done and asks for its main memory)
        if store.has(ply):
            continue
        main_memory.wait_for(PER_MILLION * ply.stat().st_size / 248e6, f"FCGS's own bits of {T.scene_id(ply)[:12]}")
        rec = T.evaluate(model, extras, [ply], coded=True, side=True)[T.scene_id(ply)]
        store.keep(ply, rec)
        main = sum(rec[s]["coded"] for s in T.STREAMS)
        print(f"[base] {T.scene_id(ply)[:12]}: {rec['gaussians']} Gaussians, main {main / 8e6:.3f} MB, shared {sum(rec['side'].values()) / 8e6:.3f} MB, "
              f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    return {"arm": "F0", "lam": lam, "set": cfg["scene_set"], "scenes": store.records_of(plys)}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    cfg = load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    info = measure(cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
