"""An E069 arm (gsclab.fcgs_train's network as its checkpoint left it) on a held-out draw: every part of every scene,
the ideal bits and the bits FCGS's arithmetic coder writes, per scene and stream. The no-token reference of E077's
phase 2 (FM on heldout100b; docs/experiments/E077_fcgs_part_token.md), usable for the later FCGS notes' phase 2.

gsclab.fcgs_train is not changed: its mode=test reads only the 100 official test scenes, and E069's test runs use it
while they run. This module calls its `trained` and `evaluate` as they are (the same network, the same coder, the
same per-scene sums), only on another list of scenes. Runs under gsclab.launch:

    python -m gsclab.launch --exp E077 --name phase2/lmb0.0004/FM_seed0 --module gsclab.fcgs_train_heldout \
        --config <abs path>/configs/fcgs/e069.yaml --output outputs/E077/phase2/lmb0.0004/FM_seed0 --no-ledger \
        -- arm=FM lam=0.0004 seed=0 scene_set=configs/fcgs/heldout100b.json \
           checkpoint=<abs path>/outputs/E069/lmb0.0004/FM_seed0_80k/checkpoint.pt

Overrides: scene_set (a draw's file, relative to the repository; gsclab.dl3dv_gs_heldout's format), coded (default
true), limit (the first scenes only; the trial).
"""
import json
import os
import sys
from pathlib import Path

import torch

from .dl3dv_gs_heldout import plys
from .fcgs_train import evaluate, load_config, trained
from .paths import ROOT
from .scene_store import SceneStore


def scene_list(cfg: dict) -> list[Path]:
    scenes = plys(ROOT / cfg["scene_set"])
    return scenes[: int(cfg["limit"])] if cfg.get("limit") else scenes


def run(cfg: dict) -> dict:
    scenes = scene_list(cfg)
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"scenes missing: {missing}"
    model, extras = trained(cfg)
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [cfg["checkpoint"]] if cfg.get("checkpoint") else [])
    return {"arm": cfg["arm"], "lam": float(cfg["lam"]), "seed": int(cfg["seed"]), "checkpoint": cfg.get("checkpoint"),
            "scene_set": cfg["scene_set"],
            "scenes": evaluate(model, extras, scenes, coded=bool(cfg.get("coded", True)), store=store),
            "scenes_kept_from_earlier_attempts": store.reused}


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues)."""
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    info = run(cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
