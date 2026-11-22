"""Warm-start screen (E040, procedure W): continue a trained COSA run for K more iterations as any float variant.

    python -m gsclab.models.warmstart <config> warm.module=<training module> warm.source=<run dir> \
        warm.iterations=<K> [the variant's overrides]
    python -m gsclab.jobs cosa --variant warm ... --overrides warm.module=gsclab.models.cosa_orbit \
        warm.source=outputs/E012/... warm.iterations=5000 model.orbit_rotation=true ...

The variant's model is built as usual, then COSA's resume path loads the source's `checkpoints/final.pt` through
`load_warm` (it replaces `scaffold_codec.train.load_resume`; the tracked COSA files are unchanged):
- every tensor of the source's state is loaded; a parameter the source does not have keeps the value the variant
  initialised it with (Orbit-T: Q = I and unit channel steps, so the coder starts as the source's, bit for bit);
- the optimiser starts empty (Adam's moments at zero) for every variant alike;
- the learning rates are those at the end of the normal schedule (the schedules are built for the source's
  iteration count, which the run continues past: every exponential schedule stays at its final value, and the
  rate and codec warm-ups are over);
- the offset mask stays as the source finalised it (no pruning after the source's last pruning iteration).
The run then trains from the source's iteration + 1 to + K and is compressed, decoded and evaluated as usual.
`launch.json` keeps `warm.module`, so the ledger and decode checks use the variant's model
(`gsclab.bitstream.model_and_config_loader`).
"""
import copy
import importlib
import json
import os
import sys
from pathlib import Path

import torch

from ..paths import ROOT

WARM_PREFIX = "warm."


def split_warm(argv: list[str]) -> tuple[dict, list[str]]:
    """({key: value} of the warm.* overrides, the other arguments)."""
    warm = {a.split("=", 1)[0][len(WARM_PREFIX):]: a.split("=", 1)[1] for a in argv if a.startswith(WARM_PREFIX)}
    return warm, [a for a in argv if not a.startswith(WARM_PREFIX)]


def target_module(overrides: list[str]) -> str:
    """The training module a warm run trains (its warm.module override)."""
    warm, _ = split_warm(overrides)
    return warm["module"]


def warm_state(model, checkpoint: dict) -> tuple[dict, list[str]]:
    """The source's checkpoint with every parameter it lacks filled in with the model's own initial value."""
    fresh = model.state_dict()
    state = dict(checkpoint["model_state"])
    added = sorted(k for k in fresh if k not in state)
    for key in added:
        state[key] = fresh[key].detach().clone()
    return {**checkpoint, "model_state": state}, added


def load_warm(model, checkpoint_path, train_cfg) -> int:
    """`scaffold_codec.train.load_resume` for procedure W: the source's state, fresh Adam, final learning rates."""
    checkpoint = torch.load(checkpoint_path, map_location=model.anchor.device, weights_only=False)
    iteration = int(checkpoint["iteration"])
    checkpoint, added = warm_state(model, checkpoint)
    model.restore_model_state(checkpoint)
    model.offset_mask_logits.requires_grad_(iteration < train_cfg.offset_mask_prune_iterations[-1])
    schedule_cfg = copy.copy(train_cfg)
    schedule_cfg.iterations = iteration                  # every schedule at its final value from here on
    model.training_setup(schedule_cfg)
    print(f"[warmstart] {checkpoint_path}: from iteration {iteration}; parameters the source lacks (kept at their "
          f"initial values): {added or 'none'}", flush=True)
    return iteration


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    warm, rest = split_warm(argv)
    source = Path(warm["source"])
    source = (source if source.is_absolute() else ROOT / source).resolve()     # the job runs in third_party/COSA-GS
    extra = int(warm["iterations"])
    checkpoint = source / "checkpoints" / "final.pt"
    iteration = int(torch.load(checkpoint, map_location="cpu", weights_only=False)["iteration"])
    output = next((Path(a.split("=", 1)[1]) for a in rest if a.startswith("data.model_path=")), None)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "warmstart.json").write_text(json.dumps(
            {"module": warm["module"], "source": str(source), "source_iteration": iteration, "iterations": extra},
            indent=1))
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    import scaffold_codec.train as cosa_train
    cosa_train.load_resume = load_warm
    module = importlib.import_module(warm["module"])
    sys.argv = [sys.argv[0], *rest, f"train.resume={checkpoint}", f"train.iterations={iteration + extra}",
                "train.eval_interval=0"]
    return module.main()


if __name__ == "__main__":
    sys.exit(main())
