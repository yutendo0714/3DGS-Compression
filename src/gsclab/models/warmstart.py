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

Three settings added for E052 (docs/experiments/E052_end_of_training.md); their defaults are E040's procedure:
- `warm.optimizer=keep` also loads the source's Adam state (both moments), as COSA's own `train.resume` does; it
  needs the source's own model (no parameter added). Default `fresh` (Adam's moments at zero).
- `warm.anneal=r` multiplies every group's learning rate by r ** ((t - t0) / K) at iteration t (t0: the source's
  iteration), so K iterations on it is r times the final value. Default 1 (the final values throughout).
- `warm.eval_interval=n` evaluates on the test views (compressed to a real bitstream and decoded) every n
  iterations; the final evaluation is made as always. Default 0 (none).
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
OPTIMIZERS = ("fresh", "keep")
OPTIONS = {"optimizer": "fresh", "anneal": 1.0, "iterations": 0}    # set by main before COSA's resume path runs


def anneal_factor(iteration: int, start: int, iterations: int, ratio: float) -> float:
    """warm.anneal's factor on the learning rates at `iteration`: 1 at the source's iteration `start`, `ratio`
    `iterations` later (exponential in between, held outside)."""
    if ratio == 1.0 or iterations <= 0:
        return 1.0
    return ratio ** (min(max(iteration - start, 0), iterations) / iterations)


def anneal(model, start: int, iterations: int, ratio: float) -> None:
    """Make the model's update_learning_rate (called once per iteration by COSA's loop) also multiply every
    group's learning rate by anneal_factor."""
    update = model.update_learning_rate

    def annealed(iteration, rd_iteration):
        update(iteration, rd_iteration)
        factor = anneal_factor(iteration, start, iterations, ratio)
        for group in model.optimizer.param_groups:
            group["lr"] *= factor

    model.update_learning_rate = annealed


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
    """`scaffold_codec.train.load_resume` for procedure W: the source's state, fresh Adam (or the source's, with
    warm.optimizer=keep), final learning rates (annealed with warm.anneal)."""
    checkpoint = torch.load(checkpoint_path, map_location=model.anchor.device, weights_only=False)
    iteration = int(checkpoint["iteration"])
    checkpoint, added = warm_state(model, checkpoint)
    model.restore_model_state(checkpoint)
    model.offset_mask_logits.requires_grad_(iteration < train_cfg.offset_mask_prune_iterations[-1])
    schedule_cfg = copy.copy(train_cfg)
    schedule_cfg.iterations = iteration                  # every schedule at its final value from here on
    model.training_setup(schedule_cfg)
    if OPTIONS["optimizer"] == "keep":
        if added:
            raise ValueError(f"warm.optimizer=keep needs the source's own model; the source lacks {added}")
        model.optimizer.load_state_dict(checkpoint["optimizer_state"])
    if OPTIONS["anneal"] != 1.0:
        anneal(model, iteration, OPTIONS["iterations"], OPTIONS["anneal"])
    print(f"[warmstart] {checkpoint_path}: from iteration {iteration}; parameters the source lacks (kept at their "
          f"initial values): {added or 'none'}; Adam: {OPTIONS['optimizer']}; learning rates x "
          f"{OPTIONS['anneal']:g} over {OPTIONS['iterations']} iterations", flush=True)
    return iteration


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    warm, rest = split_warm(argv)
    source = Path(warm["source"])
    source = (source if source.is_absolute() else ROOT / source).resolve()     # the job runs in third_party/COSA-GS
    extra = int(warm["iterations"])
    optimizer = warm.get("optimizer", "fresh")
    if optimizer not in OPTIMIZERS:
        raise SystemExit(f"warm.optimizer={optimizer}: one of {OPTIMIZERS}")
    ratio = float(warm.get("anneal", 1.0))
    if not 0.0 < ratio <= 1.0:
        raise SystemExit(f"warm.anneal={ratio}: a factor in (0, 1]")
    eval_interval = int(warm.get("eval_interval", 0))
    OPTIONS.update(optimizer=optimizer, anneal=ratio, iterations=extra)
    checkpoint = source / "checkpoints" / "final.pt"
    iteration = int(torch.load(checkpoint, map_location="cpu", weights_only=False)["iteration"])
    output = next((Path(a.split("=", 1)[1]) for a in rest if a.startswith("data.model_path=")), None)
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        (output / "warmstart.json").write_text(json.dumps(
            {"module": warm["module"], "source": str(source), "source_iteration": iteration, "iterations": extra,
             "optimizer": optimizer, "anneal": ratio, "eval_interval": eval_interval}, indent=1))
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    import scaffold_codec.train as cosa_train
    cosa_train.load_resume = load_warm
    module = importlib.import_module(warm["module"])
    sys.argv = [sys.argv[0], *rest, f"train.resume={checkpoint}", f"train.iterations={iteration + extra}",
                f"train.eval_interval={eval_interval}"]
    return module.main()


if __name__ == "__main__":
    sys.exit(main())
