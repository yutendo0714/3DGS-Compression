"""COSA-GS int codec with research switches (defaults = official `scaffold_codec_int`).

    python -m gsclab.models.cosa_int <config> [dotlist overrides]

Extra `model.*` fields:
- `observer_log_every` (int, 0 = off): every N iterations append the activation
  fake-quant ranges of the entropy networks, the latent coding scale and |latent|
  statistics to `<model_path>/observers.jsonl` (read-only; does not change training).
"""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from scaffold_codec.train import main as train_main
from scaffold_codec_int.config import ExperimentConfig as IntExperimentConfig
from scaffold_codec_int.config import ModelConfig as IntModelConfig
from scaffold_codec_int.model import ENTROPY_MODULES
from scaffold_codec_int.model import CompressedGaussianModel as IntModel
from scaffold_codec_int.qat import QATLinear


@dataclass
class ModelConfig(IntModelConfig):
    observer_log_every: int = 0


@dataclass
class ExperimentConfig(IntExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


OUTPUT: Path | None = None


def load_config(path, overrides=()):
    global OUTPUT
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    OUTPUT = Path(cfg.data.model_path).resolve()
    if not cfg.train.resume:
        (OUTPUT / "observers.jsonl").unlink(missing_ok=True)
    return cfg


def activation_ranges(model) -> dict[str, list[float]]:
    """min, max and int8 step of every entropy-network input quantizer."""
    ranges = {}
    for name in ENTROPY_MODULES:
        for module_name, module in getattr(model, name).named_modules():
            if isinstance(module, QATLinear):
                fake_quant = module.activation_fake_quant
                observer = fake_quant.activation_post_process
                ranges[f"{name}.{module_name}"] = [
                    observer.min_val.item(), observer.max_val.item(), fake_quant.scale.item()]
    return ranges


class CompressedGaussianModel(IntModel):
    def update_learning_rate(self, iteration, rd_iteration):
        super().update_learning_rate(iteration, rd_iteration)
        every = self.cfg.observer_log_every
        if every and iteration % every == 0 and OUTPUT is not None:
            self.log_observers(iteration)

    @torch.no_grad()
    def log_observers(self, iteration):
        latent = self.anchor_latents.abs()
        record = {
            "iteration": iteration,
            "anchor_latent_coding_scale": (self.log_anchor_latent_coding_scale.exp() + 1e-8).item(),
            "latent_abs_mean": latent.mean(0).tolist(),
            "latent_abs_max": latent.amax(0).tolist() if latent.numel() else [],
            "activation": activation_ranges(self),
        }
        with open(OUTPUT / "observers.jsonl", "a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
