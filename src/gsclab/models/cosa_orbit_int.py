"""Orbit-T on COSA-GS's integer codec (Orbit Phase 2): the learned feature-coding gauge with QAT.

    python -m gsclab.models.cosa_orbit_int <config> [dotlist overrides]

The switches are those of gsclab.models.cosa_orbit (`orbit_rotation`, `orbit_channel_steps`) on top of
gsclab.models.cosa_int (the official int codec plus `latent_context_rounding`, E004's F2, and the
observer log); all off = the official `scaffold_codec_int`. Training is Orbit-T's (method order
Orbit -> xint -> official int -> official float): the renderer sees f̃ = (y + u/s) Q, the rate is that
of (y − μ)·s under the QAT feature head, which predicts μ and σ of y.

compress folds the gauge into the official integer container, so the official integer decoder is used
unchanged and nothing extra is transmitted:
- features: y·s/s₀, coded with the official single feature step s₀;
- the mean rows of the feature head's last QAT layer: weight, bias *and their per-channel int8 weight
  scale* ×s/s₀. The exported int8 weights and integer biases are then exactly those of the unfolded
  layer, and the per-channel requantisation multiplier carries the factor, so the integer mean output
  is s/s₀ times the unfolded one up to the multiplier's rounding (2^-31 relative);
- the feature columns of the first layer of the three fp16 render MLPs: W Qᵀ diag(s₀/s).
The fold is undone after compress so that training can continue from the unfolded state.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from scaffold_codec.train import main as train_main
from scaffold_codec_int.config import ExperimentConfig as IntExperimentConfig

from . import cosa_int, cosa_orbit


@dataclass
class ModelConfig(cosa_orbit.ModelConfig, cosa_int.ModelConfig):
    pass


@dataclass
class ExperimentConfig(IntExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    return cfg


def load_training_config(path, overrides=()):
    """`load_config` for the training entry point: also fixes where gsclab.models.cosa_int logs observers."""
    cfg = load_config(path, overrides)
    cosa_int.OUTPUT = Path(cfg.data.model_path).resolve()
    if not cfg.train.resume:
        (cosa_int.OUTPUT / "observers.jsonl").unlink(missing_ok=True)
    return cfg


class CompressedGaussianModel(cosa_orbit.CompressedGaussianModel, cosa_int.CompressedGaussianModel):
    def head_weight_quantizer(self):
        return self.feat_context_entropy[-1].weight_fake_quant

    def folded_tensors(self):
        quantizer = self.head_weight_quantizer()
        observer = quantizer.activation_post_process
        return [*super().folded_tensors(), quantizer.scale, observer.min_val, observer.max_val]

    @torch.no_grad()
    def fold_gauge(self):
        channels = self.cfg.anchor_feat_channels
        d = self.feat_coding_scales() / (self.log_feat_coding_scale.exp() + 1e-8)
        quantizer = self.head_weight_quantizer()
        observer = quantizer.activation_post_process
        assert quantizer.scale.numel() == 2 * channels, "the feature head's weight quantizer has not observed yet"
        super().fold_gauge()
        quantizer.scale[:channels] *= d.to(quantizer.scale.dtype)
        for extreme in (observer.min_val, observer.max_val):
            if extreme.numel() == 2 * channels:
                extreme[:channels] *= d.to(extreme.dtype)


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_training_config))
