"""Orbit-T (E011): COSA-GS float codec trained with a learned feature-coding gauge.

    python -m gsclab.models.cosa_orbit <config> [dotlist overrides]

Extra `model.*` fields (both off = the official float codec, bit for bit):
- `orbit_rotation` (bool): code the anchor features in y = Q f with a learned orthogonal
  Q = exp(A − Aᵀ) (A starts at 0, trained with the codec networks).
- `orbit_channel_steps` (bool): one coding scale per channel of y,
  exp(log_feat_coding_scale + a_j) (a starts at 0).

In training the renderer sees f̃ = (y + u / s) Q, u ~ U(−½, ½)^C, s the per-channel coding
scales, and the rate is that of (y − μ)·s + u under COSA's factorised Gaussian, the feature
entropy head now predicting μ and σ of y. At compress time Q and s are folded into the
features (y·s/s₀), the head's mean outputs (×s/s₀) and the feature columns of the first
layer of the three render MLPs (W Qᵀ diag(s₀/s)), so the official float container and
decoder are used unchanged and nothing extra is transmitted
(docs/proposals/.../designs/ORBIT_GS.md §4.1, §5). The fold is undone after compress so
that training continues from the unfolded state.
"""
import math
import os
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.config import ModelConfig as FloatModelConfig
from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main


@dataclass
class ModelConfig(FloatModelConfig):
    orbit_rotation: bool = False
    orbit_channel_steps: bool = False


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    return cfg


RENDER_MLPS = ("mlp_opacity", "mlp_cov", "mlp_color")


class CompressedGaussianModel(FloatModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        channels = cfg.anchor_feat_channels
        self.orbit_generator = nn.Parameter(torch.zeros(channels, channels),
                                            requires_grad=cfg.orbit_rotation)
        self.orbit_log_channel_scale = nn.Parameter(torch.zeros(channels),
                                                    requires_grad=cfg.orbit_channel_steps)

    @property
    def orbit_active(self) -> bool:
        return self.cfg.orbit_rotation or self.cfg.orbit_channel_steps

    def orbit_q(self) -> torch.Tensor:
        a = self.orbit_generator
        return torch.linalg.matrix_exp(a - a.T)

    def feat_coding_scales(self) -> torch.Tensor:
        return (self.log_feat_coding_scale + self.orbit_log_channel_scale).exp() + 1e-8

    def restore_model_state(self, checkpoint):
        # COSA restores only the transmitted parameters; the gauge is not transmitted (it is folded at compress)
        # but is part of the trained state (resume, re-evaluation from final.pt)
        super().restore_model_state(checkpoint)
        state = checkpoint["model_state"]
        with torch.no_grad():
            for name in ("orbit_generator", "orbit_log_channel_scale"):
                if name in state:
                    parameter = getattr(self, name)
                    parameter.copy_(state[name].to(device=parameter.device, dtype=parameter.dtype))

    def coded_model_parameters(self):
        # Q and the channel scales are folded before compress, never transmitted
        for name, parameter in super().coded_model_parameters():
            if not name.startswith("orbit_"):
                yield name, parameter

    def training_attrs(self, rd_iteration, attr_quantization):
        attrs = super().training_attrs(rd_iteration, attr_quantization)
        if rd_iteration == 0 or not self.orbit_active:
            return attrs
        q = self.orbit_q()
        y = self.anchor_feat @ q.T
        feat = (y + attr_quantization[0] / self.feat_coding_scales()) @ q
        return (feat, *attrs[1:])

    def compute_attr_bits(self, *args):
        offset_bits, position_scaling_bits, gaussian_scaling_bits, feat_bits = super().compute_attr_bits(*args)
        if not self.orbit_active:
            return offset_bits, position_scaling_bits, gaussian_scaling_bits, feat_bits
        feat_mean, feat_scale_index, anchor_mask, feat_noise = args[6], args[7], args[9], args[12]
        residual = (self.anchor_feat @ self.orbit_q().T - feat_mean) * self.feat_coding_scales()
        if self.training:
            symbols = residual + feat_noise
        else:
            symbols, feat_scale_index = residual.round(), feat_scale_index.round()
        bits = -gaussian_log_prob(symbols, indexed_gaussian_scale(feat_scale_index)) / math.log(2.0)
        return offset_bits, position_scaling_bits, gaussian_scaling_bits, (bits.sum(1) * anchor_mask).sum()

    def folded_tensors(self):
        """Every tensor `fold_gauge` rewrites."""
        head = self.feat_context_entropy[-1]
        return [self.anchor_feat, self.orbit_generator, self.orbit_log_channel_scale, head.weight, head.bias,
                *(getattr(self, name)[0].weight for name in RENDER_MLPS)]

    @torch.no_grad()
    def fold_gauge(self):
        """Absorb Q and the channel scales so that the official codec codes exactly the same symbols."""
        channels = self.cfg.anchor_feat_channels
        q = self.orbit_q()
        d = self.feat_coding_scales() / (self.log_feat_coding_scale.exp() + 1e-8)
        self.anchor_feat.copy_((self.anchor_feat @ q.T) * d)
        head = self.feat_context_entropy[-1]
        head.weight[:channels] *= d[:, None]
        head.bias[:channels] *= d
        for name in RENDER_MLPS:
            weight = getattr(self, name)[0].weight
            weight[:, :channels] = weight[:, :channels] @ q.T / d
        self.orbit_generator.zero_()
        self.orbit_log_channel_scale.zero_()

    def compress(self) -> bytes:
        if not self.orbit_active:
            return super().compress()
        saved = [tensor.detach().clone() for tensor in self.folded_tensors()]
        self.fold_gauge()
        try:
            return super().compress()
        finally:
            with torch.no_grad():
                for tensor, value in zip(self.folded_tensors(), saved):
                    tensor.copy_(value)


def main(argv=None):
    """Train (scaffold_codec.train's main) with this model; GSCLAB_GPU_FRACTION caps the process's GPU memory."""
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    return train_main(CompressedGaussianModel, load_config)


if __name__ == "__main__":
    sys.exit(main())
