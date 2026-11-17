"""Orbit-L and the KLT-started rotation (E021): COSA-GS float codec with the full linear coding gauge.

    python -m gsclab.models.cosa_orbit_gl <config> [dotlist overrides]

Extra `model.*` field (all off = the official float codec, bit for bit; the fields of
`gsclab.models.cosa_orbit` and `gsclab.models.cosa_orbit_klt` keep their meaning):
- `orbit_linear` (bool): code the anchor features in z = M f with a learned invertible M = exp(G)
  (G a general C × C matrix, starts at 0, trained with the codec networks) and COSA's single feature
  step 1/s₀. M holds a rotation, per-channel scales and non-orthogonal mixing, so `orbit_rotation` and
  `orbit_channel_steps` must stay off. With `orbit_klt`, M = exp(G) B₀ (starts at the KLT).

This module also allows `orbit_klt` together with `orbit_rotation` (and `orbit_channel_steps`), which
`gsclab.models.cosa_orbit_klt` forbids: Orbit-T's Q = exp(A − Aᵀ) B₀, i.e. the learned rotation starts at
the KLT of the Scaffold-GS features instead of the identity (the follow-up E020's rule names).

Why the full linear group: the first layer of the three render MLPs reads the features linearly, so any
invertible M folds into it (W ← W M⁻¹) and the official decoder renders the same image. Orbit-T used only
rotations and per-channel scales (M = diag(d) Q). With a rate set by the residual covariance C in the coded
coordinates and a distortion weighted by the renderer's sensitivity S ≈ E[JᵀJ], the high-rate optimum
wants M C Mᵀ diagonal and M⁻ᵀ S M⁻¹ ∝ I at once, which diag(d) Q reaches only when C and S commute.

In training the renderer sees f̃ = f + M⁻¹ u / s₀ (u ~ U(−½, ½)^C: the decoded z + u/s₀ mapped back),
the rate is that of (z − μ)·s₀ + u under COSA's factorised Gaussian, the feature head predicting μ and σ
of z. At compress time the features become z and the feature columns of the first layer of the three
render MLPs W M⁻¹; the head already predicts z and is unchanged. Nothing extra is transmitted; the fold
is undone after compress so that training continues from the unfolded state.
"""
import math
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main

from . import cosa_orbit_klt
from .cosa_orbit import RENDER_MLPS


@dataclass
class ModelConfig(cosa_orbit_klt.ModelConfig):
    orbit_linear: bool = False


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    m = cfg.model
    assert not (m.orbit_linear and (m.orbit_rotation or m.orbit_channel_steps)), \
        "M = exp(G) already holds the rotation and the channel scales"
    return cfg


class CompressedGaussianModel(cosa_orbit_klt.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        channels = cfg.anchor_feat_channels
        self.orbit_linear_generator = nn.Parameter(torch.zeros(channels, channels),
                                                   requires_grad=cfg.orbit_linear)

    @property
    def orbit_active(self) -> bool:
        return super().orbit_active or self.cfg.orbit_linear

    def orbit_m(self) -> torch.Tensor:
        """M of the coded coordinates z = M f (rows: z = f Mᵀ)."""
        m = torch.linalg.matrix_exp(self.orbit_linear_generator)
        return m @ self.orbit_klt_basis if self.cfg.orbit_klt else m

    def restore_model_state(self, checkpoint):
        super().restore_model_state(checkpoint)
        state = checkpoint["model_state"]
        if "orbit_linear_generator" in state:
            with torch.no_grad():
                self.orbit_linear_generator.copy_(state["orbit_linear_generator"].to(self.orbit_linear_generator.device))

    def training_attrs(self, rd_iteration, attr_quantization):
        if not self.cfg.orbit_linear:
            return super().training_attrs(rd_iteration, attr_quantization)
        attrs = FloatModel.training_attrs(self, rd_iteration, attr_quantization)
        if rd_iteration == 0:
            return attrs
        s0 = self.log_feat_coding_scale.exp() + 1e-8
        feat = self.anchor_feat + (attr_quantization[0] / s0) @ torch.linalg.inv(self.orbit_m()).T
        return (feat, *attrs[1:])

    def compute_attr_bits(self, *args):
        if not self.cfg.orbit_linear:
            return super().compute_attr_bits(*args)
        offset_bits, position_scaling_bits, gaussian_scaling_bits, _ = FloatModel.compute_attr_bits(self, *args)
        feat_mean, feat_scale_index, anchor_mask, feat_noise = args[6], args[7], args[9], args[12]
        residual = (self.anchor_feat @ self.orbit_m().T - feat_mean) * (self.log_feat_coding_scale.exp() + 1e-8)
        if self.training:
            symbols = residual + feat_noise
        else:
            symbols, feat_scale_index = residual.round(), feat_scale_index.round()
        bits = -gaussian_log_prob(symbols, indexed_gaussian_scale(feat_scale_index)) / math.log(2.0)
        return offset_bits, position_scaling_bits, gaussian_scaling_bits, (bits.sum(1) * anchor_mask).sum()

    def folded_tensors(self):
        if not self.cfg.orbit_linear:
            return super().folded_tensors()
        return [self.anchor_feat, self.orbit_linear_generator, self.orbit_klt_basis,
                *(getattr(self, name)[0].weight for name in RENDER_MLPS)]

    @torch.no_grad()
    def fold_gauge(self):
        if not self.cfg.orbit_linear:
            return super().fold_gauge()
        channels = self.cfg.anchor_feat_channels
        m = self.orbit_m()
        inverse = torch.linalg.inv(m)
        self.anchor_feat.copy_(self.anchor_feat @ m.T)
        for name in RENDER_MLPS:
            weight = getattr(self, name)[0].weight
            weight[:, :channels] = weight[:, :channels] @ inverse
        self.orbit_linear_generator.zero_()
        self.orbit_klt_basis.copy_(torch.eye(channels, dtype=self.orbit_klt_basis.dtype, device=self.orbit_klt_basis.device))


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
