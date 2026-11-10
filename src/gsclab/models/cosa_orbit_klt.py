"""Orbit-T with a fixed KLT basis: the data-statistics control for the learned rotation (SHTC-style).

    python -m gsclab.models.cosa_orbit_klt <config> [dotlist overrides]

Extra `model.*` field (off = gsclab.models.cosa_orbit unchanged):
- `orbit_klt` (bool): code the features in y = B f, B the KLT of the Scaffold-GS anchor features
  (rows: eigenvectors of their covariance at load time, decreasing variance, sign fixed so that the
  largest entry of every row is positive), fixed during training. Combine with
  `orbit_channel_steps=true` (per-channel steps on y); `orbit_rotation` must stay off, so the only
  difference from Orbit-T's O3 is where the rotation comes from (the features' covariance at load
  vs. the rate-distortion gradient). SHTC (arXiv 2505.22908) codes anchor features after such a
  channel KLT; docs/research_log/2026-11-10_reco_verdict.md.

Everything else is Orbit-T's: B takes the place of Q = exp(A − Aᵀ) in training, in the rate and in the
fold into the official float container at compress (features, the feature head's mean outputs and
the first layer of the three render MLPs), so nothing extra is transmitted.
"""
import sys
from dataclasses import dataclass, field

import torch

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.train import main as train_main

from . import cosa_orbit


@dataclass
class ModelConfig(cosa_orbit.ModelConfig):
    orbit_klt: bool = False


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert not (cfg.model.orbit_klt and cfg.model.orbit_rotation), "the KLT basis replaces the learned rotation"
    return cfg


def klt_basis(features: torch.Tensor) -> torch.Tensor:
    """Rows = eigenvectors of the feature covariance, decreasing variance, largest entry of each row positive."""
    x = features.detach().double()
    x = x - x.mean(0, keepdim=True)
    _, vectors = torch.linalg.eigh(x.T @ x / max(len(x) - 1, 1))
    basis = vectors.flip(1).T
    sign = torch.sign(basis.gather(1, basis.abs().argmax(1, keepdim=True)))
    return (basis * sign).float()


class CompressedGaussianModel(cosa_orbit.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.register_buffer("orbit_klt_basis", torch.eye(cfg.anchor_feat_channels))

    @property
    def orbit_active(self) -> bool:
        return self.cfg.orbit_rotation or self.cfg.orbit_channel_steps or self.cfg.orbit_klt

    def orbit_q(self) -> torch.Tensor:
        q = super().orbit_q()
        return q @ self.orbit_klt_basis if self.cfg.orbit_klt else q

    def load_scaffold_model(self, path):
        super().load_scaffold_model(path)
        if self.cfg.orbit_klt:
            with torch.no_grad():
                self.orbit_klt_basis.copy_(klt_basis(self.anchor_feat).to(self.orbit_klt_basis.device))

    def restore_model_state(self, checkpoint):
        super().restore_model_state(checkpoint)
        state = checkpoint["model_state"]
        if "orbit_klt_basis" in state:
            with torch.no_grad():
                self.orbit_klt_basis.copy_(state["orbit_klt_basis"].to(self.orbit_klt_basis.device))


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
