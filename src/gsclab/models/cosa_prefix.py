"""Set-P: COSA-GS float codec whose offset mask stays prefix-shaped (every anchor's active Gaussians are slots 0..K−1).

    python -m gsclab.models.cosa_prefix <config> [dotlist overrides]

Extra `model.*` field (off = the official float codec, bit for bit):
- `set_prefix_mask` (bool): after every optimizer step, every anchor's mask logits are projected onto the
  non-increasing sequences along the slots (the Euclidean projection, i.e. isotonic regression:
  `nonincreasing_projection`). COSA starts all logits at 1, so the thresholded mask σ(ℓ_k) > τ that COSA's
  training, pruning and coding use is a prefix 0..K−1 at every step. Nothing else changes: the renderer, the
  container and the decoder are the official ones.

Why (docs/research_log/2026-11-10_orbit_mechanism.md §3): COSA codes the mask with one histogram over its
1,024 patterns, and 2.65 of its 4.87 bits/anchor say which slots are active. The official renderer uses the
slot number as a free per-Gaussian label (slot-specific outputs); Set-T's slot-free renderer gave that label
up and lost image quality (E014). With a prefix mask the labels stay and only the 11 prefix patterns occur, so
the official histogram coder pays about the entropy of K. What is given up is the choice of which slots an
anchor drops: the last slots go first.

Smoke result (2026-11-10, playroom at 1/4 resolution, 600 iterations with a 20x mask learning rate, not a
registered run): the mask stayed a prefix, but the codec dropped almost every anchor (185 of 222,434 kept,
13.3 dB) where the official codec with the same settings kept 58,451 (29.6 dB). After Scaffold-GS training
an anchor's useful Gaussians sit in arbitrary slots, so keeping slot k costs slots 0..k−1 too; the projection
pools a useful slot's logit with the useless ones before it. Not run at full scale
(docs/research_log/2026-11-10_orbit_mechanism.md §3).
"""
import sys
from dataclasses import dataclass, field

import torch

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.config import ModelConfig as FloatModelConfig
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main


@dataclass
class ModelConfig(FloatModelConfig):
    set_prefix_mask: bool = False


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    return cfg


def nonincreasing_projection(x: torch.Tensor) -> torch.Tensor:
    """Row-wise Euclidean projection of x (rows × n) onto {p : p_0 ≥ p_1 ≥ … ≥ p_{n−1}} (isotonic regression),
    by the min–max formula p_k = min_{i ≤ k} max_{j ≥ k} mean(x_i, …, x_j)."""
    n = x.shape[1]
    total = torch.cat((x.new_zeros(len(x), 1), x.cumsum(1)), 1)
    index = torch.arange(n, device=x.device)
    i, j = index[:, None], index[None, :]
    mean = (total[:, None, 1:] - total[:, :n, None]) / (j - i + 1).clamp(min=1).to(x.dtype)   # [·, i, j]
    mean = mean.masked_fill(j < i, float("-inf"))
    upper = mean.flip(2).cummax(2).values.flip(2)                     # [·, i, k] = max_{j ≥ k} mean(i..j)
    return upper.masked_fill(i > j, float("inf")).amin(1)            # p_k = min_{i ≤ k}


class CompressedGaussianModel(FloatModel):
    def training_setup(self, train_cfg):
        # apply_offset_mask rebuilds the optimizer through training_setup, so the hook survives pruning
        super().training_setup(train_cfg)
        if self.cfg.set_prefix_mask:
            self.optimizer.register_step_post_hook(lambda optimizer, args, kwargs: self.project_offset_mask_logits())

    @torch.no_grad()
    def project_offset_mask_logits(self):
        logits = self.offset_mask_logits
        if self.hard_offset_mask is not None or not logits.requires_grad:
            return                                                    # the mask is final (or frozen)
        violating = (logits[:, 1:] > logits[:, :-1]).any(1)
        if violating.any():
            logits[violating] = nonincreasing_projection(logits[violating])


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
