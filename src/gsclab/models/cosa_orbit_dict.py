"""Dictionary context, form 1 (E033): DCAE's dictionary cross-attention in COSA's context, on Orbit-T.

    python -m gsclab.models.cosa_orbit_dict <config> [dotlist overrides]

Extra `model.*` fields (`dict_entries: 0` = gsclab.models.cosa_orbit_gl unchanged, bit for bit; with
`orbit_rotation` and `orbit_channel_steps` that is Orbit-T, O3):
- `dict_entries` (int): N, the number of dictionary entries (DCAE: 128).
- `dict_dim` (int): their width.
- `dict_hidden` (int): width of the block's feed-forward layer.

DCAE (Lu et al., CVPR 2025) keeps a learned dictionary D (N x d) in the encoder and the decoder and lets the entropy
model query it by cross-attention: A = softmax(Q K^T / tau), Q = X W_Q, K = D W_K, V = D, output A V through a
feed-forward layer. Here X is COSA's fused anchor context c (geometry context + decoded anchor latent, the tensor every
attribute prior reads), and the block's output is added to it,

    c' = c + FFN(softmax(c W_Q (D W_K)^T / tau) D),

the FFN's last layer starting at zero, so training starts from Orbit-T. c' replaces c for every attribute prior (position
scaling, offsets, Gaussian scaling, features); the anchor-latent prior, which comes before c, is unchanged. The decoder
builds c' from the decoded latent exactly as the encoder does. The dictionary, W_Q, W_K, tau and the FFN are trained with
COSA's codec networks and travel with them in fp16 (form 1 of the theme: a per-scene dictionary; docs/RESEARCH_PLAN.md
section 7).
"""
import math
import os
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.train import main as train_main

from . import cosa_orbit_gl


@dataclass
class ModelConfig(cosa_orbit_gl.ModelConfig):
    dict_entries: int = 0
    dict_dim: int = 64
    dict_hidden: int = 64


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
    assert cfg.model.dict_entries >= 0 and cfg.model.dict_dim > 0 and cfg.model.dict_hidden > 0
    return cfg


class CompressedGaussianModel(cosa_orbit_gl.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        if self.dict_active:
            c, d = cfg.anchor_context_channels, cfg.dict_dim
            generator = torch.Generator().manual_seed(0)
            self.dict_table = nn.Parameter(torch.randn(cfg.dict_entries, d, generator=generator) * d ** -0.5)
            self.dict_query = nn.Linear(c, d, bias=False)
            self.dict_key = nn.Linear(d, d, bias=False)
            self.dict_log_tau = nn.Parameter(torch.tensor(0.5 * math.log(d)))
            self.dict_ffn = nn.Sequential(nn.Linear(d, cfg.dict_hidden), nn.GELU(), nn.Linear(cfg.dict_hidden, c))
            nn.init.zeros_(self.dict_ffn[-1].weight)
            nn.init.zeros_(self.dict_ffn[-1].bias)
        self.dict_last_attention = None       # (N anchors, entries), the last pass's attention, for diagnostics

    @property
    def dict_active(self) -> bool:
        return self.cfg.dict_entries > 0

    def dict_attention(self, context: torch.Tensor) -> torch.Tensor:
        scores = self.dict_query(context) @ self.dict_key(self.dict_table).T
        return torch.softmax(scores / self.dict_log_tau.exp(), -1)

    def fuse_anchor_latent(self, context, latent):
        fused = super().fuse_anchor_latent(context, latent)
        if not self.dict_active:
            return fused
        attention = self.dict_attention(fused)
        self.dict_last_attention = attention.detach()
        return fused + self.dict_ffn(attention @ self.dict_table)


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
