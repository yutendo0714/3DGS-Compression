"""Decoded-geometry context for COSA's entropy model, with an optional dictionary of typical local structures that
can be learnt on other scenes and kept by the encoder and the decoder (the dictionary theme: an external dictionary
queried in a space that means the same in every scene). On Orbit-T (gsclab.models.cosa_orbit).

    python -m gsclab.models.cosa_orbit_geo <config> [dotlist overrides] model.orbit_rotation=true \
        model.orbit_channel_steps=true model.geo_width=32 [model.geo_dict_entries=128] [model.shared_prior=<.pt>]

Extra `model.*` fields (`geo_width: 0` = gsclab.models.cosa_orbit unchanged, bit for bit):
- `geo_width` (int): width w of the geometric encoder E (description -> w -> w, GELU).
- `geo_scales` (int): the description's scales (gsclab.models.anchor_geometry: 5 numbers per scale, in units of
  the scene's anchor spacing, independent of the scene's orientation).
- `geo_dict_entries` (int, 0 = none), `geo_dict_dim`, `geo_dict_hidden`: DCAE's dictionary block on the geometric
  embedding, e' = e + FFN(softmax(e W_Q (D W_K)^T / tau) D), the FFN's last layer starting at zero.
- `geo_dict_norm` (bool, off = the above, bit for bit; E049): the query is the embedding centred and scaled over the
  scene's current anchors, e^ = (e - mean) / (std + 1e-6) per dimension, and the logits are a scale times the cosine,
  s cos(e^ W_Q, D W_K), with s = exp(geo_dict_log_tau) (here the log of a scale: it starts at sqrt(d)) kept below 32.
  A component every anchor shares (E047's GD: E ends in a GELU) then makes no entry win everywhere. The value path is
  unchanged; the decoder has the same anchors, so the same mean and spread.
- `shared_prior` (path): a shared geometric block (E and the dictionary; gsclab.models.shared_prior's format, learnt
  by gsclab.models.cosa_geo_pretrain on other scenes), installed at construction, frozen, and left out of the
  container: the decoder builds it from its config (checked by fingerprint).

COSA's geometry context becomes g = coordinate_encoder(xyz) + P(e'), where e = E(description of the anchor's decoded
neighbourhood) and P (w -> the context's channels) is the scene's own projection, trained and sent with the scene
and starting at zero (training starts from Orbit-T). g feeds the anchor-latent prior and, fused with the latent,
every attribute prior. The description is rebuilt from the anchors' grid coordinates whenever the anchor set
changes (pruning, decoding), so the decoder uses exactly the encoder's.
"""
import math
import os
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.train import main as train_main

from . import anchor_geometry, cosa_orbit, shared_prior

SHARED_GEO_MODULES = ("geo_encoder", "geo_dict_table", "geo_dict_query", "geo_dict_key", "geo_dict_log_tau",
                      "geo_dict_ffn")
# fixed shift and scale of the description's five numbers per scale (log count, three log eigenvalues, centroid)
DESCRIPTION_SHIFT = (3.0, -1.0, -1.5, -2.2, 0.5)
DESCRIPTION_SCALE = (2.0, 1.0, 1.0, 0.5, 0.3)


@dataclass
class ModelConfig(cosa_orbit.ModelConfig):
    geo_width: int = 0
    geo_scales: int = 5
    geo_dict_entries: int = 0
    geo_dict_dim: int = 32
    geo_dict_hidden: int = 64
    geo_dict_norm: bool = False
    shared_prior: str = ""


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def check(cfg) -> None:
    m = cfg.model if hasattr(cfg, "model") else cfg
    assert m.geo_width >= 0 and m.geo_scales > 0 and m.geo_dict_entries >= 0
    assert m.geo_dict_dim > 0 and m.geo_dict_hidden > 0
    assert m.geo_width > 0 or not (m.geo_dict_entries or m.shared_prior), "the dictionary and a shared block need geo_width"


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    check(cfg)
    return cfg


class CompressedGaussianModel(cosa_orbit.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.shared_prior_fingerprint = None
        self._shared_payload = None
        self._geo_key = None
        self.geo_last_attention = None              # (anchors, entries) of the last pass, for diagnostics
        self.register_buffer("geo_description", None, persistent=False)
        if not self.geo_active:
            return
        width, n = cfg.geo_width, anchor_geometry.FEATURES_PER_SCALE * cfg.geo_scales
        self.geo_encoder = nn.Sequential(nn.Linear(n, width), nn.GELU(), nn.Linear(width, width), nn.GELU())
        if cfg.geo_dict_entries:
            d = cfg.geo_dict_dim
            generator = torch.Generator().manual_seed(0)
            self.geo_dict_table = nn.Parameter(torch.randn(cfg.geo_dict_entries, d, generator=generator) * d ** -0.5)
            self.geo_dict_query = nn.Linear(width, d, bias=False)
            self.geo_dict_key = nn.Linear(d, d, bias=False)
            self.geo_dict_log_tau = nn.Parameter(torch.tensor(0.5 * math.log(d)))
            self.geo_dict_ffn = nn.Sequential(nn.Linear(d, cfg.geo_dict_hidden), nn.GELU(),
                                              nn.Linear(cfg.geo_dict_hidden, width))
            nn.init.zeros_(self.geo_dict_ffn[-1].weight)
            nn.init.zeros_(self.geo_dict_ffn[-1].bias)
        self.geo_project = nn.Linear(width, cfg.anchor_context_channels)
        nn.init.zeros_(self.geo_project.weight)
        nn.init.zeros_(self.geo_project.bias)
        shift = torch.tensor(DESCRIPTION_SHIFT * cfg.geo_scales)
        scale = torch.tensor(DESCRIPTION_SCALE * cfg.geo_scales)
        self.register_buffer("geo_shift", shift, persistent=False)
        self.register_buffer("geo_scale", scale, persistent=False)
        if cfg.shared_prior:
            self._shared_payload = shared_prior.load(cfg.shared_prior)
            shared_prior.install(self, self._shared_payload, freeze=True)
            self.shared_prior_fingerprint = self._shared_payload["fingerprint"]

    # ---------------------------------------------------------------- the shared part's protocol (shared_prior)
    @property
    def geo_active(self) -> bool:
        return self.cfg.geo_width > 0

    def shared_module_names(self) -> tuple[str, ...]:
        """The modules a shared block holds (gsclab.models.shared_prior.module_names asks the model for them)."""
        return tuple(name for name in SHARED_GEO_MODULES if hasattr(self, name))

    @property
    def prior_shared(self) -> bool:
        return self.shared_prior_fingerprint is not None

    def mark_shared(self, digest: str) -> None:
        """The pretraining's scenes, before their final compress: the block is the shared one with this digest."""
        assert shared_prior.current_fingerprint(self) == digest
        self.shared_prior_fingerprint = digest

    def load_scaffold_model(self, path):
        super().load_scaffold_model(path)
        if self._shared_payload is not None:          # COSA re-initialises only its own heads; check nothing moved
            assert shared_prior.current_fingerprint(self) == self.shared_prior_fingerprint

    def coded_model_parameters(self):
        names = self.shared_module_names() if self.prior_shared else ()
        for name, parameter in super().coded_model_parameters():
            if names and shared_prior.is_shared(name, names):
                continue                                  # the decoder has them
            yield name, parameter

    def compress(self) -> bytes:
        if self.prior_shared:
            assert shared_prior.current_fingerprint(self) == self.shared_prior_fingerprint, "the shared block moved"
        return super().compress()

    # ---------------------------------------------------------------- the geometric context
    def geo_refresh(self) -> torch.Tensor:
        """The description of the current anchor set (rebuilt when the set changes)."""
        key = anchor_geometry.signature(self.anchor_coords)
        if key != self._geo_key or self.geo_description is None:
            description = anchor_geometry.describe(self.anchor_coords, self.cfg.geo_scales)
            self.geo_description = description.to(self.anchor.device)
            self._geo_key = key
        return self.geo_description

    def geo_dict_logits(self, e: torch.Tensor) -> torch.Tensor:
        """The dictionary's attention logits for the embeddings e (anchors, w) of the scene's whole anchor set."""
        if self.cfg.geo_dict_norm:
            centred = (e - e.mean(0, keepdim=True)) / (e.std(0, correction=0, keepdim=True) + 1e-6)
            query = nn.functional.normalize(self.geo_dict_query(centred), dim=-1)
            key = nn.functional.normalize(self.geo_dict_key(self.geo_dict_table), dim=-1)
            return (query @ key.T) * self.geo_dict_log_tau.clamp(max=math.log(32.0)).exp()
        scores = self.geo_dict_query(e) @ self.geo_dict_key(self.geo_dict_table).T
        return scores / self.geo_dict_log_tau.exp()

    def geo_embedding(self) -> torch.Tensor:
        e = self.geo_encoder((self.geo_refresh() - self.geo_shift) / self.geo_scale)
        if self.cfg.geo_dict_entries:
            attention = torch.softmax(self.geo_dict_logits(e), -1)
            self.geo_last_attention = attention.detach()
            e = e + self.geo_dict_ffn(attention @ self.geo_dict_table)
        return e

    def construct_anchor_geometry_context(self):
        context = super().construct_anchor_geometry_context()
        if not self.geo_active:
            return context
        return context + self.geo_project(self.geo_embedding())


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
