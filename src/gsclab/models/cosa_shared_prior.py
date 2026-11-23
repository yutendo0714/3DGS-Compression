"""COSA float codec whose entropy model, after the scene's coordinate encoder, is a shared prior (E041, stage C).

    python -m gsclab.models.cosa_shared_prior <config> [dotlist overrides] model.orbit_linear=true \
        model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64 model.shared_prior=<shared_prior.pt>
    GSCLAB_GPU_FRACTION=0.3 ...                          # caps the process's GPU memory (beside other jobs)

Extra `model.*` field (empty = gsclab.models.cosa_orbit_dict unchanged, bit for bit):
- `shared_prior` (path): a shared prior (gsclab.models.shared_prior, learnt by gsclab.models.cosa_prior_pretrain),
  installed at construction in place of the model's own prior modules and frozen. coded_model_parameters() leaves
  them out, so the container carries only the scene's coordinate encoder of the entropy model; the decoder builds
  the same prior from its config (checked by fingerprint).

A shared prior needs the features in its coordinates: with it, the Orbit gauge must be Orbit-L (`orbit_linear`,
z = M f, folded into the render MLPs only) or none; Orbit-T's channel steps fold into the feature head, which the
decoder's copy of the prior would not have. The dictionary fields must be those the prior was learnt with.
Everything else (the anchors' attributes, the coordinate encoder, the render MLPs, the coding scales, the rate) is
the official float codec's.
"""
import os
import sys
from dataclasses import dataclass, field

import torch

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.train import main as train_main

from . import cosa_orbit_dict, shared_prior


@dataclass
class ModelConfig(cosa_orbit_dict.ModelConfig):
    shared_prior: str = ""


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def check(cfg) -> None:
    m = cfg.model if hasattr(cfg, "model") else cfg
    assert not (m.orbit_linear and (m.orbit_rotation or m.orbit_channel_steps)), \
        "M = exp(G) already holds the rotation and the channel scales"
    assert m.dict_entries >= 0 and m.dict_dim > 0 and m.dict_hidden > 0
    if m.shared_prior:
        assert not (m.orbit_rotation or m.orbit_channel_steps or m.orbit_klt), \
            "a shared prior takes Orbit-L (or no gauge): Orbit-T's fold would rewrite the shared feature head"


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    check(cfg)
    return cfg


class CompressedGaussianModel(cosa_orbit_dict.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.shared_prior_fingerprint = None
        self._shared_payload = None
        if cfg.shared_prior:
            self._shared_payload = shared_prior.load(cfg.shared_prior)
            shared_prior.install(self, self._shared_payload, freeze=True)
            self.shared_prior_fingerprint = self._shared_payload["fingerprint"]

    def load_scaffold_model(self, path):
        # COSA re-initialises every entropy head here (initialize_entropy_heads); the scene's own parts keep that
        # start (the scale heads' last layers at the scene's unit), the shared prior is put back
        super().load_scaffold_model(path)
        if self._shared_payload is not None:
            shared_prior.install(self, self._shared_payload, freeze=True)
            assert shared_prior.current_fingerprint(self) == self.shared_prior_fingerprint

    @property
    def prior_shared(self) -> bool:
        return self.shared_prior_fingerprint is not None

    def mark_shared(self, digest: str) -> None:
        """The pretraining's scenes, before their final compress: the prior is the shared one with this digest."""
        assert shared_prior.current_fingerprint(self) == digest
        self.shared_prior_fingerprint = digest

    def coded_model_parameters(self):
        names = shared_prior.module_names(self) if self.prior_shared else ()
        for name, parameter in super().coded_model_parameters():
            if names and shared_prior.is_shared(name, names):
                continue                                  # the decoder has them
            yield name, parameter

    def compress(self) -> bytes:
        if self.prior_shared:
            assert shared_prior.current_fingerprint(self) == self.shared_prior_fingerprint, "the shared prior moved"
        return super().compress()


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
