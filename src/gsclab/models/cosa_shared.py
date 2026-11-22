"""COSA float codec whose render MLPs are a shared set the decoder already has: frozen, not sent (form 3, E035).

    python -m gsclab.models.cosa_shared <config> [dotlist overrides] model.shared_mlp=<shared_mlp.pt>
    python -m gsclab.models.cosa_shared <config> [dotlist overrides] model.shared_random_hidden=32
    GSCLAB_GPU_FRACTION=0.3 ...                          # caps the process's GPU memory (beside other jobs)

Extra `model.*` fields (both empty = the official float codec, bit for bit):
- `shared_mlp` (path): a shared set (gsclab.models.shared_render), installed at construction in place of the
  model's render MLPs and frozen.
- `shared_random_hidden`, `shared_random_seed`: instead, a frozen set at PyTorch's default initialisation from the
  seed (the control).

The codec stage starts from a Scaffold-GS stage that used the same set (gsclab.models.scaffold_shared): its
checkpoint's MLPs are loaded as usual and must have the set's fingerprint (shared_mlp.json beside them). The MLPs
get no gradient, and coded_model_parameters() leaves them out, so the container carries no render-MLP bytes (the
ledger's render_mlp is 0); the decoder builds the same set from its config. Everything else, the anchors'
attributes, the entropy model and the rate, is the official float codec's.
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.config import ModelConfig as FloatModelConfig
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main

from . import shared_render

RENDER_PREFIXES = tuple(f"{attr}." for attr in shared_render.ATTRS.values())


@dataclass
class ModelConfig(FloatModelConfig):
    shared_mlp: str = ""
    shared_random_hidden: int = 0
    shared_random_seed: int = 0


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert not (cfg.model.shared_mlp and cfg.model.shared_random_hidden), "a shared set or a random one, not both"
    return cfg


class CompressedGaussianModel(FloatModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.shared_fingerprint = None
        mlps = None
        if cfg.shared_mlp:
            mlps, _ = shared_render.load(cfg.shared_mlp, device="cpu")
        elif cfg.shared_random_hidden:
            mlps = shared_render.build(shared_render.spec_of(self), cfg.shared_random_hidden,
                                       seed=cfg.shared_random_seed)
        if mlps is not None:
            self.shared_fingerprint = shared_render.fingerprint(mlps)
            shared_render.install(self, mlps, freeze=True)

    @property
    def shared_active(self) -> bool:
        return self.shared_fingerprint is not None

    def current_fingerprint(self) -> str:
        return shared_render.fingerprint({name: getattr(self, attr) for name, attr in shared_render.ATTRS.items()})

    def load_scaffold_model(self, path: str | Path):
        super().load_scaffold_model(path)
        if self.shared_active:
            stored = json.loads((Path(path) / "shared_mlp.json").read_text())
            assert stored["fingerprint"] == self.shared_fingerprint, \
                f"{path} was trained with other render MLPs ({stored['fingerprint'][:12]})"
            assert self.current_fingerprint() == self.shared_fingerprint
            assert shared_render.frozen(self)

    def coded_model_parameters(self):
        for name, parameter in super().coded_model_parameters():
            if self.shared_active and name.startswith(RENDER_PREFIXES):
                continue                                  # the decoder has them
            yield name, parameter

    def compress(self) -> bytes:
        if self.shared_active:
            assert self.current_fingerprint() == self.shared_fingerprint, "the shared render MLPs moved"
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
