"""COSA float codec with a shared render MLP set (frozen, not sent) and the scene's FiLM of it (sent; E042).

    python -m gsclab.models.cosa_shared_film <config> [dotlist overrides] model.shared_mlp=<shared_mlp.pt> model.shared_film=true
    GSCLAB_GPU_FRACTION=0.3 ...                          # caps the process's GPU memory (beside other jobs)

gsclab.models.cosa_shared (E035/E038) with one more `model.*` field:
- `shared_film` (bool, with `shared_mlp` or `shared_random_hidden`): each render MLP is the frozen set inside a
  per-scene FiLM (gsclab.models.film_render). The FiLM's gamma and beta keep training in the codec stage (in the
  MLPs' optimiser groups and schedules) and are the only render-MLP numbers in the file (fp16 among the coded
  model parameters, so the ledger's render_mlp is 2 bytes x 6 x hidden). `shared_film: false` is
  gsclab.models.cosa_shared unchanged.

The codec stage starts from gsclab.models.scaffold_film's stage with the same set and `film: true`: its checkpoint
holds the FiLMed MLPs (the set and the scene's FiLM), and shared_mlp.json beside them must name the set's
fingerprint and the FiLM. The decoder builds the set from its config, wraps it, and reads the FiLM from the file.
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.train import main as train_main

from . import cosa_shared, film_render, shared_render

SHARED_PREFIXES = tuple(f"{attr}.shared." for attr in shared_render.ATTRS.values())


@dataclass
class ModelConfig(cosa_shared.ModelConfig):
    shared_film: bool = False


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    m = cfg.model
    assert not (m.shared_mlp and m.shared_random_hidden), "a shared set or a random one, not both"
    assert not m.shared_film or m.shared_mlp or m.shared_random_hidden, "a FiLM modulates a shared set"
    return cfg


class CompressedGaussianModel(cosa_shared.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.film_active = bool(getattr(cfg, "shared_film", False))
        if self.film_active:
            assert self.shared_active, "a FiLM modulates a shared set"
            film_render.wrap(self)

    def current_fingerprint(self) -> str:
        if not self.film_active:
            return super().current_fingerprint()
        return shared_render.fingerprint(film_render.shared_part(self))

    def load_scaffold_model(self, path: str | Path):
        if not self.film_active:
            return super().load_scaffold_model(path)
        # The float codec's loader (cosa_shared's checks expect MLPs without a FiLM): it fills the FiLMed MLPs
        # from the traced checkpoint, the set and the scene's FiLM.
        cosa_shared.FloatModel.load_scaffold_model(self, path)
        stored = json.loads((Path(path) / "shared_mlp.json").read_text())
        assert stored["fingerprint"] == self.shared_fingerprint and stored.get("film"), \
            f"{path} was not trained with this set and a FiLM"
        assert self.current_fingerprint() == self.shared_fingerprint
        assert film_render.shared_frozen(self)

    def coded_model_parameters(self):
        if not self.film_active:
            yield from super().coded_model_parameters()
            return
        for name, parameter in cosa_shared.FloatModel.coded_model_parameters(self):
            if name.startswith(SHARED_PREFIXES):
                continue                                  # the decoder has the set; the FiLM is sent
            yield name, parameter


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
