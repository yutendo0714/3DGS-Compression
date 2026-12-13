"""COSA float codec with the scene's own official MLP for some render MLPs (trained, sent) and a shared set (frozen,
not sent) with the scene's FiLM (sent) for the others (E072: the scene's own opacity MLP).

    python -m gsclab.models.cosa_shared_film_own <config> [dotlist overrides] model.shared_mlp=<shared_mlp.pt> \
        model.shared_film=true model.shared_own=opacity
    GSCLAB_GPU_FRACTION=0.3 ...                          # caps the process's GPU memory (beside other jobs)

gsclab.models.cosa_shared_film (E042) with one more `model.*` field:
- `shared_own` (comma-separated names among opacity, cov, color): these MLPs are the official float codec's own
  (trained in the codec stage and sent in fp16, as O0 sends all three); the shared set is installed, frozen, only
  for the others, each inside the scene's FiLM (gsclab.models.partial_shared), whose gamma and beta keep training
  and are sent. The ledger's render_mlp is 2 bytes x (the own MLPs' numbers + the FiLMs' numbers).
This module is only for that partial form (`shared_mlp`, `shared_film` and one or two `shared_own` names);
gsclab.models.cosa_shared_film covers the full set.

The codec stage starts from gsclab.models.scaffold_film_own's stage with the same set and own MLPs: its checkpoint
holds the own MLPs and the FiLMed shared ones, and shared_mlp.json beside them must name the set's fingerprint, the
same own MLPs and the shared MLPs' fingerprint. The decoder builds the shared MLPs from its config, wraps them, and
reads the own MLPs and the FiLMs from the file.
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main

from . import cosa_shared_film, partial_shared, shared_render


@dataclass
class ModelConfig(cosa_shared_film.ModelConfig):
    shared_own: str = ""


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    m = cfg.model
    assert m.shared_mlp and not m.shared_random_hidden, "the partial form installs a shared set from a file"
    assert m.shared_film, "the partial form FiLMs the shared MLPs (E072)"
    partial_shared.parse_own(m.shared_own)
    return cfg


class CompressedGaussianModel(FloatModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        assert cfg.shared_mlp and cfg.shared_film, "the partial form: a shared set from a file, with a FiLM"
        self.own = partial_shared.parse_own(cfg.shared_own)
        self.shared_names = partial_shared.shared_names(self.own)
        mlps, payload = shared_render.load(cfg.shared_mlp, device="cpu")
        self.shared_fingerprint = payload["fingerprint"]
        partial_shared.install(self, mlps, self.shared_names, freeze=True)
        partial_shared.wrap(self, self.shared_names)
        self.parts_fingerprint = self.current_parts_fingerprint()
        self._shared_prefixes = tuple(f"{shared_render.ATTRS[n]}.shared." for n in self.shared_names)

    def current_parts_fingerprint(self) -> str:
        return partial_shared.fingerprint(partial_shared.shared_part(self, self.shared_names))

    def load_scaffold_model(self, path: str | Path):
        super().load_scaffold_model(path)               # fills the own MLPs and the FiLMed ones from the checkpoint
        stored = json.loads((Path(path) / "shared_mlp.json").read_text())
        assert stored["fingerprint"] == self.shared_fingerprint and stored.get("film"), \
            f"{path} was not trained with this set and a FiLM"
        assert tuple(stored.get("own", ())) == self.own, f"{path} kept {stored.get('own')} as its own MLPs"
        assert stored["parts_fingerprint"] == self.parts_fingerprint == self.current_parts_fingerprint()
        assert partial_shared.frozen(self, self.shared_names)

    def coded_model_parameters(self):
        for name, parameter in super().coded_model_parameters():
            if name.startswith(self._shared_prefixes):
                continue                                  # the decoder has the shared MLPs; own MLPs and FiLMs are sent
            yield name, parameter

    def compress(self) -> bytes:
        assert self.current_parts_fingerprint() == self.parts_fingerprint, "the shared render MLPs moved"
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
