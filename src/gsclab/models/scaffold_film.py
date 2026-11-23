"""Scaffold-GS 15K stage with a shared render MLP set (frozen) and a per-scene FiLM of its hidden layer (E042).

    python -m gsclab.models.scaffold_film <scaffold config> [dotlist overrides] shared.mlp=<shared_mlp.pt> shared.film=true
    GSCLAB_GPU_FRACTION=0.25 ...                         # caps the process's GPU memory (beside other jobs)

gsclab.models.scaffold_shared (E035) with one more `shared.*` field:
- `film` (bool): wrap each installed MLP in a FiLM (gsclab.models.film_render: gamma and beta per hidden unit,
  identity at the start), learnt by the scene in the MLP's own optimiser group and learning-rate schedule.
  `film: false` is gsclab.models.scaffold_shared unchanged.

The frozen set gets no gradient; the checkpoint (point_cloud/iteration_15000/*_mlp.pt, traced modules) holds the
FiLMed MLPs, so the codec stage (gsclab.models.cosa_shared_film) starts from the scene's FiLM. shared_mlp.json
beside it describes the set (its fingerprint, checked again here at every save) and the FiLM (`film`, the number
of its parameters, how far it moved from the identity).
"""
import json
import os
import sys
from dataclasses import dataclass, field

import torch

from . import film_render, scaffold_shared, shared_render


@dataclass
class FilmSharedConfig(scaffold_shared.SharedConfig):
    film: bool = False


@dataclass
class ExperimentConfig(scaffold_shared.scaffold_config.ExperimentConfig):
    shared: FilmSharedConfig = field(default_factory=FilmSharedConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert not (cfg.shared.mlp and cfg.shared.random_hidden), "a shared set or a random one, not both"
    assert not cfg.shared.film or cfg.shared.mlp or cfg.shared.random_hidden, "a FiLM modulates a shared set"
    scaffold_shared._CONFIG[:] = [cfg]
    return cfg


class FilmGaussianModel(scaffold_shared.SharedGaussianModel):
    """scaffold_shared's model, with the installed set wrapped in a per-scene FiLM when the config asks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        config = scaffold_shared._CONFIG[0].shared if scaffold_shared._CONFIG else None
        if config is not None and getattr(config, "film", False):
            assert self.shared_description is not None
            film_render.wrap(self)
            self.shared_description = {**self.shared_description, "film": True,
                                       "film_parameters": film_render.film_count(self)}
            print(f"[scaffold_film] FiLM on the shared set: {self.shared_description['film_parameters']} "
                  f"parameters per scene", flush=True)


def save(self, iteration, model):
    """The official checkpoint, plus shared_mlp.json (the set, checked unchanged, and the FiLM)."""
    scaffold_shared._official_save(self, iteration, model)
    description = getattr(model, "shared_description", None)
    if description is None:
        return
    if description.get("film"):
        parts = film_render.shared_part(model)
        description = {**description, "film_stats": film_render.stats(model)}
    else:
        parts = {name: getattr(model, attr) for name, attr in shared_render.ATTRS.items()}
    assert all(not p.requires_grad for m in parts.values() for p in m.parameters()), "the shared MLPs train"
    assert shared_render.fingerprint(parts) == description["fingerprint"], "the shared MLPs moved during training"
    path = self.model_path / "point_cloud" / f"iteration_{iteration}" / "shared_mlp.json"
    path.write_text(json.dumps(description, indent=1))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get(scaffold_shared.FRACTION_ENV)
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    scaffold_shared.scaffold_train.load_config = load_config
    scaffold_shared.scaffold_train.GaussianModel = FilmGaussianModel
    scaffold_shared.scaffold_scene.Scene.save = save
    sys.argv = [sys.argv[0], *argv]
    return scaffold_shared.scaffold_train.main()


if __name__ == "__main__":
    sys.exit(main())
