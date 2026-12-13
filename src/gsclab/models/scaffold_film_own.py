"""Scaffold-GS 15K stage with the scene's own official MLP for some render MLPs and a shared set (frozen, with a
per-scene FiLM) for the others (E072: the scene's own opacity MLP, shared covariance and colour MLPs).

    python -m gsclab.models.scaffold_film_own <scaffold config> [dotlist overrides] shared.mlp=<shared_mlp.pt> \
        shared.film=true shared.own=opacity
    GSCLAB_GPU_FRACTION=0.25 ...                         # caps the process's GPU memory (beside other jobs)

gsclab.models.scaffold_film (E042) with one more `shared.*` field:
- `own` (comma-separated names among opacity, cov, color): these MLPs stay the model's own (the official structure
  and initialisation, trained as in the official stage); the shared set is installed, frozen, only for the others,
  each wrapped in a FiLM when `film` is set (gsclab.models.partial_shared).
This module is only for that partial form: `own` must name one or two MLPs (scaffold_film covers the full set).

The checkpoint is the official one (point_cloud/iteration_15000/*_mlp.pt, traced modules: the own MLPs plain, the
shared ones FiLMed), so the codec stage (gsclab.models.cosa_shared_film_own) starts from it. shared_mlp.json beside
it names the set (its fingerprint), the own MLPs, the shared MLPs' fingerprint (checked again at every save) and
the FiLM (how far it moved from the identity).
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import partial_shared, scaffold_film, scaffold_shared, shared_render


@dataclass
class OwnSharedConfig(scaffold_film.FilmSharedConfig):
    own: str = ""


@dataclass
class ExperimentConfig(scaffold_shared.scaffold_config.ExperimentConfig):
    shared: OwnSharedConfig = field(default_factory=OwnSharedConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert cfg.shared.mlp and not cfg.shared.random_hidden, "the partial form installs a shared set from a file"
    partial_shared.parse_own(cfg.shared.own)
    scaffold_shared._CONFIG[:] = [cfg]
    return cfg


class OwnGaussianModel(scaffold_shared.scaffold_model.GaussianModel):
    """The official model; when the config names own MLPs, the shared set replaces (frozen, FiLMed) the others."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_description = None
        config = scaffold_shared._CONFIG[0].shared if scaffold_shared._CONFIG else None
        if config is None or not getattr(config, "own", ""):
            return                                         # no config: the official stage
        own = partial_shared.parse_own(config.own)
        names = partial_shared.shared_names(own)
        mlps, payload = shared_render.load(config.mlp)
        partial_shared.install(self, mlps, names, freeze=True)
        if config.film:
            partial_shared.wrap(self, names)
        self.shared_description = {
            "kind": "shared", "path": str(Path(config.mlp).resolve()), "hidden": payload["hidden"],
            "fingerprint": payload["fingerprint"], "meta": payload["meta"], "own": list(own),
            "parts_fingerprint": partial_shared.fingerprint(partial_shared.shared_part(self, names)),
            "film": bool(config.film),
            "film_parameters": partial_shared.film_count(self, names) if config.film else 0,
            "own_parameters": partial_shared.own_count(self, own)}
        print(f"[scaffold_film_own] own MLPs {list(own)} ({self.shared_description['own_parameters']} parameters); "
              f"shared {list(names)} from {payload['fingerprint'][:12]}"
              + (f" with a FiLM ({self.shared_description['film_parameters']} parameters)" if config.film else ""),
              flush=True)


def save(self, iteration, model):
    """The official checkpoint, plus shared_mlp.json (the set, the own MLPs, the shared ones checked unchanged)."""
    scaffold_shared._official_save(self, iteration, model)
    description = getattr(model, "shared_description", None)
    if description is None:
        return
    names = partial_shared.shared_names(tuple(description["own"]))
    assert partial_shared.frozen(model, names), "the shared MLPs train"
    assert partial_shared.fingerprint(partial_shared.shared_part(model, names)) == description["parts_fingerprint"], \
        "the shared MLPs moved during training"
    if description["film"]:
        description = {**description, "film_stats": partial_shared.film_stats(model, names)}
    path = self.model_path / "point_cloud" / f"iteration_{iteration}" / "shared_mlp.json"
    path.write_text(json.dumps(description, indent=1))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get(scaffold_shared.FRACTION_ENV)
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    scaffold_shared.scaffold_train.load_config = load_config
    scaffold_shared.scaffold_train.GaussianModel = OwnGaussianModel
    scaffold_shared.scaffold_scene.Scene.save = save
    sys.argv = [sys.argv[0], *argv]
    return scaffold_shared.scaffold_train.main()


if __name__ == "__main__":
    sys.exit(main())
