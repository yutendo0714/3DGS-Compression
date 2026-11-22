"""Scaffold-GS 15K stage whose render MLPs are not the scene's own: a shared set, frozen (form 3, E035).

    python -m gsclab.models.scaffold_shared <scaffold config> [dotlist overrides] shared.mlp=<shared_mlp.pt>
    python -m gsclab.models.scaffold_shared <scaffold config> [dotlist overrides] shared.random_hidden=32
    GSCLAB_GPU_FRACTION=0.2 ...                          # caps the process's GPU memory (beside other jobs)

Extra `shared.*` fields:
- `mlp` (path): a shared set (gsclab.models.shared_render, e.g. from gsclab.models.scaffold_shared_pretrain),
  installed in place of the model's MLPs and frozen; only the anchors learn.
- `random_hidden` (int, with `mlp` empty): a frozen set of this width at PyTorch's default initialisation from
  `random_seed` (the control: a fixed decoder that no scene taught).
Both empty: the official stage (the model's own MLPs, trained).

Everything else is the official stage (scaffold.train): the frozen MLPs stay in the optimiser's groups but get no
gradient, so Adam skips them; densification never touches them. The saved checkpoint holds them as the official
one does (point_cloud/iteration_15000/*_mlp.pt), so the codec stage starts from them; the shared file's
fingerprint is written next to it (shared_mlp.json) for the codec stage to check.
"""
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch

import scaffold.config as scaffold_config
import scaffold.model as scaffold_model
import scaffold.scene as scaffold_scene
import scaffold.train as scaffold_train
from utils.simple_config import SimpleConfig

from . import shared_render

FRACTION_ENV = "GSCLAB_GPU_FRACTION"


@dataclass
class SharedConfig(SimpleConfig):
    mlp: str = ""
    random_hidden: int = 0
    random_seed: int = 0


@dataclass
class ExperimentConfig(scaffold_config.ExperimentConfig):
    shared: SharedConfig = field(default_factory=SharedConfig)


_CONFIG: list = []        # the run's config, for the model class below (scaffold.train builds the model itself)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert not (cfg.shared.mlp and cfg.shared.random_hidden), "a shared set or a random one, not both"
    _CONFIG[:] = [cfg]
    return cfg


def shared_set(cfg: SharedConfig, model) -> tuple[dict, dict] | None:
    """(MLPs, description) the config asks for, or None for the official stage."""
    if cfg.mlp:
        mlps, payload = shared_render.load(cfg.mlp)
        return mlps, {"kind": "shared", "path": str(Path(cfg.mlp).resolve()), "hidden": payload["hidden"],
                      "fingerprint": payload["fingerprint"], "meta": payload["meta"]}
    if cfg.random_hidden:
        mlps = shared_render.build(shared_render.spec_of(model), cfg.random_hidden, seed=cfg.random_seed)
        mlps = {name: m.cuda() for name, m in mlps.items()}
        return mlps, {"kind": "random", "hidden": cfg.random_hidden, "seed": cfg.random_seed,
                      "fingerprint": shared_render.fingerprint(mlps)}
    return None


class SharedGaussianModel(scaffold_model.GaussianModel):
    """scaffold.model.GaussianModel with the configured render MLPs installed (frozen) at construction."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shared_description = None
        chosen = shared_set(_CONFIG[0].shared, self) if _CONFIG else None
        if chosen is not None:
            mlps, self.shared_description = chosen
            shared_render.install(self, mlps, freeze=True)
            print(f"[scaffold_shared] render MLPs: {self.shared_description['kind']}, hidden "
                  f"{self.shared_description['hidden']}, fingerprint {self.shared_description['fingerprint'][:12]}",
                  flush=True)


_official_save = scaffold_scene.Scene.save


def save(self, iteration, model):
    """The official checkpoint, plus shared_mlp.json (what the MLPs are) when they are not the scene's own."""
    _official_save(self, iteration, model)
    description = getattr(model, "shared_description", None)
    if description is not None:
        assert shared_render.frozen(model), "the shared MLPs moved during training"
        path = self.model_path / "point_cloud" / f"iteration_{iteration}" / "shared_mlp.json"
        path.write_text(json.dumps(description, indent=1))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get(FRACTION_ENV)
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    scaffold_train.load_config = load_config
    scaffold_train.GaussianModel = SharedGaussianModel
    scaffold_scene.Scene.save = save
    sys.argv = [sys.argv[0], *argv]
    return scaffold_train.main()


if __name__ == "__main__":
    sys.exit(main())
