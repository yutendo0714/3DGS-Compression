"""Learn a shared geometric block (gsclab.models.cosa_orbit_geo: the encoder of each anchor's decoded neighbourhood
and the dictionary of typical local structures) on several scenes at once, one block for all of them.

    python -m gsclab.models.cosa_geo_pretrain <codec config> [dotlist overrides] model.orbit_rotation=true \
        model.orbit_channel_steps=true model.geo_width=32 [model.geo_dict_entries=128] model.physical_voxel_size=0.0 \
        "pretrain.sources=[<COLMAP folder>, ...]" "pretrain.scaffolds=[<.../point_cloud/iteration_15000>, ...]" \
        "pretrain.lambdas=[0.002, ...]" data.model_path=<out>

The loop is gsclab.models.cosa_prior_pretrain's (each scene an official float-codec run on Orbit-T at its own
lambda, the scenes taking turns, the shared part stepped once per scene step by its own Adam at the codec group's
learning rate). Only the shared part differs: here it is the geometric block, and each scene keeps everything else
of COSA's entropy model and its own projection of the block's output into its context. Output as there, with the
block in shared_prior.pt.
"""
import sys
from dataclasses import dataclass, field

from . import cosa_orbit_geo, cosa_prior_pretrain

MODULE = "gsclab.models.cosa_orbit_geo"


@dataclass
class ExperimentConfig(cosa_orbit_geo.ExperimentConfig):
    pretrain: cosa_prior_pretrain.PretrainConfig = field(default_factory=cosa_prior_pretrain.PretrainConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    cosa_orbit_geo.check(cfg)
    p = cfg.pretrain
    assert p.sources and len(p.sources) == len(p.scaffolds) == len(p.lambdas), "one scaffold and lambda per scene"
    assert not cfg.model.shared_prior, "the pretraining learns the block; model.shared_prior must be empty"
    assert cfg.model.geo_width > 0, "nothing to share without the geometric encoder (model.geo_width)"
    return cfg


class PretrainModel(cosa_prior_pretrain.SceneOptimiserWithoutShared, cosa_orbit_geo.CompressedGaussianModel):
    """The scene's model; its optimiser leaves out the shared block (stepped once, by the shared optimiser)."""


CompressedGaussianModel, ModelConfig = PretrainModel, cosa_orbit_geo.ModelConfig     # the variant protocol


def main(argv=None):
    return cosa_prior_pretrain.main(argv, config_loader=load_config, model_class=PretrainModel,
                                    experiment_class=cosa_orbit_geo.ExperimentConfig, module=MODULE)


if __name__ == "__main__":
    sys.exit(main())
