"""Orbit-T + ReCo-T (E018): the learned feature-coding gauge and the region codes in one float codec.

    python -m gsclab.models.cosa_orbit_reco <config> [dotlist overrides]

The two switches are those of gsclab.models.cosa_orbit (`orbit_rotation`, `orbit_channel_steps`) and
gsclab.models.cosa_reco (`reco_blocks`, `reco_channels`), unchanged; all off = the official float
codec. The mechanisms touch different parts of COSA, so the classes are combined by cooperative
inheritance (method order Orbit -> ReCo -> official):
- Orbit-T: the coordinates in which the features are quantised and coded (training_attrs,
  compute_attr_bits) and the fold of Q and the channel steps into the official container (compress).
- ReCo-T: the anchor geometry context (construct_anchor_geometry_context), the code rate (forward),
  the code parameters (training_setup, checkpoints) and the code stream after the official
  container (compress appends it, decompress strips it).
compress therefore folds the gauge, writes the official container, appends the code stream and
unfolds; decompress is ReCo-T's (the decoded model holds the folded features, Q = I).
"""
import sys
from dataclasses import dataclass, field

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.train import main as train_main

from . import cosa_orbit, cosa_reco


@dataclass
class ModelConfig(cosa_orbit.ModelConfig, cosa_reco.ModelConfig):
    pass


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert all(int(b) >= 1 for b in cfg.model.reco_blocks), cfg.model.reco_blocks
    return cfg


class CompressedGaussianModel(cosa_orbit.CompressedGaussianModel, cosa_reco.CompressedGaussianModel):
    pass


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
