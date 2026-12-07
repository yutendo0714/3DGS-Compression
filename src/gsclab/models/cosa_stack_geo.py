"""GM (E047's shared geometric encoder on Orbit-T, gsclab.models.cosa_orbit_geo) with every training-free coder (E066,
docs/experiments/E066_stack_on_gm.md): gsclab.models.cosa_stack's assembly on cosa_orbit_geo instead of cosa_orbit,
i.e. E057's context-coded coordinates (with E059's snapped anchors when the encoder snaps them), E056's features-first
mask and ReCo-P's per-anchor steps (the standard head P3(8)). A codec class: nothing is trained with it
(gsclab.stack_recode --exp E066).

The shared geometric block stays out of the container, as in training (cosa_orbit_geo.coded_model_parameters): the
decoder builds it from the config (`model.shared_prior`) and compress() checks its fingerprint. The geometric
description is rebuilt from the anchors' coordinates whenever they change (cosa_orbit_geo.geo_refresh), so after
E059's snap the encoder describes the snapped anchors, as the decoder will (their float coordinates are truncated to
integers by gsclab.models.anchor_geometry on both sides).

`Side` is E059's container on GM (E057's coordinates and E056's mask, no ReCo-P): the encoder keeps the L whose side
container is the smallest (E059's rule).
"""
from dataclasses import dataclass, field

from .features_first_mask import FeaturesFirstMask            # first: makes COSA importable
from .context_octree import ContextOctree                       # noqa: E402
from . import cosa_orbit_geo, cosa_reco_posthoc                  # noqa: E402
from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig  # noqa: E402


@dataclass
class ModelConfig(cosa_reco_posthoc.ModelConfig, cosa_orbit_geo.ModelConfig):
    pass


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    cosa_orbit_geo.check(cfg)
    cosa_reco_posthoc.check(cfg.model)
    return cfg


class RecoGeo(cosa_reco_posthoc.CompressedGaussianModel, cosa_orbit_geo.CompressedGaussianModel):
    """ReCo-P's per-anchor steps on GM (the steps read the fused context, which carries GM's geometric context)."""


class CompressedGaussianModel(ContextOctree, FeaturesFirstMask, RecoGeo):
    pass


class Side(ContextOctree, FeaturesFirstMask, cosa_orbit_geo.CompressedGaussianModel):
    """E059's container on GM: E057's coordinates (snapped when the encoder snaps) and E056's mask."""
