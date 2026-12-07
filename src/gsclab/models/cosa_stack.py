"""O3 with every training-free coder (E062, docs/experiments/E062_stack.md): the context-coded anchor coordinates
(E057, gsclab.models.context_octree; with E059's snapped anchors when the encoder snaps them), the features-first
mask coder (E056, gsclab.models.features_first_mask) and ReCo-P's per-anchor quantisation steps (E060,
gsclab.models.cosa_reco_posthoc). It is a codec class: nothing is trained with it (gsclab.stack_recode).

The features-first decoder decodes the features before the mask, so the features' step factors may not weigh the
active count: `model.reco_step_mask_free = [feat]` (the fit leaves those two weights at 0); the offsets' and the
Gaussian scaling's factors use the mask, which the features-first decoder leaves in `_decoded_offset_mask`.
compress(): O3's official container with ReCo-P's steps and E057's coordinates, then E056's transcoding (whose
check decodes the official container with this class in COSA's order, mask before offsets).

The standard head (E065, H65): `reco_step_head = "mlp"`, `reco_step_hidden = 8`, no neighbours (P3(8), fitted by
gsclab.stack_recode --head p3); E062 measured the linear head (P0).
"""
from .features_first_mask import FeaturesFirstMask            # first: makes COSA importable
from .context_octree import ContextOctree                       # noqa: E402
from . import cosa_reco_posthoc                                  # noqa: E402

ModelConfig, ExperimentConfig, load_config = (cosa_reco_posthoc.ModelConfig, cosa_reco_posthoc.ExperimentConfig,
                                              cosa_reco_posthoc.load_config)


class CompressedGaussianModel(ContextOctree, FeaturesFirstMask, cosa_reco_posthoc.CompressedGaussianModel):
    pass
