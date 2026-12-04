"""O3 (gsclab.models.cosa_orbit, Orbit-T with per-channel steps) with the features-first mask coder (E056,
gsclab.models.features_first_mask): the same training; compress() transcodes O3's container, decompress() decodes
the features before the mask.

    python -m gsclab.models.cosa_orbit_ffmask <config> [dotlist overrides]
"""
import os
import sys

import torch

from .features_first_mask import FeaturesFirstMask            # first: makes COSA importable
from . import cosa_orbit                                         # noqa: E402  (isort: skip)
from scaffold_codec.train import main as train_main             # noqa: E402

ModelConfig, ExperimentConfig, load_config = cosa_orbit.ModelConfig, cosa_orbit.ExperimentConfig, cosa_orbit.load_config


class CompressedGaussianModel(FeaturesFirstMask, cosa_orbit.CompressedGaussianModel):
    pass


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
