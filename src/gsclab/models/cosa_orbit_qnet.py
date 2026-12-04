"""O3 (gsclab.models.cosa_orbit) with quantised sent networks (E058, gsclab.models.quantized_networks): every coded
nn.Linear weight sent as `model.network_bits`-bit integers with fp16 row scales, trained with fake quantisation (the
folded Orbit-T gauge included). network_bits=16 is O3, bit for bit.

    python -m gsclab.models.cosa_orbit_qnet <config> model.network_bits=8 [dotlist overrides]
"""
import os
import sys
from dataclasses import dataclass, field

import torch

from ..paths import ensure_cosa_importable

ensure_cosa_importable()
from scaffold_codec.train import main as train_main  # noqa: E402

from . import cosa_orbit  # noqa: E402
from .quantized_networks import QuantizedNetworks  # noqa: E402


@dataclass
class ModelConfig(cosa_orbit.ModelConfig):
    network_bits: int = 16


@dataclass
class ExperimentConfig(cosa_orbit.ExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    return cfg


class CompressedGaussianModel(QuantizedNetworks, cosa_orbit.CompressedGaussianModel):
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
