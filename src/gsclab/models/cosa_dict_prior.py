"""COSA float codec with a pretrained dictionary block shared, frozen and not sent, and COSA's entropy model trained and
sent per scene from a pretraining's values (E048; candidate 6 of docs/RESEARCH_PLAN.md section 7).

    python -m gsclab.models.cosa_dict_prior <config> [dotlist overrides] model.orbit_linear=true \
        model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64 model.shared_prior=<shared_prior.pt>
    GSCLAB_GPU_FRACTION=0.3 ...                          # caps the process's GPU memory (beside other jobs)

`model.shared_prior` is a file of gsclab.models.shared_prior (learnt by gsclab.models.cosa_prior_pretrain: E041's PD6,
E045's P6). Its two parts play different roles here:
- the dictionary block (gsclab.models.shared_prior.DICT_MODULES; with dict_entries > 0): installed and frozen, kept by
  the encoder and the decoder, not sent (checked by fingerprint at the reload and at compress, as in E041);
- COSA's entropy model after the coordinate encoder (gsclab.models.shared_prior.PRIOR_MODULES): the scene's starting
  values only. It is trained with the scene's codec networks (COSA's learning rates) and sent with them in fp16, as
  O3 sends its own (19,504 parameters, 39,008 B, with the scene's parts).
COSA re-initialises the entropy heads when it reads the Scaffold-GS model; the starting values are put back after that,
as E041 does. The scene's own parts (the coordinate encoder, the length-unit layers) keep COSA's start, as in E041.
Without a dictionary (dict_entries = 0) nothing is shared and the file gives the starting values only (E048's A).
The gauge must be Orbit-L or none, as for E041's shared prior: the values were learnt in Orbit-L's coordinates.
An empty `shared_prior` is gsclab.models.cosa_orbit_dict unchanged.
"""
import os
import sys

import torch

from scaffold_codec.train import main as train_main

from . import cosa_orbit_dict, cosa_shared_prior, shared_prior

ModelConfig = cosa_shared_prior.ModelConfig
ExperimentConfig = cosa_shared_prior.ExperimentConfig
load_config = cosa_shared_prior.load_config


class CompressedGaussianModel(cosa_shared_prior.CompressedGaussianModel):
    def __init__(self, cfg):
        cosa_orbit_dict.CompressedGaussianModel.__init__(self, cfg)      # not E041's install (all frozen, not sent)
        self.shared_prior_fingerprint = None
        self._shared_payload = None                                      # keeps E041's reinstall off
        self._start_payload = None
        if cfg.shared_prior:
            self._start_payload = shared_prior.load(cfg.shared_prior)
            self.install_start()

    def shared_module_names(self):
        """What stays shared, frozen and unsent: the dictionary block (nothing without one)."""
        return shared_prior.DICT_MODULES if self.dict_active else ()

    def start_names(self) -> list[str]:
        """The parameters the file holds: COSA's prior (and the dictionary block), as the pretraining shared them."""
        modules = shared_prior.PRIOR_MODULES + (shared_prior.DICT_MODULES if self.dict_active else ())
        return [n for n, _ in self.named_parameters() if shared_prior.is_shared(n, modules)]

    @torch.no_grad()
    def install_start(self) -> None:
        payload = self._start_payload
        names = self.start_names()
        assert sorted(names) == list(payload["names"]), \
            f"the file and the model disagree on the prior (dictionary settings?): {sorted(set(names) ^ set(payload['names']))}"
        params = dict(self.named_parameters())
        for key, value in payload["state"].items():
            assert params[key].shape == value.shape, f"{key}: {tuple(params[key].shape)} vs {tuple(value.shape)}"
            params[key].copy_(value.to(device=params[key].device, dtype=params[key].dtype))
        for name in shared_prior.shared_names(self):                    # the dictionary block
            params[name].requires_grad_(False)
        digest = shared_prior.current_fingerprint(self)
        assert self.shared_prior_fingerprint in (None, digest), "the dictionary differs from the one installed first"
        self.shared_prior_fingerprint = digest

    def load_scaffold_model(self, path):
        # COSA re-initialises every entropy head here; the starting values (and the dictionary) are put back
        super().load_scaffold_model(path)
        if self._start_payload is not None:
            self.install_start()


def main(argv=None):
    """Train (scaffold_codec.train's main) with this model; GSCLAB_GPU_FRACTION caps the process's GPU memory."""
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    return train_main(CompressedGaussianModel, load_config)


if __name__ == "__main__":
    raise SystemExit(main())
