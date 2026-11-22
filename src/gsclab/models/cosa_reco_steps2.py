"""ReCo-S2 (prepared for E029's branch): ReCo-S with the two fixes of E022's failure and the inputs of E029's predictor.

    python -m gsclab.models.cosa_reco_steps2 <config> [dotlist overrides]

Extra `model.*` fields (all off = gsclab.models.cosa_reco_steps, bit for bit):
- `reco_step_zero_mean` (bool): the log step factor of stream k is l_ik = c_ik - mean over anchors of c_.k, with
  c = R tanh(r / R) the ReCo-S head's output, so the level of every stream stays with its global coding scale. In
  E022 the level of g traded off with s and ran to the edge of the range, where tanh no longer learns.
- `reco_step_detach` (bool): the head reads the fused context detached, so its rate gradient trains the head
  only. In E022 it flowed through the context and weakened the anchor latent (bits moved from the latent to the
  features in all 12 runs).
- `reco_step_inputs` ("context" or "decoder"): what the head reads. "context" is ReCo-S's input, COSA's fused
  anchor context. "decoder" is the input of E029's ridge predictor (gsclab.probes.step_sources): the fused
  context, the decoded log position scaling and the number of active offsets, each standardised over the anchors
  (statistics without gradient), always detached. The decoder has all of them before the adapted streams (COSA
  decodes the position scaling and the mask first), so the steps are computed on first use, once both are known.

Coding, the rate and the distortion noise are ReCo-S's (StepCoder; decoder change).
"""
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.train import main as train_main

from . import cosa_reco_steps

INPUTS = ("context", "decoder")


@dataclass
class ModelConfig(cosa_reco_steps.ModelConfig):
    reco_step_zero_mean: bool = False
    reco_step_detach: bool = False
    reco_step_inputs: str = "context"


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    m = cfg.model                      # ReCo-S's checks, then the new field's
    assert not (m.orbit_linear and (m.orbit_rotation or m.orbit_channel_steps)), \
        "M = exp(G) already holds the rotation and the channel scales"
    assert set(m.reco_step_streams) <= set(cosa_reco_steps.STREAMS) and \
        len(set(m.reco_step_streams)) == len(m.reco_step_streams), f"reco_step_streams must be distinct entries of {cosa_reco_steps.STREAMS}"
    assert m.reco_step_range > 0 and m.reco_step_hidden > 0
    assert m.reco_step_inputs in INPUTS, f"reco_step_inputs must be one of {INPUTS}"
    return cfg


class CompressedGaussianModel(cosa_reco_steps.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        if self.reco_steps_active and cfg.reco_step_inputs == "decoder":
            self.reco_step_head = nn.Sequential(nn.Linear(cfg.anchor_context_channels + 2, cfg.reco_step_hidden), nn.GELU(),
                                                nn.Linear(cfg.reco_step_hidden, len(cfg.reco_step_streams)))
            nn.init.zeros_(self.reco_step_head[-1].weight)
            nn.init.zeros_(self.reco_step_head[-1].bias)
        self._reco_position = None          # the decoder-side log position scaling of this pass

    # ------------------------------------------------------------------ the head's inputs

    def active_offsets(self) -> torch.Tensor:
        """(N, 1) number of active offsets per anchor: the decoded mask while decoding, the model's own otherwise."""
        if self._decoded_mask_symbols is not None:
            shifts = torch.arange(self.cfg.n_offsets - 1, -1, -1, device=self.anchor.device)
            mask = (self._decoded_mask_symbols[:, None] >> shifts) & 1
        else:
            mask = self.offset_mask().detach() > 0.5
        return mask.sum(1, keepdim=True).float()

    def decoder_inputs(self) -> torch.Tensor:
        x = torch.cat((self._reco_context, self._reco_position.float().reshape(-1, 1), self.active_offsets()), 1)
        with torch.no_grad():
            mean, std = x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp_min(1e-6)
        return (x - mean) / std

    # ------------------------------------------------------------------ the step factors

    def fuse_anchor_latent(self, context, latent):
        self._reco_position = None          # this pass's position scaling is not known yet
        return super().fuse_anchor_latent(context, latent)

    def reco_head_log_steps(self, context):
        if self.cfg.reco_step_inputs == "decoder":
            if self._reco_position is None:
                return None                 # computed on first use (anchor_log_steps)
            x = self.decoder_inputs()
        else:
            x = context.detach() if self.cfg.reco_step_detach else context
        c = super().reco_head_log_steps(x)
        return c - c.mean(0, keepdim=True) if self.cfg.reco_step_zero_mean else c

    def predict_offset_and_log_gaussian_scaling(self, context, log_position_scaling):
        self._reco_position = log_position_scaling.detach()
        return super().predict_offset_and_log_gaussian_scaling(context, log_position_scaling)

    def anchor_log_steps(self, stream: str):
        if self.reco_steps_active and self._reco_log_steps is None:
            self._reco_log_steps = self.reco_head_log_steps(self._reco_context)
        return super().anchor_log_steps(stream)


def main(argv=None):
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    return train_main(CompressedGaussianModel, load_config)


if __name__ == "__main__":
    sys.exit(main())
