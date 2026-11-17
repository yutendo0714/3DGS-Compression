"""ReCo-S: COSA-GS float codec with per-anchor quantisation steps predicted from the decoded context.

    python -m gsclab.models.cosa_reco_steps <config> [dotlist overrides]

Extra `model.*` fields (`reco_step_streams: []` = `gsclab.models.cosa_orbit_gl` unchanged, i.e. the official
float codec when its switches are off too; every Orbit field keeps its meaning):
- `reco_step_streams` (list of str): the streams whose step adapts per anchor, any of
  "offset", "gaussian_scaling", "feat".
- `reco_step_range` (float): the log step factor is R·tanh(r/R), so the factor stays in [e^−R, e^R].
- `reco_step_hidden` (int): width of the step head.

COSA quantises every stream with one global step 1/s (`log_*_coding_scale`) and lets the context predict
only the mean and the scale index. Here a small head reads COSA's fused anchor context c_i (geometry +
decoded anchor latent, the same tensor every attribute prior reads, available to the decoder before any
attribute) and gives one log step factor ℓ_{i,k} per anchor i and adapted stream k (last layer zero-initialised:
training starts at the official steps):

    symbols = round((x − μ)·s·g_{i,k}),   x̂ = μ + symbols / (s·g_{i,k}),   g = exp(ℓ),

the scale index of each element shifted by ℓ / Δ (Δ = COSA's log-scale spacing of the index table), so that the
head's index keeps meaning σ in units of 1/s. A larger g is a finer step (more bits, less distortion) for that
anchor: the spatial counterpart of Orbit-T's per-channel steps (docs/research_log/2026-11-14_orbit_generality.md,
ReCo-S). With Orbit's switches on, the steps multiply Orbit's per-channel scales in the coded coordinates.

Training: the uniform noise of each adapted element is u/(s·g) in the attribute and u in the symbols; bits as
COSA's (factorised discretised Gaussian). The rate trains the head and the context networks; the distortion trains
the head through the attribute noise (a second evaluation on the detached context, since COSA backpropagates the
rate before rendering). Compress / decompress run the official code with a wrapped Gaussian
coder that applies g and the index shift to the adapted streams (identified by shape: features (N, C),
Gaussian scaling (N, 3), offsets the flat active selection, decoded mask from `decode_offset_mask`); the
container is the official one, the head travels with the other networks (fp16). The decoder must be this
class (a decoder change): the official decoder would dequantise with the global steps.
"""
import math
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.entropy import (GAUSSIAN_SCALE_LEVELS, GAUSSIAN_SCALE_MAX, GAUSSIAN_SCALE_MIN, IndexedGaussianCoder,
                                    gaussian_log_prob, indexed_gaussian_scale)
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main

from . import cosa_orbit_gl

STREAMS = ("offset", "gaussian_scaling", "feat")
INDEX_STEP = math.log(GAUSSIAN_SCALE_MAX / GAUSSIAN_SCALE_MIN) / (GAUSSIAN_SCALE_LEVELS - 1)   # ln σ per index


@dataclass
class ModelConfig(cosa_orbit_gl.ModelConfig):
    reco_step_streams: list[str] = field(default_factory=list)
    reco_step_range: float = 2.0
    reco_step_hidden: int = 16


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    m = cfg.model
    assert not (m.orbit_linear and (m.orbit_rotation or m.orbit_channel_steps)), \
        "M = exp(G) already holds the rotation and the channel scales"
    assert set(m.reco_step_streams) <= set(STREAMS) and len(set(m.reco_step_streams)) == len(m.reco_step_streams), \
        f"reco_step_streams must be distinct entries of {STREAMS}"
    assert m.reco_step_range > 0 and m.reco_step_hidden > 0
    return cfg


class StepCoder:
    """COSA's IndexedGaussianCoder with the per-anchor steps of the adapted streams applied."""

    def __init__(self, model, block_count):
        self.inner = IndexedGaussianCoder(block_count)
        self.model = model

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def adapt(self, shape, mean, scale_index, coding_scale, encoding):
        log_step = self.model.element_log_steps(shape, encoding)
        if log_step is None:
            return mean, scale_index, coding_scale
        scale_index = torch.broadcast_to(scale_index, shape) + log_step / INDEX_STEP
        return mean, scale_index, coding_scale * log_step.exp()

    def encode(self, value, mean, scale_index, coding_scale):
        mean, scale_index, coding_scale = self.adapt(value.shape, mean, scale_index, coding_scale, True)
        return self.inner.encode(value, mean, scale_index, coding_scale)

    def decode(self, stream, mean, scale_index, coding_scale, shape):
        mean, scale_index, coding_scale = self.adapt(shape, mean, scale_index, coding_scale, False)
        return self.inner.decode(stream, mean, scale_index, coding_scale, shape)


class CompressedGaussianModel(cosa_orbit_gl.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.reco_step_columns = {name: i for i, name in enumerate(cfg.reco_step_streams)}
        if self.reco_steps_active:
            self.reco_step_head = nn.Sequential(nn.Linear(cfg.anchor_context_channels, cfg.reco_step_hidden), nn.GELU(),
                                                nn.Linear(cfg.reco_step_hidden, len(cfg.reco_step_streams)))
            nn.init.zeros_(self.reco_step_head[-1].weight)
            nn.init.zeros_(self.reco_step_head[-1].bias)
        self._reco_log_steps = None          # (N, streams), set whenever the fused context is built
        self._reco_context = None            # that context, detached (for the distortion's step factors)
        self._decoded_mask_symbols = None    # set by decode_offset_mask during decompress

    @property
    def reco_steps_active(self) -> bool:
        return len(self.cfg.reco_step_streams) > 0

    def gaussian_coder_class(self, block_count):  # the official code calls self.gaussian_coder_class(block_count)
        return StepCoder(self, block_count) if self.reco_steps_active else IndexedGaussianCoder(block_count)

    # ------------------------------------------------------------------ the step factors

    def reco_head_log_steps(self, context):
        r = self.cfg.reco_step_range
        return r * torch.tanh(self.reco_step_head(context) / r)

    def fuse_anchor_latent(self, context, latent):
        fused = super().fuse_anchor_latent(context, latent)
        if self.reco_steps_active:
            self._reco_log_steps = self.reco_head_log_steps(fused)
            self._reco_context = fused.detach()
        return fused

    def anchor_log_steps(self, stream: str):
        """(N,) log step factors of `stream`, or None if it is not adapted."""
        column = self.reco_step_columns.get(stream)
        return None if column is None else self._reco_log_steps[:, column]

    def element_log_steps(self, shape, encoding: bool):
        """Log step factor of every element of a coder call, identified by its shape."""
        n, channels = self.anchor.shape[0], self.cfg.anchor_feat_channels
        if len(shape) == 2 and shape[0] == n and shape[1] == channels:
            stream = "feat"
        elif len(shape) == 2 and shape[0] == n and shape[1] == 3:
            stream = "gaussian_scaling"
        elif len(shape) == 1:
            stream = "offset"
        else:
            return None                                  # anchor latents, position scaling: official steps
        log_step = self.anchor_log_steps(stream)
        if log_step is None:
            return None
        assert log_step.shape[0] == n, "the step factors were not computed for these anchors"
        if stream != "offset":
            return log_step[:, None].expand(shape)
        if encoding:
            mask = self.offset_mask().bool()
        else:
            shifts = torch.arange(self.cfg.n_offsets - 1, -1, -1, device=self.anchor.device)
            mask = ((self._decoded_mask_symbols[:, None] >> shifts) & 1).bool()
        active = mask[:, :, None].expand(-1, -1, 3)
        values = log_step[:, None, None].expand(active.shape)[active]
        assert values.shape == shape, "offset elements do not match the active mask"
        return values

    def decode_offset_mask(self, stream, cdf, count):
        symbols = super().decode_offset_mask(stream, cdf, count)
        self._decoded_mask_symbols = torch.as_tensor(symbols).to(self.anchor.device).long()
        return symbols

    # ------------------------------------------------------------------ training

    def forward(self, rd_iteration: int):
        rate, attr_quantization = super().forward(rd_iteration)
        if not self.reco_steps_active or attr_quantization[0] is None:
            return rate, attr_quantization
        feat_noise, offset_noise, position_mean, position_noise, gaussian_scaling_noise = attr_quantization
        # COSA backpropagates the rate before rendering, which frees the rate's graph; the attribute noise gets the
        # same step factors from a second head evaluation on the detached context, so the distortion trains the
        # head (the context networks stay trained by the rate only, as in COSA)
        log_steps = self.reco_head_log_steps(self._reco_context)
        factor = lambda stream: log_steps[:, self.reco_step_columns[stream]].exp()
        if "feat" in self.reco_step_columns:
            feat_noise = feat_noise / factor("feat")[:, None]                  # attribute noise u / (s·g)
        if "offset" in self.reco_step_columns:
            offset_noise = offset_noise / factor("offset")[:, None, None]
        if "gaussian_scaling" in self.reco_step_columns:
            gaussian_scaling_noise = gaussian_scaling_noise / factor("gaussian_scaling")[:, None]
        return rate, (feat_noise, offset_noise, position_mean, position_noise, gaussian_scaling_noise)

    def coded_feature(self):
        """(coordinates the feature head predicts, their coding scales) for the active Orbit form."""
        s0 = self.log_feat_coding_scale.exp() + 1e-8
        if self.cfg.orbit_linear:
            return self.anchor_feat @ self.orbit_m().T, s0
        if self.orbit_active:
            return self.anchor_feat @ self.orbit_q().T, self.feat_coding_scales()
        return self.anchor_feat, s0

    def compute_attr_bits(self, *args):
        bits = list(super().compute_attr_bits(*args))
        if not self.reco_steps_active:
            return tuple(bits)
        (_, _, offset_mean, offset_scale_index, gaussian_scaling_mean, gaussian_scaling_scale_index, feat_mean,
         feat_scale_index, offset_mask, anchor_mask, offset_coding_scale, gaussian_scaling_coding_scale,
         feat_noise, offset_noise, gaussian_scaling_noise) = args

        def stream_bits(residual, log_step, scale_index, noise):
            symbols = residual * log_step.exp()
            scale_index = scale_index + log_step / INDEX_STEP
            if self.training:
                symbols = symbols + noise
            else:
                symbols, scale_index = symbols.round(), scale_index.round()
            return -gaussian_log_prob(symbols, indexed_gaussian_scale(scale_index)) / math.log(2.0)

        if "offset" in self.reco_step_columns:
            log_step = self.anchor_log_steps("offset")[:, None, None].expand_as(self.offset)
            residual = (self.offset - offset_mean) * offset_coding_scale
            if self.hard_offset_mask is None:
                element = stream_bits(residual, log_step, offset_scale_index, offset_noise)
                bits[0] = (element * offset_mask[:, :, None]).sum()
            else:
                active = offset_mask[:, :, None].expand_as(self.offset)
                noise = offset_noise[active] if self.training else None
                bits[0] = stream_bits(residual[active], log_step[active], offset_scale_index[active], noise).sum()
        if "gaussian_scaling" in self.reco_step_columns:
            log_step = self.anchor_log_steps("gaussian_scaling")[:, None].expand_as(self.log_gaussian_scaling)
            residual = (self.log_gaussian_scaling - gaussian_scaling_mean) * gaussian_scaling_coding_scale
            element = stream_bits(residual, log_step, gaussian_scaling_scale_index, gaussian_scaling_noise)
            bits[2] = (element.sum(1) * anchor_mask).sum()
        if "feat" in self.reco_step_columns:
            y, scale = self.coded_feature()
            log_step = self.anchor_log_steps("feat")[:, None].expand_as(y)
            element = stream_bits((y - feat_mean) * scale, log_step, feat_scale_index, feat_noise)
            bits[3] = (element.sum(1) * anchor_mask).sum()
        return tuple(bits)


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
