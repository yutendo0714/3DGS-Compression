"""ReCo-P (E060): Orbit-T (O3) coded with per-anchor quantisation steps from a linear predictor that the encoder fits
after training (gsclab.reco_recode); nothing is trained with it, so this is a codec class, not a training module.

The step head reads what the decoder holds before the offsets. COSA decodes the geometry, the anchor latents, the
fused anchor context c (24 ch), the position scaling, the offset mask, and then the offsets, the Gaussian scaling and
the features (scaffold_codec.model.decompress). Its inputs are f_i = [c_i, the decoded log position scaling, the
number of active offsets] (26 numbers). They are standardised with a transmitted mean and scale,
x = (f - mu) / sigma, and give one log step factor per anchor i and adapted stream k:

    l_ik = clamp(W_k [x, x^2] + b_k, -R, R) + beta          (R = reco_step_range; beta common to the streams)

The steps are applied as in ReCo-S (gsclab.models.cosa_reco_steps.StepCoder): symbols = round((v - mean) s e^l), the
scale index shifted by l / Delta, so that the index keeps meaning sigma in units of 1/s.

The head's numbers (mu, sigma, W, b, beta: 212 for three streams) are coded model parameters. compress() rounds them
to fp16 with the other networks before it codes anything, so the encoder and the decoder use the same values. The
container is O3's with 424 more bytes in its model state. The decoder must be this class (a decoder change).

The factors are computed at the first adapted coder call (the offsets), when both sides hold the position scaling
and the mask. The encoder's dequantised position scaling and the decoder's decoded one are the tensor that
predict_offset_and_log_gaussian_scaling receives on both sides, the one COSA's offset prior reads. The active count
is the popcount of the encoder's hard mask or of the decoded mask symbols. With every head number at 0 (as built),
the factors are 0 and the attribute streams are O3's bit for bit.

`reco_step_mask_free` lists the streams whose factors a decoder may need before the mask (E056's features-first
order decodes the features before the mask: gsclab.models.cosa_stack, E062): their rows weigh the active count (and
its square) by 0, so their factors are computed with any count; the other streams' factors wait for the mask, which
the features-first decoder leaves in `_decoded_offset_mask`.
"""
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.entropy import IndexedGaussianCoder

from . import cosa_orbit
from .cosa_reco_steps import STREAMS, StepCoder

EXTRA_INPUTS = 2        # the decoded log position scaling and the number of active offsets, after the context


@dataclass
class ModelConfig(cosa_orbit.ModelConfig):
    reco_step_streams: list[str] = field(default_factory=list)
    reco_step_range: float = 2.0
    reco_step_mask_free: list[str] = field(default_factory=list)


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    m = cfg.model
    assert set(m.reco_step_streams) <= set(STREAMS) and len(set(m.reco_step_streams)) == len(m.reco_step_streams), \
        f"reco_step_streams must be distinct entries of {STREAMS}"
    assert m.reco_step_range > 0
    assert set(m.reco_step_mask_free) <= set(m.reco_step_streams), "mask-free streams must be adapted streams"
    return cfg


class CompressedGaussianModel(cosa_orbit.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.reco_step_columns = {name: i for i, name in enumerate(cfg.reco_step_streams)}
        if self.reco_steps_active:
            inputs, streams = self.reco_head_inputs, len(cfg.reco_step_streams)
            self.reco_feature_mean = nn.Parameter(torch.zeros(inputs))
            self.reco_feature_scale = nn.Parameter(torch.ones(inputs))
            self.reco_step_weight = nn.Parameter(torch.zeros(streams, 2 * inputs))
            self.reco_step_bias = nn.Parameter(torch.zeros(streams))
            self.reco_step_shift = nn.Parameter(torch.zeros(1))
        self._reco_context = None                # the fused context of the current compress / decompress
        self._reco_log_position_scaling = None   # the (de)quantised position scaling the offset prior read
        self._reco_log_steps = None              # (N, streams), computed at the first adapted coder call
        self._reco_steps_with_mask = False       # whether they were computed with the mask (else mask-free rows only)
        self._decoded_mask_symbols = None        # set by decode_offset_mask during decompress
        self._decoded_offset_mask = None         # set by the features-first decoder (gsclab.models.features_first_mask)

    @property
    def reco_steps_active(self) -> bool:
        return len(self.cfg.reco_step_streams) > 0

    @property
    def reco_head_inputs(self) -> int:
        return self.cfg.anchor_context_channels + EXTRA_INPUTS

    def reco_head_parameters(self) -> list:
        return [self.reco_feature_mean, self.reco_feature_scale, self.reco_step_weight, self.reco_step_bias,
                self.reco_step_shift]

    def gaussian_coder_class(self, block_count):   # the official code calls self.gaussian_coder_class(block_count)
        return StepCoder(self, block_count) if self.reco_steps_active else IndexedGaussianCoder(block_count)

    # ------------------------------------------------------------------ the head

    def reco_features(self, context, log_position_scaling, active):
        """(N, 2F) inputs of the linear head: [x, x^2], x the standardised [c, log position scaling, active offsets]."""
        n = context.shape[0]
        f = torch.cat([context.float(), log_position_scaling.float().reshape(n, -1), active.float().reshape(n, 1)], 1)
        x = (f - self.reco_feature_mean) / self.reco_feature_scale
        return torch.cat([x, x.square()], 1)

    def reco_log_steps(self, context, log_position_scaling, active, shift=None):
        """(N, streams) log step factors; `shift` replaces beta (the encoder's search), None reads the parameter."""
        r = self.reco_features(context, log_position_scaling, active) @ self.reco_step_weight.T + self.reco_step_bias
        bound = self.cfg.reco_step_range
        return r.clamp(-bound, bound) + (self.reco_step_shift if shift is None else shift)

    @torch.no_grad()
    def set_reco_head(self, mean, scale, weight, bias, shift):
        for parameter, value in zip(self.reco_head_parameters(), (mean, scale, weight, bias, shift)):
            parameter.copy_(torch.as_tensor(value, dtype=parameter.dtype).reshape(parameter.shape))

    @torch.no_grad()
    def encoder_head_inputs(self):
        """(fused context, dequantised log position scaling, active offsets per anchor) as compress() hands them to
        the head: the same calls in the same order (construct_anchor_context, the position scaling prior,
        quantize_position_scaling, the hard mask)."""
        context, _, _ = self.construct_anchor_context()
        mean, _ = self.position_scaling_entropy(context).chunk(2, 1)
        _, log_position_scaling = self.quantize_position_scaling(self.log_position_scaling, mean)
        return context, log_position_scaling, self.offset_mask().bool().sum(1)

    # ------------------------------------------------------------------ what both sides capture

    def fuse_anchor_latent(self, context, latent):
        fused = super().fuse_anchor_latent(context, latent)
        if self.reco_steps_active:
            self._reco_context = fused.detach()
            self._reco_log_position_scaling = None
            self._reco_log_steps = None
            self._reco_steps_with_mask = False
            self._decoded_mask_symbols = None
            self._decoded_offset_mask = None
        return fused

    def predict_offset_and_log_gaussian_scaling(self, context, log_position_scaling):
        if self.reco_steps_active:
            self._reco_log_position_scaling = log_position_scaling.detach()
        return super().predict_offset_and_log_gaussian_scaling(context, log_position_scaling)

    def decode_offset_mask(self, stream, cdf, count):
        symbols = super().decode_offset_mask(stream, cdf, count)
        self._decoded_mask_symbols = torch.as_tensor(symbols).to(self.anchor.device).long()
        return symbols

    def coding_mask(self, encoding: bool):
        """(N, n_offsets) bool: the encoder's hard mask, the features-first decoder's mask or the decoded symbols'
        bits; None while a decoder has not decoded the mask yet."""
        if encoding:
            return self.offset_mask().bool()
        if self._decoded_offset_mask is not None:
            return self._decoded_offset_mask.bool()
        if self._decoded_mask_symbols is None:
            return None
        shifts = torch.arange(self.cfg.n_offsets - 1, -1, -1, device=self.anchor.device)
        return ((self._decoded_mask_symbols[:, None] >> shifts) & 1).bool()

    def active_input_weights(self, stream: str) -> torch.Tensor:
        """The weights of `stream`'s row on the active count and on its square."""
        inputs = self.reco_head_inputs
        return self.reco_step_weight[self.reco_step_columns[stream], [inputs - 1, 2 * inputs - 1]]

    # ------------------------------------------------------------------ the coder's view (StepCoder.adapt)

    def anchor_log_steps(self, stream: str, encoding: bool):
        """(N,) log step factors of `stream`, or None if it is not adapted."""
        column = self.reco_step_columns.get(stream)
        if column is None:
            return None
        mask = self.coding_mask(encoding)
        if self._reco_log_steps is None or (mask is not None and not self._reco_steps_with_mask):
            assert self._reco_context is not None and self._reco_log_position_scaling is not None, \
                "the head's inputs were not captured before the first adapted stream"
            if mask is None:                     # a features-first decoder, before the mask: mask-free rows only
                assert stream in self.cfg.reco_step_mask_free, f"{stream}'s step factors need the mask"
                assert all(bool((self.active_input_weights(s) == 0).all()) for s in self.cfg.reco_step_mask_free), \
                    "a mask-free stream weighs the active count"
                active = torch.zeros(self._reco_context.shape[0], device=self._reco_context.device)
            else:
                active = mask.sum(1)
            with torch.no_grad():
                self._reco_log_steps = self.reco_log_steps(self._reco_context, self._reco_log_position_scaling, active)
            self._reco_steps_with_mask = mask is not None
        elif not self._reco_steps_with_mask:
            assert stream in self.cfg.reco_step_mask_free, f"{stream}'s step factors need the mask"
        return self._reco_log_steps[:, column]

    def element_log_steps(self, shape, encoding: bool):
        """Log step factor of every element of a coder call, identified by its shape (as ReCo-S)."""
        n, channels = self.anchor.shape[0], self.cfg.anchor_feat_channels
        if len(shape) == 2 and shape[0] == n and shape[1] == channels:
            stream = "feat"
        elif len(shape) == 2 and shape[0] == n and shape[1] == 3:
            stream = "gaussian_scaling"
        elif len(shape) == 1:
            stream = "offset"
        else:
            return None                                  # anchor latents, position scaling: official steps
        log_step = self.anchor_log_steps(stream, encoding)
        if log_step is None:
            return None
        assert log_step.shape[0] == n, "the step factors were not computed for these anchors"
        if stream != "offset":
            return log_step[:, None].expand(shape)
        mask = self.coding_mask(encoding)
        assert mask is not None, "the offsets' elements need the mask"
        active = mask[:, :, None].expand(-1, -1, 3)
        values = log_step[:, None, None].expand(active.shape)[active]
        assert values.shape == shape, "offset elements do not match the active mask"
        return values
