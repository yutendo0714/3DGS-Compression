"""Feature priors in channel slices decoded in order, with an optional dictionary: DCAE's entropy model in COSA
(the dictionary theme, form 1b; docs/RESEARCH_PLAN.md section 7, track A).

    python -m gsclab.models.cosa_orbit_slices <config> [dotlist overrides]

Extra `model.*` fields (`feat_slices: 0` = gsclab.models.cosa_orbit_gl unchanged, bit for bit; with
`orbit_rotation` and `orbit_channel_steps` that is Orbit-T, O3):
- `feat_slices` (int): S, the number of channel slices of the anchor feature (S divides its width).
- `slice_hidden` (int): hidden width of each slice's head.
- `slice_dict_entries` (int, 0 = no dictionary), `slice_dict_dim`, `slice_dict_hidden`: DCAE's dictionary.

COSA predicts the mean and the scale index of all 32 feature channels at once from the anchor's context c. DCAE
(Lu et al., CVPR 2025) codes its latent in channel slices: slice j's parameters come from the hyperprior and the
slices decoded before it, and a learnt dictionary D, read by cross-attention with that query, adds what the codec
learnt about typical structures. Here slice j (channels j*W .. (j+1)*W - 1 of the coded features, W = 32 / S)
has its own head,

    x_j = [c + FFN(softmax(Q_j [c, y^_<j] (D W_K)^T / tau) D), y^_<j],   (mean_j, index_j) = head_j(x_j),

(the dictionary term only with `slice_dict_entries` > 0: one table D, key projection and FFN for all slices, a
query projection Q_j per slice; the FFN's last layer starts at zero), y^ the decoded values
(mean + round((y - mean) s) / s; in training the same values with a straight-through gradient). The heads
replace COSA's feature head (which is no longer sent); everything else is the base codec's (Orbit-T's rate on the
coded coordinates y = f Q^T with per-channel steps).

The container keeps COSA's layout: the feature stream holds one rANS stream per slice (each after its 4-byte
length), so the decoder decodes slice by slice, each with the head that reads the slices before it. At compress
Orbit's gauge is folded as usual (features y d, render MLPs W Q^T / d), and the heads with it (columns of
y^_<j divided by d, the mean rows of slice j multiplied by d), so they predict the folded coordinates and the
decoder needs no gauge.
"""
import functools
import math
import os
import sys
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.entropy import IndexedGaussianCoder, gaussian_scale_index_for_scale
from scaffold_codec.train import main as train_main

from . import cosa_orbit_gl
from .cosa_orbit import RENDER_MLPS


@dataclass
class ModelConfig(cosa_orbit_gl.ModelConfig):
    feat_slices: int = 0
    slice_hidden: int = 32
    slice_dict_entries: int = 0
    slice_dict_dim: int = 16
    slice_dict_hidden: int = 32


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    m = cfg.model
    assert m.feat_slices >= 0 and (m.feat_slices == 0 or m.anchor_feat_channels % m.feat_slices == 0)
    if m.feat_slices:
        assert not (m.orbit_linear or m.orbit_klt), "the slice heads fold with Orbit-T's gauge only"
    return cfg


class SliceHeads(nn.Module):
    """One head per channel slice (and DCAE's dictionary); the inputs of slice j are [c, y^_<j]."""

    def __init__(self, context: int, channels: int, slices: int, hidden: int, entries: int, dim: int,
                 dict_hidden: int):
        super().__init__()
        self.context, self.width, self.slices = context, channels // slices, slices
        widths = [context + j * self.width for j in range(slices)]
        self.heads = nn.ModuleList(nn.Sequential(nn.Linear(w, hidden), nn.GELU(), nn.Linear(hidden, 2 * self.width))
                                   for w in widths)
        self.entries = entries
        if entries:
            generator = torch.Generator().manual_seed(0)
            self.table = nn.Parameter(torch.randn(entries, dim, generator=generator) * dim ** -0.5)
            self.key = nn.Linear(dim, dim, bias=False)
            self.queries = nn.ModuleList(nn.Linear(w, dim, bias=False) for w in widths)
            self.log_tau = nn.Parameter(torch.tensor(0.5 * math.log(dim)))
            self.ffn = nn.Sequential(nn.Linear(dim, dict_hidden), nn.GELU(), nn.Linear(dict_hidden, context))
        self.last_attention = None

    def columns(self, j: int) -> slice:
        return slice(j * self.width, (j + 1) * self.width)

    @torch.no_grad()
    def initialise(self):
        """As COSA's feature head: last layers at zero, means 0, scale index of sigma = 1 (dictionary output 0)."""
        for head in self.heads:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
            head[-1].bias[self.width:] = gaussian_scale_index_for_scale(1.0)
        if self.entries:
            nn.init.zeros_(self.ffn[-1].weight)
            nn.init.zeros_(self.ffn[-1].bias)

    def predict(self, j: int, context: torch.Tensor, decoded: list) -> tuple[torch.Tensor, torch.Tensor]:
        """(mean, scale index) of slice j from the context and the decoded slices before it. With gradients on,
        the head's inner activations are recomputed in the backward pass instead of kept (the same values and
        gradients; every anchor goes through every head at each training step, so they are the bulk of the
        slices' memory)."""
        if torch.is_grad_enabled():
            return tuple(checkpoint(self._predict, j, context, *decoded[:j], use_reentrant=False))
        return self._predict(j, context, *decoded[:j])

    def _predict(self, j: int, context: torch.Tensor, *decoded: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([context, *decoded[:j]], 1)
        if self.entries:
            attention = torch.softmax(self.queries[j](x) @ self.key(self.table).T / self.log_tau.exp(), -1)
            if j == 0:
                self.last_attention = attention.detach()
            x = torch.cat([context + self.ffn(attention @ self.table), *decoded[:j]], 1)
        return self.heads[j](x).chunk(2, 1)

    @torch.no_grad()
    def fold(self, d: torch.Tensor):
        """Predict y d from inputs [c, y^_<j d]: decoded columns / d, slice j's mean rows * d."""
        for j, head in enumerate(self.heads):
            before = d[:j * self.width]
            head[0].weight[:, self.context:] /= before
            if self.entries:
                self.queries[j].weight[:, self.context:] /= before
            rows = d[self.columns(j)]
            head[-1].weight[:self.width] *= rows[:, None]
            head[-1].bias[:self.width] *= rows


class SliceCoder(IndexedGaussianCoder):
    """COSA's Gaussian coder, except for the anchor features: one stream per slice, decoded slice by slice."""

    def __init__(self, block_count: int, model):
        super().__init__(block_count)
        self.model = model

    def encode(self, value, mean, scale_index, coding_scale) -> bytes:
        m = self.model
        if value is not m.anchor_feat:
            return super().encode(value, mean, scale_index, coding_scale)
        parts = []
        for j in range(m.feat_slice_entropy.slices):
            cols = m.feat_slice_entropy.columns(j)
            stream = super().encode(value[:, cols], mean[:, cols], scale_index[:, cols], coding_scale)
            parts.append(len(stream).to_bytes(4, "little") + stream)
        return b"".join(parts)

    def decode(self, stream, mean, scale_index, coding_scale, shape):
        m = self.model
        if not (m.slice_decoding and len(shape) == 2 and shape[1] == m.cfg.anchor_feat_channels):
            return super().decode(stream, mean, scale_index, coding_scale, shape)
        heads, context, decoded, position = m.feat_slice_entropy, m.slice_context, [], 0
        for j in range(heads.slices):
            length = int.from_bytes(stream[position:position + 4], "little")
            part = stream[position + 4:position + 4 + length]
            position += 4 + length
            slice_mean, slice_index = heads.predict(j, context, decoded)
            decoded.append(super().decode(part, slice_mean, slice_index, coding_scale,
                                          torch.Size((shape[0], heads.width))))
        assert position == len(stream), "feature stream longer than its slices"
        return torch.cat(decoded, 1)


class CompressedGaussianModel(cosa_orbit_gl.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.slice_decoding, self.slice_context, self._slice_init = False, None, False
        if self.slices_active:
            del self._modules["feat_context_entropy"]          # replaced by the slice heads, not sent
            self.feat_slice_entropy = SliceHeads(cfg.anchor_context_channels, cfg.anchor_feat_channels,
                                                 cfg.feat_slices, cfg.slice_hidden, cfg.slice_dict_entries,
                                                 cfg.slice_dict_dim, cfg.slice_dict_hidden)
            self.feat_slice_entropy.initialise()

    @property
    def slices_active(self) -> bool:
        return self.cfg.feat_slices > 0

    @property
    def feat_context_entropy(self):
        """COSA's feature head, or (slices) the callable that predicts every channel's (mean, index) as it does."""
        if not self.slices_active:
            return self._modules["feat_context_entropy"]
        if self._slice_init:
            return self._init_stand_in
        return self.slice_prior

    @property
    def gaussian_coder_class(self):
        if not self.slices_active:
            return IndexedGaussianCoder
        return functools.partial(SliceCoder, model=self)

    def slice_prior(self, context: torch.Tensor) -> torch.Tensor:
        """[means | indices] of all channels (COSA's layout), slice by slice from the decoded slices before; while
        decoding, the features are not known yet: the context is kept for SliceCoder and zeros are returned."""
        heads = self.feat_slice_entropy
        if self.slice_decoding:
            self.slice_context = context
            return context.new_zeros(context.shape[0], 2 * self.cfg.anchor_feat_channels)
        folded = not (self.orbit_generator.any() or self.orbit_log_channel_scale.any())
        y = self.anchor_feat if folded else self.anchor_feat @ self.orbit_q().T     # folded: exactly the coded values
        s = self.feat_coding_scales()
        means, indices, decoded = [], [], []
        for j in range(heads.slices):
            mean, index = heads.predict(j, context, decoded)
            cols = heads.columns(j)
            y_j, s_j = y[:, cols], s[cols]
            value = mean + ((y_j - mean) * s_j).round() / s_j
            decoded.append(y_j + (value - y_j).detach() if self.training else value)
            means.append(mean)
            indices.append(index)
        return torch.cat([*means, *indices], 1)

    def initialize_entropy_heads(self):
        if not self.slices_active:
            return super().initialize_entropy_heads()
        width = 2 * self.cfg.anchor_feat_channels
        object.__setattr__(self, "_init_stand_in", nn.Sequential(nn.Linear(1, width)))   # COSA's init writes here
        self._slice_init = True
        try:
            super().initialize_entropy_heads()
        finally:
            self._slice_init = False
            object.__delattr__(self, "_init_stand_in")
        self.feat_slice_entropy.initialise()

    def decompress(self, bitstream: bytes):
        self.slice_decoding = True
        try:
            return super().decompress(bitstream)
        finally:
            self.slice_decoding, self.slice_context = False, None

    def folded_tensors(self):
        if not self.slices_active:
            return super().folded_tensors()
        return [self.anchor_feat, self.orbit_generator, self.orbit_log_channel_scale,
                *(getattr(self, name)[0].weight for name in RENDER_MLPS), *self.feat_slice_entropy.parameters()]

    @torch.no_grad()
    def fold_gauge(self):
        if not self.slices_active:
            return super().fold_gauge()
        channels = self.cfg.anchor_feat_channels
        q = self.orbit_q()
        d = self.feat_coding_scales() / (self.log_feat_coding_scale.exp() + 1e-8)
        self.anchor_feat.copy_((self.anchor_feat @ q.T) * d)
        for name in RENDER_MLPS:
            weight = getattr(self, name)[0].weight
            weight[:, :channels] = weight[:, :channels] @ q.T / d
        self.feat_slice_entropy.fold(d)
        self.orbit_generator.zero_()
        self.orbit_log_channel_scale.zero_()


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
