"""ReCo-T (E016): COSA-GS float codec with decoder-deterministic region codes in the context.

    python -m gsclab.models.cosa_reco <config> [dotlist overrides]

Extra `model.*` fields (`reco_blocks: []` = the official float codec, bit for bit):
- `reco_blocks` (list of int): block sizes in anchor-grid cells, coarse to fine, e.g. [128, 32].
- `reco_channels` (int): code channels per level.

The partition is the decoder's: every anchor's integer grid coordinate q (COSA's
`anchor_coords`, decoded by the octree before any attribute) falls in the block floor(q / B)
of each level. Every occupied block of a level owns a code a ∈ R^L, quantised and coded like
COSA's anchor latents (fixed coding scale s = `anchor_latent_coding_scale_init`, uniform noise
in training, rounding at compress) under a factorised discretised Gaussian with mean 0 and a
learned scale index per (level, channel) (index(0.5) + 10·θ, θ coded). The anchor geometry context becomes

    g_i = coord_encoder(x_i) + reco_encoder([â_1(i), …, â_K(i), u_1(i)]),

u_1 the anchor's position inside its coarsest block in [−1, 1]^3, the last layer of
reco_encoder starting at zero (so training starts from the official context). g_i feeds the
anchor-latent prior and, fused with the latent, every attribute prior, as in COSA; the
renderer is untouched. This is the region code a_j and shared predictor G of the proposal's
ReCo-A (designs/RECO_GS.md §2.1–2.3) without the discrete dictionary.

Bitstream: the official container, then the code stream (per level: 4-byte length + COSA's
indexed-Gaussian rANS stream of the occupied blocks' symbols in increasing block key), then a
4-byte length of the code stream. The decoder strips the footer, decodes the coordinates and
the model state (official), derives the occupied blocks from the decoded coordinates, decodes
their codes and then the attributes with the extended context.

Training: the codes' bits are added to the anchor-latent rate (same weight and warm-up), the
codes are trained with the anchor-latent learning-rate schedule and COSA's codec gradient clip.
Blocks whose anchors were all pruned cost nothing and are not sent.
"""
import dataclasses
import math
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.config import ModelConfig as FloatModelConfig
from scaffold_codec.entropy import gaussian_log_prob, gaussian_scale_index_for_scale, indexed_gaussian_scale
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main

RECO_SCALE_INIT = 0.5      # initial std (in symbols) of the code prior
RECO_INDEX_GAIN = 10.0     # scale index = index(RECO_SCALE_INIT) + gain * reco_scale_param: a single learned index moves
                           # ~0.001 per Adam step at the codec learning rate, about 10x slower than COSA's MLP-predicted ones


@dataclass
class ModelConfig(FloatModelConfig):
    reco_blocks: list[int] = field(default_factory=list)
    reco_channels: int = 4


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


class CompressedGaussianModel(FloatModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.reco_codes = nn.ParameterList()
        self.reco_keys: list[torch.Tensor] = []        # sorted block keys owning a row of reco_codes[level]
        self._reco_bits = None
        self._reco_pending = None
        if self.reco_active:
            levels, channels, context = len(cfg.reco_blocks), cfg.reco_channels, cfg.anchor_context_channels
            self.reco_encoder = nn.Sequential(nn.Linear(levels * channels + 3, context), nn.GELU(),
                                              nn.Linear(context, context))
            nn.init.zeros_(self.reco_encoder[-1].weight)
            nn.init.zeros_(self.reco_encoder[-1].bias)
            self.reco_scale_param = nn.Parameter(torch.zeros(levels, channels))

    # ------------------------------------------------------------------ partition

    @property
    def reco_active(self) -> bool:
        return len(self.cfg.reco_blocks) > 0

    @property
    def footer_streams(self) -> tuple[str, ...]:
        """Streams appended after the official container (read back to front by gsclab.bitstream.ledger)."""
        return ("reco_codes",) if self.reco_active else ()

    @property
    def reco_scale_index(self) -> torch.Tensor:
        """(levels, channels) scale index of the code prior (a function of the coded `reco_scale_param`)."""
        return gaussian_scale_index_for_scale(RECO_SCALE_INIT) + RECO_INDEX_GAIN * self.reco_scale_param

    @property
    def reco_coding_scale(self) -> float:
        return float(self.cfg.anchor_latent_coding_scale_init)

    def reco_block_keys(self, level: int) -> torch.Tensor:
        """Block key of every anchor at `level` (a function of its decoded integer coordinate only)."""
        size = int(self.cfg.reco_blocks[level])
        q = self.anchor_coords.long()
        blocks = torch.div(q, size, rounding_mode="floor")
        extent = torch.div(self.coord_shape.long().to(q.device), size, rounding_mode="floor") + 1
        return (blocks[:, 0] * extent[1] + blocks[:, 1]) * extent[2] + blocks[:, 2]

    def reco_local_coord(self) -> torch.Tensor:
        size = int(self.cfg.reco_blocks[0])
        q = self.anchor_coords.long()
        inside = q - torch.div(q, size, rounding_mode="floor") * size
        return (inside.float() + 0.5) / size * 2.0 - 1.0

    def reco_rows(self, level: int) -> torch.Tensor:
        keys = self.reco_block_keys(level)
        rows = torch.searchsorted(self.reco_keys[level], keys)
        assert torch.equal(self.reco_keys[level][rows.clamp_max(len(self.reco_keys[level]) - 1)], keys), \
            "anchor outside the region partition"
        return rows

    @torch.no_grad()
    def reco_initialize(self, codes=None, keys=None):
        """One code row per occupied block of every level (zeros unless `codes` are given)."""
        device = self.anchor.device
        self.reco_keys = [torch.unique(self.reco_block_keys(level)) if keys is None else keys[level].to(device)
                          for level in range(len(self.cfg.reco_blocks))]
        self.reco_codes = nn.ParameterList([
            nn.Parameter(torch.zeros(len(k), self.cfg.reco_channels, device=device) if codes is None
                         else codes[level].to(device=device, dtype=torch.float32).contiguous())
            for level, k in enumerate(self.reco_keys)])

    def load_scaffold_model(self, path):
        super().load_scaffold_model(path)
        if self.reco_active:
            self.reco_initialize()

    def checkpoint_dict(self, iteration: int):
        checkpoint = super().checkpoint_dict(iteration)
        if self.reco_active:
            checkpoint["reco_keys"] = [k.detach().cpu() for k in self.reco_keys]
        return checkpoint

    def restore_model_state(self, checkpoint):
        super().restore_model_state(checkpoint)
        if self.reco_active:
            state = checkpoint["model_state"]
            codes = [state[f"reco_codes.{level}"] for level in range(len(self.cfg.reco_blocks))]
            self.reco_initialize(codes=codes, keys=checkpoint["reco_keys"])

    # ------------------------------------------------------------------ context and rate

    def coded_model_parameters(self):
        # the codes travel in their own stream; reco_encoder and reco_scale_param are coded (fp16) like COSA's networks
        for name, parameter in super().coded_model_parameters():
            if not name.startswith("reco_codes."):
                yield name, parameter

    def construct_anchor_geometry_context(self):
        context = super().construct_anchor_geometry_context()
        if not self.reco_active:
            return context
        if self._reco_pending is not None:
            self.decode_reco_codes(self._reco_pending)
            self._reco_pending = None
        s = self.reco_coding_scale
        bits = context.new_zeros(())
        inputs = []
        for level, code in enumerate(self.reco_codes):
            rows = self.reco_rows(level)
            occupied = torch.unique(rows)
            if self.training:
                noise = torch.rand_like(code) - 0.5
                code_hat, symbols = code + noise / s, code * s + noise
                index = self.reco_scale_index[level]
            else:
                symbols = torch.round(code * s)
                code_hat = symbols / s
                index = self.reco_scale_index[level].round()
            log_prob = gaussian_log_prob(symbols[occupied], indexed_gaussian_scale(index)[None].expand(len(occupied), -1))
            bits = bits - log_prob.sum() / math.log(2.0)
            inputs.append(code_hat[rows])
        self._reco_bits = bits
        return context + self.reco_encoder(torch.cat((*inputs, self.reco_local_coord()), 1))

    def forward(self, rd_iteration: int):
        rate, extra = super().forward(rd_iteration)
        if self.reco_active:
            rate = dataclasses.replace(rate, anchor_latent_bits=rate.anchor_latent_bits + self._reco_bits)
        return rate, extra

    # ------------------------------------------------------------------ optimisation

    def training_setup(self, train_cfg):
        super().training_setup(train_cfg)
        if not self.reco_active:
            return
        codes = list(self.reco_codes)
        ids = {id(p) for p in codes}
        for group in self.optimizer.param_groups:
            if group["name"] == "codec":
                group["params"] = [p for p in group["params"] if id(p) not in ids]
        self.optimizer.add_param_group({"params": codes, "lr": 0.0, "name": "reco_codes"})
        # self.codec_parameters (COSA's joint gradient clip) already holds the codes, like the anchor latents

    def update_learning_rate(self, iteration: int, rd_iteration: int):
        super().update_learning_rate(iteration, rd_iteration)
        for group in self.optimizer.param_groups:
            if group["name"] == "reco_codes":
                group["lr"] = self.lr_schedules["anchor_latent"](max(rd_iteration - 1, 0))

    # ------------------------------------------------------------------ bitstream

    @torch.no_grad()
    def encode_reco_codes(self) -> bytes:
        coder = self.gaussian_coder_class(self.cfg.rans_block_count)
        s = self.reco_coding_scale
        parts = []
        for level, code in enumerate(self.reco_codes):
            keys = self.reco_block_keys(level)
            occupied = torch.searchsorted(self.reco_keys[level], torch.unique(keys))
            values = code[occupied]
            assert torch.round(values * s).abs().max() < 1024, "region code outside the rANS table range"
            index = self.reco_scale_index[level][None].expand_as(values)
            stream = coder.encode(values, torch.zeros_like(values), index, s)
            parts.append(len(stream).to_bytes(4, "little") + stream)
        return b"".join(parts)

    @torch.no_grad()
    def decode_reco_codes(self, stream: bytes):
        coder = self.gaussian_coder_class(self.cfg.rans_block_count)
        s = self.reco_coding_scale
        keys, codes, position = [], [], 0
        for level in range(len(self.cfg.reco_blocks)):
            length = int.from_bytes(stream[position:position + 4], "little")
            part = stream[position + 4:position + 4 + length]
            position += 4 + length
            level_keys = torch.unique(self.reco_block_keys(level))
            shape = torch.Size((len(level_keys), self.cfg.reco_channels))
            index = self.reco_scale_index[level][None].expand(shape)
            zeros = torch.zeros(shape, device=self.anchor.device)
            keys.append(level_keys)
            codes.append(coder.decode(part, zeros, index, s, shape))
        assert position == len(stream), "region code stream not fully consumed"
        self.reco_initialize(codes=codes, keys=keys)

    def compress(self) -> bytes:
        official = super().compress()
        if not self.reco_active:
            return official
        stream = self.encode_reco_codes()
        return official + stream + len(stream).to_bytes(4, "little")

    def decompress(self, bitstream: bytes):
        if not self.reco_active:
            return super().decompress(bitstream)
        length = int.from_bytes(bitstream[-4:], "little")
        self._reco_pending = bitstream[-4 - length:-4]
        return super().decompress(bitstream[:-4 - length])


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
