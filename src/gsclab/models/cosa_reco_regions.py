"""ReCo-S2, region form (E032): per-anchor quantisation steps from transmitted region codes, on Orbit-T.

    python -m gsclab.models.cosa_reco_regions <config> [dotlist overrides]

Extra `model.*` fields (`reco_step_streams: []` = gsclab.models.cosa_orbit_gl unchanged; every Orbit field keeps
its meaning):
- `reco_step_streams` (list of str): the streams whose step adapts, any of "offset", "gaussian_scaling", "feat".
- `reco_step_block` (int): block size B in anchor-grid cells (E029's best region form: 128).
- `reco_step_range` (float): R; a code a maps to the log step factor R tanh(a / R).
- `reco_step_code_step` (float): quantisation step of the codes (0.25, as E026 / E029's region codes).

The partition is the decoder's: anchor i (integer grid coordinate q, decoded before any attribute) falls in block
floor(q / B). Every occupied block j owns one code a_jk per adapted stream k, quantised like COSA's anchor latents
(scale 1 / code_step: uniform noise in training, rounding at compress) and coded under a factorised discretised
Gaussian with mean 0 and a learned scale index per stream, in a stream after the official container (as ReCo-T's
codes, gsclab.models.cosa_reco). Anchor i is coded in stream k with the log step factor

    l_ik = c_{b(i)k} - mean over anchors of c_{b(.)k},   c = R tanh(â / R),

through ReCo-S's coding (gsclab.models.cosa_reco_steps: steps 1/(s e^l), scale index shifted by l / Delta, the
StepCoder at compress and decompress). The two fixes of E022's failure hold by construction: the steps have zero
mean per stream, so the level stays with the global coding scale; and no network reads the codes, so their rate
gradient reaches nothing but the codes (ReCo-S's head weakened the anchor latent through the context).

Training: the code noise is drawn once per iteration, so the rate and the distortion see the same steps; the codes'
bits are added to the anchor-latent rate and the codes follow the anchor-latent learning-rate schedule (as ReCo-T).
Blocks whose anchors were all pruned are not sent.
"""
import dataclasses
import math
import sys
from dataclasses import dataclass, field

import torch
from torch import nn

from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.entropy import gaussian_log_prob, gaussian_scale_index_for_scale, indexed_gaussian_scale
from scaffold_codec.train import main as train_main

from . import cosa_reco_steps

SCALE_INIT = 2.0          # initial std of the code prior, in symbols (code steps)
INDEX_GAIN = 10.0         # scale index = index(SCALE_INIT) + gain * reco_step_scale_param


@dataclass
class ModelConfig(cosa_reco_steps.ModelConfig):
    reco_step_block: int = 128
    reco_step_code_step: float = 0.25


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
    assert set(m.reco_step_streams) <= set(cosa_reco_steps.STREAMS) and \
        len(set(m.reco_step_streams)) == len(m.reco_step_streams), \
        f"reco_step_streams must be distinct entries of {cosa_reco_steps.STREAMS}"
    assert m.reco_step_range > 0 and m.reco_step_block > 0 and m.reco_step_code_step > 0
    return cfg


class CompressedGaussianModel(cosa_reco_steps.CompressedGaussianModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.reco_step_codes = nn.Parameter(torch.zeros(0, len(cfg.reco_step_streams)))
        self.reco_step_keys = None           # sorted keys of the blocks that own a row of reco_step_codes
        self._reco_code_noise = None         # drawn once per training iteration
        self._reco_code_bits = None
        self._reco_code_pending = None       # the code stream, while decompressing
        if self.reco_steps_active:
            del self.reco_step_head          # the steps come from the codes, not from a network
            self.reco_step_scale_param = nn.Parameter(torch.zeros(len(cfg.reco_step_streams)))

    # ------------------------------------------------------------------ partition and codes

    @property
    def footer_streams(self) -> tuple[str, ...]:
        """Streams appended after the official container (read back to front by gsclab.bitstream.ledger)."""
        return ("reco_codes",) if self.reco_steps_active else ()

    @property
    def code_scale(self) -> float:
        return 1.0 / float(self.cfg.reco_step_code_step)

    @property
    def code_scale_index(self) -> torch.Tensor:
        return gaussian_scale_index_for_scale(SCALE_INIT) + INDEX_GAIN * self.reco_step_scale_param

    def block_keys(self) -> torch.Tensor:
        """Block key of every anchor (a function of its decoded integer coordinate only)."""
        size = int(self.cfg.reco_step_block)
        q = self.anchor_coords.long()
        blocks = torch.div(q, size, rounding_mode="floor")
        extent = torch.div(self.coord_shape.long().to(q.device), size, rounding_mode="floor") + 1
        return (blocks[:, 0] * extent[1] + blocks[:, 1]) * extent[2] + blocks[:, 2]

    def block_rows(self) -> torch.Tensor:
        keys = self.block_keys()
        rows = torch.searchsorted(self.reco_step_keys, keys)
        assert torch.equal(self.reco_step_keys[rows.clamp_max(len(self.reco_step_keys) - 1)], keys), \
            "anchor outside the region partition"
        return rows

    @torch.no_grad()
    def initialize_codes(self, codes=None, keys=None):
        """One code row per occupied block (zeros unless `codes` are given)."""
        device = self.anchor.device
        self.reco_step_keys = torch.unique(self.block_keys()) if keys is None else keys.to(device)
        self.reco_step_codes = nn.Parameter(
            torch.zeros(len(self.reco_step_keys), len(self.cfg.reco_step_streams), device=device) if codes is None
            else codes.to(device=device, dtype=torch.float32).contiguous())

    def load_scaffold_model(self, path):
        super().load_scaffold_model(path)
        if self.reco_steps_active:
            self.initialize_codes()

    def checkpoint_dict(self, iteration: int):
        checkpoint = super().checkpoint_dict(iteration)
        if self.reco_steps_active:
            checkpoint["reco_step_keys"] = self.reco_step_keys.detach().cpu()
        return checkpoint

    def restore_model_state(self, checkpoint):
        super().restore_model_state(checkpoint)
        if self.reco_steps_active:
            self.initialize_codes(codes=checkpoint["model_state"]["reco_step_codes"], keys=checkpoint["reco_step_keys"])

    def coded_model_parameters(self):
        # the codes travel in their own stream; the scale parameter is coded (fp16) with the networks
        for name, parameter in super().coded_model_parameters():
            if name != "reco_step_codes":
                yield name, parameter

    # ------------------------------------------------------------------ the step factors

    def fuse_anchor_latent(self, context, latent):
        if self.reco_steps_active:
            if self._reco_code_pending is not None:      # decompress: the anchors are known now
                self.decode_codes(self._reco_code_pending)
                self._reco_code_pending = None
            self._reco_code_noise = (torch.rand_like(self.reco_step_codes) - 0.5) if self.training else None
            self._reco_code_bits = None      # charged once per pass, from the evaluation that feeds the rate
        return super().fuse_anchor_latent(context, latent)

    def code_symbols(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(symbols of every block's codes, scale index of their prior): noisy in training, rounded otherwise."""
        s = self.code_scale
        if self._reco_code_noise is not None:
            return self.reco_step_codes * s + self._reco_code_noise, self.code_scale_index
        return torch.round(self.reco_step_codes * s), self.code_scale_index.round()

    def reco_head_log_steps(self, context):
        """(N, streams) zero-mean log step factors from the blocks' codes.

        The first evaluation of a pass (the one that feeds the rate) also sets the codes' bits; COSA backpropagates
        the rate before rendering, so the later evaluation for the distortion builds its own graph and charges nothing."""
        s = self.code_scale
        rows = self.block_rows()
        if self._reco_code_bits is None:
            symbols, index = self.code_symbols()
            occupied = torch.unique(rows)
            scale = indexed_gaussian_scale(index)[None].expand(len(occupied), -1)
            self._reco_code_bits = -gaussian_log_prob(symbols[occupied], scale).sum() / math.log(2.0)
        symbols, _ = self.code_symbols()
        r = self.cfg.reco_step_range
        c = (r * torch.tanh(symbols / s / r))[rows]
        return c - c.mean(0, keepdim=True)

    def forward(self, rd_iteration: int):
        rate, extra = super().forward(rd_iteration)
        if self.reco_steps_active and self._reco_code_bits is not None:
            rate = dataclasses.replace(rate, anchor_latent_bits=rate.anchor_latent_bits + self._reco_code_bits)
        return rate, extra

    # ------------------------------------------------------------------ optimisation

    def training_setup(self, train_cfg):
        super().training_setup(train_cfg)
        if not self.reco_steps_active:
            return
        own = {id(self.reco_step_codes)}
        for group in self.optimizer.param_groups:
            if group["name"] == "codec":
                group["params"] = [p for p in group["params"] if id(p) not in own]
        self.optimizer.add_param_group({"params": [self.reco_step_codes], "lr": 0.0, "name": "reco_step_codes"})

    def update_learning_rate(self, iteration: int, rd_iteration: int):
        super().update_learning_rate(iteration, rd_iteration)
        for group in self.optimizer.param_groups:
            if group["name"] == "reco_step_codes":
                group["lr"] = self.lr_schedules["anchor_latent"](max(rd_iteration - 1, 0))

    # ------------------------------------------------------------------ bitstream

    @torch.no_grad()
    def encode_codes(self) -> bytes:
        coder = cosa_reco_steps.IndexedGaussianCoder(self.cfg.rans_block_count)
        occupied = torch.searchsorted(self.reco_step_keys, torch.unique(self.block_keys()))
        values = self.reco_step_codes[occupied]
        assert torch.round(values * self.code_scale).abs().max() < 1024, "region code outside the rANS table range"
        index = self.code_scale_index[None].expand_as(values)
        return coder.encode(values, torch.zeros_like(values), index, self.code_scale)

    @torch.no_grad()
    def decode_codes(self, stream: bytes):
        coder = cosa_reco_steps.IndexedGaussianCoder(self.cfg.rans_block_count)
        keys = torch.unique(self.block_keys())
        shape = torch.Size((len(keys), len(self.cfg.reco_step_streams)))
        index = self.code_scale_index[None].expand(shape)
        codes = coder.decode(stream, torch.zeros(shape, device=self.anchor.device), index, self.code_scale, shape)
        self.initialize_codes(codes=codes, keys=keys)

    def compress(self) -> bytes:
        official = super().compress()
        if not self.reco_steps_active:
            return official
        stream = self.encode_codes()
        return official + stream + len(stream).to_bytes(4, "little")

    def decompress(self, bitstream: bytes):
        if not self.reco_steps_active:
            return super().decompress(bitstream)
        length = int.from_bytes(bitstream[-4:], "little")
        self._reco_code_pending = bitstream[-4 - length:-4]
        return super().decompress(bitstream[:-4 - length])


def main(argv=None):
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    return train_main(CompressedGaussianModel, load_config)


if __name__ == "__main__":
    sys.exit(main())
