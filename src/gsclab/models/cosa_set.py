"""Set-T (E014): COSA-GS float codec with a slot-free renderer and a canonical slot order.

    python -m gsclab.models.cosa_set <config> [dotlist overrides]

Extra `model.*` fields (all off = the official float codec):
- `set_renderer` (bool): the three slot-specific render MLPs are replaced by an anchor stage
  h = ReLU(W [f, v, d]) evaluated once per anchor and one Gaussian head shared by every slot,
  (opacity, colour, scale, rotation) = MLP([h, φ(o_k)]) with φ(o) = [o, sin(2ʲπo), cos(2ʲπo)].
  A Gaussian's attributes then follow its offset, so the rendered set does not depend on
  which slot holds which Gaussian (SET_COSA.md §2). The new MLPs are distilled from the
  Scaffold-GS slot MLPs when the Scaffold checkpoint is loaded (`set_distill_steps`), then
  trained with the official schedule (learning rate of `mlp_cov`). Only they are transmitted.
- `set_hidden` (int), `set_fourier` (int): width of both stages and number of octaves of φ.
- `set_activation_checkpoint` (bool, default on): in training, the shared head's activations
  (n·K rows) are recomputed in the backward pass instead of being stored (torch.utils.checkpoint);
  the same values and gradients for about 2.5 GB less GPU memory at 222K anchors (E017).
- `set_canonical_order` (bool, needs `set_renderer`): after the final mask pruning, every
  `set_sort_every` iterations and before compress, the active Gaussians of every anchor are
  moved to slots 0..K−1 in a fixed order (lexicographic in the quantised offset, x first),
  together with their optimizer state. The coded mask pattern then only carries K and the
  per-slot offset entropy model sees order statistics (SET_COSA.md §4). The decoder needs no
  change: it decodes slots 0..K−1 and the renderer does not care about the order.
"""
import math
import sys
from pathlib import Path
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import scaffold_codec.renderer as cosa_renderer
from scaffold_codec.config import ExperimentConfig as FloatExperimentConfig
from scaffold_codec.config import ModelConfig as FloatModelConfig
from scaffold_codec.model import CompressedGaussianModel as FloatModel
from scaffold_codec.train import main as train_main

SLOT_MLPS = ("mlp_opacity.", "mlp_cov.", "mlp_color.")


@dataclass
class ModelConfig(FloatModelConfig):
    set_renderer: bool = False
    set_hidden: int = 64
    set_fourier: int = 2
    set_distill_steps: int = 2000
    set_canonical_order: bool = False
    set_sort_every: int = 500
    set_activation_checkpoint: bool = True


@dataclass
class ExperimentConfig(FloatExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert cfg.model.set_renderer or not cfg.model.set_canonical_order, "canonical order needs the slot-free renderer"
    return cfg


def offset_embedding(offsets: torch.Tensor, octaves: int) -> torch.Tensor:
    angles = torch.cat([offsets * (math.pi * 2 ** j) for j in range(octaves)], -1)
    return torch.cat((offsets, angles.sin(), angles.cos()), -1)


def slot_free_outputs(model, feat_view_distance: torch.Tensor, offsets: torch.Tensor):
    """(opacity (tanh), colour (sigmoid), raw scale/rotation) of every slot, shape (n·K, ·)."""
    n, k, _ = offsets.shape
    h = model.mlp_set_anchor(feat_view_distance)
    out = model.mlp_set_gaussian(torch.cat(
        (h.repeat_interleave(k, 0), offset_embedding(offsets.reshape(n * k, 3), model.cfg.set_fourier)), 1))
    return out[:, :1].tanh(), out[:, 1:4].sigmoid(), out[:, 4:11]


_official_generate = cosa_renderer.generate_neural_gaussians


def generate_neural_gaussians(viewpoint_camera, model, attrs=None, visible_mask=None, is_training=False):
    """`scaffold_codec.renderer.generate_neural_gaussians` with the slot-free head (same outputs)."""
    if not getattr(model.cfg, "set_renderer", False):
        return _official_generate(viewpoint_camera, model, attrs, visible_mask, is_training)
    if visible_mask is None:
        visible_mask = torch.ones(model.anchor.shape[0], dtype=torch.bool, device=model.anchor.device)
    if attrs is None:
        attrs = model.raw_attrs()
    feat, offsets, log_position_scaling, log_gaussian_scaling = attrs
    feat, anchor, offsets = feat[visible_mask], model.anchor[visible_mask], offsets[visible_mask]
    position_scaling = log_position_scaling[visible_mask].exp()
    gaussian_scaling = log_gaussian_scaling[visible_mask].exp()
    offset_mask = model.offset_mask()[visible_mask].reshape(-1, 1)
    view = anchor - viewpoint_camera.camera_center
    distance = view.norm(dim=1, keepdim=True)
    feat_view_distance = torch.cat((feat, view / distance, distance / model.distance_scale), 1)
    if is_training and torch.is_grad_enabled() and getattr(model.cfg, "set_activation_checkpoint", False):
        neural_opacity, color, scale_rotation = checkpoint(slot_free_outputs, model, feat_view_distance, offsets,
                                                           use_reentrant=False)
    else:
        neural_opacity, color, scale_rotation = slot_free_outputs(model, feat_view_distance, offsets)

    k = model.cfg.n_offsets
    selection_mask = neural_opacity[:, 0] > 0.0
    if not is_training:
        selection_mask &= offset_mask[:, 0].bool()
    opacity = neural_opacity[selection_mask]
    if is_training:
        selected_offset_mask = offset_mask[selection_mask]
        opacity = opacity * selected_offset_mask
    repeated = torch.cat((position_scaling, gaussian_scaling, anchor), 1).repeat_interleave(k, 0)
    combined = torch.cat((repeated, color, scale_rotation, offsets.reshape(-1, 3)), 1)[selection_mask]
    (repeated_position_scaling, repeated_gaussian_scaling, repeated_anchor, color, scale_rotation,
     offsets) = combined.split((position_scaling.shape[1], 3, 3, 3, 7, 3), dim=1)
    scaling = repeated_gaussian_scaling * torch.sigmoid(scale_rotation[:, :3])
    if is_training:
        scaling = scaling * selected_offset_mask
    rotation = torch.nn.functional.normalize(scale_rotation[:, 3:7], dim=-1)
    xyz = repeated_anchor + offsets * repeated_position_scaling
    if is_training:
        return xyz, color, opacity, scaling, rotation, neural_opacity, selection_mask
    return xyz, color, opacity, scaling, rotation


cosa_renderer.generate_neural_gaussians = generate_neural_gaussians


class CompressedGaussianModel(FloatModel):
    def __init__(self, cfg: ModelConfig):
        super().__init__(cfg)
        self.last_prune_iteration = None
        if cfg.set_renderer:
            inputs = cfg.anchor_feat_channels + 3 + 1
            embedding = 3 * (1 + 2 * cfg.set_fourier)
            self.mlp_set_anchor = nn.Sequential(nn.Linear(inputs, cfg.set_hidden), nn.ReLU(True))
            self.mlp_set_gaussian = nn.Sequential(nn.Linear(cfg.set_hidden + embedding, cfg.set_hidden), nn.ReLU(True),
                                                  nn.Linear(cfg.set_hidden, 11))

    def set_parameters(self):
        return [*self.mlp_set_anchor.parameters(), *self.mlp_set_gaussian.parameters()]

    def coded_model_parameters(self):
        for name, parameter in super().coded_model_parameters():
            if not (self.cfg.set_renderer and name.startswith(SLOT_MLPS)):
                yield name, parameter

    # training ---------------------------------------------------------------

    def training_setup(self, train_cfg):
        super().training_setup(train_cfg)
        if not self.cfg.set_renderer:
            return
        own = {id(p) for p in self.set_parameters()}
        for group in self.optimizer.param_groups:
            if group["name"] == "codec":
                group["params"] = [p for p in group["params"] if id(p) not in own]
        self.codec_parameters = [p for p in self.codec_parameters if id(p) not in own]
        self.optimizer.add_param_group({"params": self.set_parameters(), "lr": train_cfg.mlp_cov_lr_init, "name": "mlp_set"})
        self.lr_schedules["mlp_set"] = lambda _: train_cfg.mlp_cov_lr_init

    def load_scaffold_model(self, path):
        super().load_scaffold_model(path)
        if not self.cfg.set_renderer:
            return
        trained = Path(path) / "set_mlp.pt"   # written by gsclab.models.scaffold_set
        if trained.exists():
            state = torch.load(trained, map_location=self.anchor.device, weights_only=True)
            assert (state["hidden"], state["fourier"]) == (self.cfg.set_hidden, self.cfg.set_fourier), state
            self.mlp_set_anchor.load_state_dict(state["mlp_set_anchor"])
            self.mlp_set_gaussian.load_state_dict(state["mlp_set_gaussian"])
        elif self.cfg.set_distill_steps > 0:
            self.distill_slot_mlps(self.cfg.set_distill_steps)

    def distill_slot_mlps(self, steps: int, batch: int = 32768, seed: int = 0):
        """Regress the slot-free head onto the Scaffold-GS slot MLPs (all slots, random views)."""
        generator = torch.Generator(device=self.anchor.device).manual_seed(seed)
        optimizer = torch.optim.Adam(self.set_parameters(), lr=1e-3)
        n = self.anchor.shape[0]
        for _ in range(steps):
            index = torch.randint(0, n, (batch,), device=self.anchor.device, generator=generator)
            view = torch.nn.functional.normalize(torch.randn(batch, 3, device=self.anchor.device, generator=generator), dim=1)
            distance = 0.2 + 1.8 * torch.rand(batch, 1, device=self.anchor.device, generator=generator)
            feat = self.anchor_feat[index].detach()
            with torch.no_grad():
                target_opacity = self.mlp_opacity(torch.cat((feat, view, distance), 1)).reshape(-1, 1)
                target_cov = self.mlp_cov(torch.cat((feat, view, distance), 1)).reshape(-1, 7)
                color_input = torch.cat((feat, view, distance), 1) if self.cfg.add_color_dist else torch.cat((feat, view), 1)
                target_color = self.mlp_color(color_input).reshape(-1, 3)
            opacity, color, scale_rotation = slot_free_outputs(self, torch.cat((feat, view, distance), 1),
                                                               self.offset[index].detach())
            loss = ((opacity - target_opacity) ** 2).mean() + ((color - target_color) ** 2).mean() \
                + ((scale_rotation - target_cov) ** 2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        self.distill_loss = float(loss)

    def apply_offset_mask(self, finalize=True, preserve_optimizer=0):
        stats = super().apply_offset_mask(finalize=finalize, preserve_optimizer=preserve_optimizer)
        if finalize and self.cfg.set_canonical_order:
            self.canonicalize_slots()
            self.sorted_after_prune = True
        return stats

    def update_learning_rate(self, iteration, rd_iteration):
        super().update_learning_rate(iteration, rd_iteration)
        every = self.cfg.set_sort_every
        if (self.cfg.set_canonical_order and self.hard_offset_mask is not None and every
                and iteration % every == 0):
            self.canonicalize_slots()

    @torch.no_grad()
    def canonicalize_slots(self):
        """Active Gaussians first, then lexicographic in the quantised offset; optimizer state follows."""
        mask = self.hard_offset_mask.bool()
        step = 1.0 / (self.log_offset_coding_scale.exp() + 1e-8)
        q = torch.round(self.offset / step).long()
        q = q - q.amin(dim=(0, 1), keepdim=True)
        span = int(q.max()) + 1
        key = (((~mask).long() * span + q[..., 0]) * span + q[..., 1]) * span + q[..., 2]
        order = key.argsort(dim=1, stable=True)
        gather3 = lambda t: torch.gather(t, 1, order[:, :, None].expand_as(t))
        self.offset.data = gather3(self.offset.data).contiguous()
        self.offset_mask_logits.data = torch.gather(self.offset_mask_logits.data, 1, order).contiguous()
        self.hard_offset_mask = torch.gather(self.hard_offset_mask, 1, order).contiguous()
        if self.optimizer is not None:
            state = self.optimizer.state.get(self.offset, {})
            for key_name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key_name in state:
                    state[key_name] = gather3(state[key_name]).contiguous()

    def compress(self) -> bytes:
        if self.cfg.set_canonical_order and self.hard_offset_mask is not None:
            self.canonicalize_slots()
        return super().compress()


if __name__ == "__main__":
    sys.exit(train_main(CompressedGaussianModel, load_config))
