"""Set-R, stage B (E031): Orbit-T (gsclab.models.cosa_orbit) with the render MLP rows assigned by the offsets' rank.

    python -m gsclab.models.cosa_orbit_rank <config> [dotlist overrides]
    GSCLAB_GPU_FRACTION=0.33 python -m gsclab.jobs cosa ... --variant orbit_rank    # with a GPU memory cap

Extra `model.*` fields (all off = gsclab.models.cosa_orbit as configured):
- `rank_renderer` (bool): row r of the opacity / colour / covariance MLPs goes to the anchor's active offset of
  rank r, the inactive offsets following (gsclab.models.rank_labels.active_rank: the projection of the
  displacement on a fixed direction, ties in slot order). A decoder has only the active offsets, so the labels are
  ranks among them, and an anchor renders the same Gaussians whatever slots hold them. In training "active" is the
  forward value of COSA's straight-through mask, so switching a slot off moves the later offsets of its anchor up
  one row. Start from a rank-labelled Scaffold-GS 15K checkpoint (gsclab.models.scaffold_rank, E030).
- `rank_canonical_order` (bool, needs `rank_renderer`): after the final mask pruning, every `rank_sort_every`
  iterations and before compress, the active offsets of every anchor are moved to slots 0..K-1 in rank order,
  together with their mask logits and optimizer state (as gsclab.models.cosa_set does for Set-T). Rendering does
  not change. The coded mask pattern then only carries K, at the cost of the official pattern histogram, and the
  per-slot offset entropy model sees the offsets by rank. The official decoder is used unchanged.
- `rank_sort_every` (int).
"""
import os
import sys
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

import scaffold_codec.renderer as cosa_renderer
from scaffold_codec.train import main as train_main

from . import cosa_orbit
from .rank_labels import active_rank, by_rank


@dataclass
class ModelConfig(cosa_orbit.ModelConfig):
    rank_renderer: bool = False
    rank_canonical_order: bool = False
    rank_sort_every: int = 500


@dataclass
class ExperimentConfig(cosa_orbit.ExperimentConfig):
    model: ModelConfig = field(default_factory=ModelConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert cfg.model.rank_renderer or not cfg.model.rank_canonical_order, "canonical order needs the rank renderer"
    return cfg


_official_generate = cosa_renderer.generate_neural_gaussians


def generate_neural_gaussians(viewpoint_camera, model, attrs=None, visible_mask=None, is_training=False):
    """scaffold_codec.renderer.generate_neural_gaussians with the MLP rows assigned by rank among active offsets."""
    if not getattr(model.cfg, "rank_renderer", False):
        return _official_generate(viewpoint_camera, model, attrs, visible_mask, is_training)
    if visible_mask is None:
        visible_mask = torch.ones(model.anchor.shape[0], dtype=torch.bool, device=model.anchor.device)
    if attrs is None:
        attrs = model.raw_attrs()
    feat, offsets, log_position_scaling, log_gaussian_scaling = attrs
    feat = feat[visible_mask]
    anchor = model.anchor[visible_mask]
    offsets = offsets[visible_mask]
    position_scaling = log_position_scaling[visible_mask].exp()
    gaussian_scaling = log_gaussian_scaling[visible_mask].exp()
    offset_mask = model.offset_mask()[visible_mask]
    rank = active_rank(offsets, position_scaling, offset_mask.detach().float() > 0.5)
    offset_mask = offset_mask.reshape(-1, 1)

    view = anchor - viewpoint_camera.camera_center
    distance = view.norm(dim=1, keepdim=True)
    view = view / distance
    distance_context = distance / model.distance_scale
    feat_view = torch.cat((feat, view), dim=1)
    uses_distance = model.cfg.add_opacity_dist or model.cfg.add_color_dist or model.cfg.add_cov_dist
    feat_view_distance = torch.cat((feat, view, distance_context), dim=1) if uses_distance else None

    opacity_input = feat_view_distance if model.cfg.add_opacity_dist else feat_view
    neural_opacity = by_rank(model.mlp_opacity(opacity_input), rank, 1)
    selection_mask = neural_opacity[:, 0] > 0.0
    if not is_training:
        selection_mask &= offset_mask[:, 0].bool()
    opacity = neural_opacity[selection_mask]
    if is_training:
        selected_offset_mask = offset_mask[selection_mask]
        opacity = opacity * selected_offset_mask

    color_input = feat_view_distance if model.cfg.add_color_dist else feat_view
    color = by_rank(model.mlp_color(color_input), rank, 3)
    covariance_input = feat_view_distance if model.cfg.add_cov_dist else feat_view
    scale_rotation = by_rank(model.mlp_cov(covariance_input), rank, 7)

    repeated = torch.cat((position_scaling, gaussian_scaling, anchor), 1).repeat_interleave(model.cfg.n_offsets, 0)
    combined = torch.cat((repeated, color, scale_rotation, offsets.reshape(-1, 3)), dim=1)[selection_mask]
    (repeated_position_scaling, repeated_gaussian_scaling, repeated_anchor, color, scale_rotation,
     offsets) = combined.split((position_scaling.shape[1], 3, 3, 3, 7, 3), dim=1)
    scaling = repeated_gaussian_scaling * torch.sigmoid(scale_rotation[:, :3])
    if is_training:
        scaling = scaling * selected_offset_mask
    rotation = F.normalize(scale_rotation[:, 3:7], dim=-1)
    xyz = repeated_anchor + offsets * repeated_position_scaling
    if is_training:
        return xyz, color, opacity, scaling, rotation, neural_opacity, selection_mask
    return xyz, color, opacity, scaling, rotation


cosa_renderer.generate_neural_gaussians = generate_neural_gaussians


class CompressedGaussianModel(cosa_orbit.CompressedGaussianModel):
    def apply_offset_mask(self, finalize=True, preserve_optimizer=0):
        stats = super().apply_offset_mask(finalize=finalize, preserve_optimizer=preserve_optimizer)
        if finalize and self.cfg.rank_canonical_order:
            self.canonicalize_slots()
        return stats

    def update_learning_rate(self, iteration, rd_iteration):
        super().update_learning_rate(iteration, rd_iteration)
        every = self.cfg.rank_sort_every
        if self.cfg.rank_canonical_order and self.hard_offset_mask is not None and every and iteration % every == 0:
            self.canonicalize_slots()

    @torch.no_grad()
    def canonicalize_slots(self):
        """Active offsets to slots 0..K-1 in rank order, the inactive ones after; mask logits and optimizer state follow."""
        mask = self.hard_offset_mask.bool()
        rank = active_rank(self.offset, self.log_position_scaling.exp(), mask)
        order = torch.argsort(rank, dim=1)                          # order[i, r]: the slot holding rank r
        gather3 = lambda t: torch.gather(t, 1, order[:, :, None].expand_as(t))
        self.offset.data = gather3(self.offset.data).contiguous()
        self.offset_mask_logits.data = torch.gather(self.offset_mask_logits.data, 1, order).contiguous()
        self.hard_offset_mask = torch.gather(self.hard_offset_mask, 1, order).contiguous()
        if self.optimizer is not None:
            state = self.optimizer.state.get(self.offset, {})
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if name in state:
                    state[name] = gather3(state[name]).contiguous()

    def compress(self) -> bytes:
        if self.cfg.rank_canonical_order and self.hard_offset_mask is not None:
            self.canonicalize_slots()
        return super().compress()


def main(argv=None):
    """Train (scaffold_codec.train's main) with this model; GSCLAB_GPU_FRACTION caps the process's GPU memory."""
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    print(f"[cosa_orbit_rank] GPU memory cap {fraction or 'none'}", flush=True)
    return train_main(CompressedGaussianModel, load_config)


if __name__ == "__main__":
    sys.exit(main())
