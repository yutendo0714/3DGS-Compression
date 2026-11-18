"""Set-R, stage A (E030): Scaffold-GS 15K whose render MLP rows follow the offsets' rank instead of the slot index.

    python -m gsclab.models.scaffold_rank <scaffold config> [dotlist overrides]
    GSCLAB_GPU_FRACTION=0.33 python -m gsclab.jobs scaffold ... --scaffold rank    # with a GPU memory cap

With GSCLAB_GPU_FRACTION set, the process's GPU memory is capped at that fraction of the card, so a run beside the
E023 pool fails with an out-of-memory error instead of spilling into shared memory (which slows every job).

The official renderer ties output row k of the opacity / colour / covariance MLPs to offset slot k. The slot
index is a label every Gaussian carries, so the codec must send which slots survive (the mask pattern) and the
offsets in slot order. Here row r goes to the anchor's offset of rank r: the offsets are ordered by the
projection of their world displacement (offset * scaling[:3]) on a fixed direction DIRECTION, ties (the
all-zero initial offsets) in slot order. Which Gaussians an anchor renders then depends only on the set of its
offsets: permuting its slots renders the same Gaussians. The labels are gsclab.models.rank_labels'; the
direction gives the same order in COSA's isotropic offset coordinates (o * s_xyz / max s_xyz, the same
displacement direction), so the rank carries over to the codec stage.

Everything else is the official Scaffold-GS 15K stage: no new parameters, the slot MLPs keep their per-row
weights, and the densification statistics stay per offset (the opacity mask is returned in offset order).
"""
import os
import sys

import torch
from einops import repeat

import scaffold.model as scaffold_model
import scaffold.renderer as scaffold_renderer
import scaffold.train as scaffold_train

from .rank_labels import DIRECTION, by_rank, offset_rank


class RankGaussianModel(scaffold_model.GaussianModel):
    rank_labels = True


_official_generate = scaffold_renderer.generate_neural_gaussians


def generate_neural_gaussians(viewpoint_camera, pc, visible_mask=None, is_training=False):
    """scaffold.renderer.generate_neural_gaussians with the MLP rows assigned by offset rank (RankGaussianModel)."""
    if not getattr(pc, "rank_labels", False):
        return _official_generate(viewpoint_camera, pc, visible_mask, is_training)
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device)
    feat = pc._anchor_feat[visible_mask]
    anchor = pc.get_anchor[visible_mask]
    grid_offsets = pc._offset[visible_mask]
    grid_scaling = pc.get_scaling[visible_mask]

    ob_view = anchor - viewpoint_camera.camera_center
    ob_dist = ob_view.norm(dim=1, keepdim=True)
    ob_view = ob_view / ob_dist
    distance_context = ob_dist / pc.spatial_lr_scale
    if pc.use_feat_bank:
        cat_view = torch.cat([ob_view, ob_dist], dim=1)
        bank_weight = pc.get_featurebank_mlp(cat_view).unsqueeze(dim=1)
        feat = feat.unsqueeze(dim=-1)
        feat = (feat[:, ::4, :1].repeat([1, 4, 1]) * bank_weight[:, :, :1]
                + feat[:, ::2, :1].repeat([1, 2, 1]) * bank_weight[:, :, 1:2]
                + feat[:, ::1, :1] * bank_weight[:, :, 2:])
        feat = feat.squeeze(dim=-1)
    cat_local_view = torch.cat([feat, ob_view, distance_context], dim=1)
    cat_local_view_wodist = torch.cat([feat, ob_view], dim=1)
    if pc.appearance_dim > 0:
        camera_indicies = torch.ones_like(cat_local_view[:, 0], dtype=torch.long, device=ob_dist.device) * viewpoint_camera.uid
        appearance = pc.get_appearance(camera_indicies)

    rank = offset_rank(grid_offsets, grid_scaling)
    neural_opacity = pc.get_opacity_mlp(cat_local_view if pc.add_opacity_dist else cat_local_view_wodist)
    neural_opacity = by_rank(neural_opacity, rank, 1)
    mask = (neural_opacity > 0.0).view(-1)
    opacity = neural_opacity[mask]

    color_input = cat_local_view if pc.add_color_dist else cat_local_view_wodist
    if pc.appearance_dim > 0:
        color_input = torch.cat([color_input, appearance], dim=1)
    color = by_rank(pc.get_color_mlp(color_input), rank, 3)
    scale_rot = by_rank(pc.get_cov_mlp(cat_local_view if pc.add_cov_dist else cat_local_view_wodist), rank, 7)
    offsets = grid_offsets.view([-1, 3])

    concatenated = torch.cat([grid_scaling, anchor], dim=-1)
    concatenated_repeated = repeat(concatenated, "n (c) -> (n k) (c)", k=pc.n_offsets)
    concatenated_all = torch.cat([concatenated_repeated, color, scale_rot, offsets], dim=-1)
    masked = concatenated_all[mask]
    scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split([6, 3, 3, 7, 3], dim=-1)
    scaling = scaling_repeat[:, 3:] * torch.sigmoid(scale_rot[:, :3])
    rot = pc.rotation_activation(scale_rot[:, 3:7])
    xyz = repeat_anchor + offsets * scaling_repeat[:, :3]
    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    return xyz, color, opacity, scaling, rot


scaffold_renderer.generate_neural_gaussians = generate_neural_gaussians
scaffold_train.GaussianModel = RankGaussianModel


FRACTION_ENV = "GSCLAB_GPU_FRACTION"


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get(FRACTION_ENV)
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    print(f"[scaffold_rank] render MLP rows by offset rank along {DIRECTION} (normalised); "
          f"GPU memory cap {fraction or 'none'}", flush=True)
    sys.argv = [sys.argv[0], *argv]
    return scaffold_train.main()


if __name__ == "__main__":
    sys.exit(main())
