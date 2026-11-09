"""Slot-free Scaffold-GS (E014, E015): `scaffold.train` with the Set renderer of gsclab.models.cosa_set.

    python -m gsclab.models.scaffold_set <scaffold config> [dotlist overrides] [set.offset_init=uniform]

Identical to the official Scaffold-GS 15K stage except that every anchor's Gaussians come from
one anchor stage and a Gaussian head shared by all slots (as in gsclab.models.cosa_set),
trained with the learning-rate schedule of `mlp_cov`. The head sees the offset in the
isotropic scaling that COSA-GS converts Scaffold checkpoints to (o·s_xyz / max s_xyz), so the
hand-off to the codec stage is exact. The head is saved as `set_mlp.pt` next to the
(untrained) slot MLPs, which COSA's loader still reads; gsclab.models.cosa_set then loads it
instead of distilling. Densification is unchanged (it ignores optimizer groups named mlp*).

Offset initialisation (`set.offset_init`, stripped from the dotlist before Scaffold parses it):
  - `zeros` (default, E014): as official — every anchor, initial or grown, starts with all K
    offsets at 0. With a slot-shared head its K Gaussians are then identical.
  - `uniform` (E015): o_k ~ U[-1/2, 1/2]^3 in offset units (the anchor's own cell), for the
    initial anchors and for every anchor added by growing. Nothing else changes.
"""
import os
import sys

import torch
from torch import nn

import scaffold.model as scaffold_model
import scaffold.renderer as scaffold_renderer
import scaffold.train as scaffold_train

from .cosa_set import offset_embedding

SET_HIDDEN, SET_FOURIER = 64, 2   # = gsclab.models.cosa_set.ModelConfig defaults
OFFSET_INITS = ("zeros", "uniform")
OFFSET_INIT = "zeros"             # set from the command line by main()


def initial_offsets(like: torch.Tensor, mode: str) -> torch.Tensor:
    """Offsets for new anchors (shape (N, K, 3)): all zeros (official) or U[-1/2, 1/2]^3."""
    if mode == "zeros":
        return torch.zeros_like(like)
    if mode == "uniform":
        return torch.rand_like(like) - 0.5
    raise ValueError(f"set.offset_init must be one of {OFFSET_INITS}, got {mode!r}")


class SetGaussianModel(scaffold_model.GaussianModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        inputs = self.anchor_feat_channels + 3 + 1
        self.mlp_set_anchor = nn.Sequential(nn.Linear(inputs, SET_HIDDEN), nn.ReLU(True)).cuda()
        self.mlp_set_gaussian = nn.Sequential(nn.Linear(SET_HIDDEN + 3 * (1 + 2 * SET_FOURIER), SET_HIDDEN), nn.ReLU(True),
                                              nn.Linear(SET_HIDDEN, 11)).cuda()

    def set_parameters(self):
        return [*self.mlp_set_anchor.parameters(), *self.mlp_set_gaussian.parameters()]

    def create_from_pcd(self, pcd, spatial_lr_scale):
        super().create_from_pcd(pcd, spatial_lr_scale)
        with torch.no_grad():
            self._offset.copy_(initial_offsets(self._offset, OFFSET_INIT))

    def cat_tensors_to_optimizer(self, tensors_dict):
        # Only anchor growing calls this; it hands the new anchors all-zero offsets.
        if "offset" in tensors_dict:
            tensors_dict = {**tensors_dict, "offset": initial_offsets(tensors_dict["offset"], OFFSET_INIT)}
        return super().cat_tensors_to_optimizer(tensors_dict)

    def training_setup(self, training_args):
        super().training_setup(training_args)
        self.optimizer.add_param_group({"params": self.set_parameters(), "lr": training_args.mlp_cov_lr_init, "name": "mlp_set"})

    def update_learning_rate(self, iteration):
        super().update_learning_rate(iteration)
        for group in self.optimizer.param_groups:
            if group["name"] == "mlp_set":
                group["lr"] = self.mlp_cov_scheduler_args(iteration)

    def eval(self):
        super().eval()
        self.mlp_set_anchor.eval()
        self.mlp_set_gaussian.eval()

    def train(self):
        super().train()
        self.mlp_set_anchor.train()
        self.mlp_set_gaussian.train()

    def save_mlp_checkpoints(self, path, mode="split"):
        super().save_mlp_checkpoints(path, mode)
        torch.save({"mlp_set_anchor": self.mlp_set_anchor.state_dict(), "mlp_set_gaussian": self.mlp_set_gaussian.state_dict(),
                    "hidden": SET_HIDDEN, "fourier": SET_FOURIER}, os.path.join(path, "set_mlp.pt"))


_official_generate = scaffold_renderer.generate_neural_gaussians


def generate_neural_gaussians(viewpoint_camera, pc, visible_mask=None, is_training=False):
    if not isinstance(pc, SetGaussianModel):
        return _official_generate(viewpoint_camera, pc, visible_mask, is_training)
    if visible_mask is None:
        visible_mask = torch.ones(pc.get_anchor.shape[0], dtype=torch.bool, device=pc.get_anchor.device)
    feat = pc._anchor_feat[visible_mask]
    anchor = pc.get_anchor[visible_mask]
    grid_offsets = pc._offset[visible_mask]
    grid_scaling = pc.get_scaling[visible_mask]
    view = anchor - viewpoint_camera.camera_center
    distance = view.norm(dim=1, keepdim=True)
    n, k = grid_offsets.shape[:2]
    axis_scaling = grid_scaling[:, None, :3]
    isotropic_offsets = grid_offsets * axis_scaling / axis_scaling.amax(-1, keepdim=True)   # COSA's o-space
    h = pc.mlp_set_anchor(torch.cat((feat, view / distance, distance / pc.spatial_lr_scale), 1))
    out = pc.mlp_set_gaussian(torch.cat((h.repeat_interleave(k, 0),
                                         offset_embedding(isotropic_offsets.reshape(n * k, 3), SET_FOURIER)), 1))
    neural_opacity, color, scale_rot = out[:, :1].tanh(), out[:, 1:4].sigmoid(), out[:, 4:11]
    mask = (neural_opacity > 0.0).view(-1)
    opacity = neural_opacity[mask]
    repeated = torch.cat((grid_scaling, anchor), -1).repeat_interleave(k, 0)
    masked = torch.cat((repeated, color, scale_rot, grid_offsets.view(-1, 3)), -1)[mask]
    scaling_repeat, repeat_anchor, color, scale_rot, offsets = masked.split([6, 3, 3, 7, 3], dim=-1)
    scaling = scaling_repeat[:, 3:] * torch.sigmoid(scale_rot[:, :3])
    rot = pc.rotation_activation(scale_rot[:, 3:7])
    xyz = repeat_anchor + offsets * scaling_repeat[:, :3]
    if is_training:
        return xyz, color, opacity, scaling, rot, neural_opacity, mask
    return xyz, color, opacity, scaling, rot


scaffold_renderer.generate_neural_gaussians = generate_neural_gaussians
scaffold_train.GaussianModel = SetGaussianModel


def main(argv=None):
    """Strip `set.*` options from the dotlist, then run the official Scaffold-GS trainer."""
    global OFFSET_INIT
    argv = sys.argv[1:] if argv is None else argv
    rest = []
    for item in argv:
        if item.startswith("set.offset_init="):
            OFFSET_INIT = item.split("=", 1)[1]
            initial_offsets(torch.zeros(1, 1, 3), OFFSET_INIT)   # validate the choice
        elif item.startswith("set."):
            raise ValueError(f"unknown option {item!r} (known: set.offset_init)")
        else:
            rest.append(item)
    print(f"[scaffold_set] offset init: {OFFSET_INIT}", flush=True)
    sys.argv = [sys.argv[0], *rest]
    return scaffold_train.main()


if __name__ == "__main__":
    sys.exit(main())
