"""How a COSA float run uses its offset slots (descriptive, CPU; E042's shared render MLP vs the scene's own).

For every anchor and every training camera that sees it (frustum test: z > 0.2 and 3DGS's 1.3 margin), the opacity
and covariance MLPs are evaluated as COSA's renderer evaluates them (feat, view direction, distance / cameras_extent;
cameras_extent = 1.1 x the largest distance of a training camera centre from their mean, as 3DGS's getNerfppNorm).
A slot is 'alive' in a view when its neural opacity is > 0 (the renderer's selection before the mask); a Gaussian is
'drawn' when its slot is active (the coded mask) and alive. Per run:

- anchors, active slots per anchor;
- alive fraction over the views that see the anchor, for active and for inactive slots; the share of active slots never
  alive (coded but never drawn) and of inactive slots never alive (the MLP itself switches them off);
- mean neural opacity of the drawn Gaussians; drawn Gaussians per visible anchor-view;
- the drawn Gaussians' size: mean over drawn Gaussians of the log geometric mean of exp(log_gaussian_scaling) *
  sigmoid(cov MLP); the median offset length |offset| * position scaling over active slots drawn in some view.

The training cameras are cameras.json's sorted by name without every 8th (3DGS's llffhold split).

    cd third_party/COSA-GS && python -m gsclab.analysis.slot_usage <run dir> [stage:<run dir> ...]

`stage:<run dir>` reads the run's starting point instead of its final model: the Scaffold-GS stage its config names
(`data.scaffold_model`), with every slot active (the codec's initial mask logits are all 1).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..bitstream import ensure_cosa_importable, model_and_config_loader
from ..paths import OUTPUTS


def training_cameras(run: Path) -> tuple[list[dict], float]:
    cams = sorted(json.loads((run / "cameras.json").read_text()), key=lambda c: c["img_name"])
    train = [c for i, c in enumerate(cams) if i % 8 != 0]
    centers = np.array([c["position"] for c in train], dtype=np.float64)
    return train, float(1.1 * np.linalg.norm(centers - centers.mean(0), axis=1).max())


def load(run: Path, stage: bool):
    ensure_cosa_importable()
    model_class, load_config = model_and_config_loader(run, int_codec=False)
    cfg = load_config(str(run / "config.yaml"))
    model = model_class(cfg.model)
    if stage:
        model.load_scaffold_model(cfg.data.scaffold_model)
    else:
        model.restore_model_state(torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    return model.eval()


@torch.no_grad()
def usage(run: Path, stage: bool = False) -> dict:
    model = load(run, stage)
    train, extent = training_cameras(run)
    model.distance_scale = extent
    feat, offset, log_position_scaling, log_gaussian_scaling = (t.detach().float() for t in model.raw_attrs())
    anchor = model.anchor.detach().float()
    mask = (model.offset_mask() if stage else model.hard_offset_mask).detach().bool()
    n, k = mask.shape
    cfg = model.cfg
    views = torch.zeros(n)
    alive = torch.zeros(n, k)
    opacity_sum = torch.zeros(n, k)
    log_size_sum = torch.zeros(n, k)
    for cam in train:
        center = torch.tensor(cam["position"], dtype=torch.float32)
        p = (anchor - center) @ torch.tensor(cam["rotation"], dtype=torch.float32)      # camera coordinates
        z = p[:, 2]
        tan_x, tan_y = cam["width"] / (2 * cam["fx"]), cam["height"] / (2 * cam["fy"])
        idx = ((z > 0.2) & ((p[:, 0] / z).abs() < 1.3 * tan_x) & ((p[:, 1] / z).abs() < 1.3 * tan_y)).nonzero()[:, 0]
        if len(idx) == 0:
            continue
        view = anchor[idx] - center
        distance = view.norm(dim=1, keepdim=True)
        feat_view = torch.cat((feat[idx], view / distance), 1)
        feat_view_distance = torch.cat((feat_view, distance / model.distance_scale), 1)
        opacity = model.mlp_opacity(feat_view_distance if cfg.add_opacity_dist else feat_view).reshape(-1, k)
        cov = model.mlp_cov(feat_view_distance if cfg.add_cov_dist else feat_view).reshape(-1, k, 7)
        log_size = (log_gaussian_scaling[idx][:, None, :] + F.logsigmoid(cov[:, :, :3])).mean(-1)
        on = opacity > 0
        views[idx] += 1
        alive[idx] += on.float()
        opacity_sum[idx] += torch.where(on, opacity, torch.zeros_like(opacity))
        log_size_sum[idx] += torch.where(on, log_size, torch.zeros_like(log_size))
    seen = views > 0
    fraction = alive[seen] / views[seen][:, None]
    active, inactive = mask[seen], ~mask[seen]
    drawn = alive[seen] * active
    total = float(drawn.sum())
    nan = float("nan")
    offset_length = (offset.norm(dim=-1) * log_position_scaling.exp().mean(-1, keepdim=True))[mask & (alive > 0)]
    return {
        "run": ("stage:" if stage else "") + str(run.relative_to(OUTPUTS)), "anchors": n, "seen": int(seen.sum()),
        "active_per_anchor": float(mask.sum(1).float().mean()),
        "alive_active": float(fraction[active].mean()),
        "alive_inactive": float(fraction[inactive].mean()) if inactive.any() else nan,
        "active_never_alive": float((alive[seen][active] == 0).float().mean()),
        "inactive_never_alive": float((alive[seen][inactive] == 0).float().mean()) if inactive.any() else nan,
        "opacity_drawn": float((opacity_sum[seen] * active).sum() / total),
        "drawn_per_view": total / float(views[seen].sum()),
        "log_size_drawn": float((log_size_sum[seen] * active).sum() / total),
        "offset_length_median": float(offset_length.median()),
        "views_per_anchor": float(views[seen].mean()), "cameras_extent": extent,
    }


def main(argv=None):
    torch.set_num_threads(int(os.environ.get("GSCLAB_PROBE_THREADS", "2")))
    for arg in (sys.argv[1:] if argv is None else argv):
        stage = arg.startswith("stage:")
        r = usage(Path(arg.removeprefix("stage:")).resolve(), stage)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)


if __name__ == "__main__":
    main()
