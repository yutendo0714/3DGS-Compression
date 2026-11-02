"""E002 supplementary: post-hoc interventions on a finished int run, measured end to end.

Nothing is retrained. Each intervention changes the decoded model, re-codes the changed
streams with the run's own entropy model (exact model bits) and re-renders:

- step slopes: scale one attribute's quantisation step by β (feat, offset, Gaussian
  scaling) → local Δln(rate) and ΔPSNR on the test views;
- anchor pruning: rank anchors by their exact total alpha-blending weight on training
  views (every 4th), per bit or alone (random as control), remove the weakest fraction
  and measure on the test views. COSA's context is per anchor, so the other anchors'
  code lengths do not change; the octree geometry is charged at its per-anchor average.

    python -m gsclab.probes.posthoc --run outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
"""
import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from ..bitstream import ledger
from ..paths import OUTPUTS, ROOT
from . import pilot0

ATTRIBUTE_INDEX = {"feat": 0, "offset": 1, "gaussian_scaling": 3}   # position in raw_attrs()
MEAN_KEY = {"feat": "feat_mean", "offset": "offset_mean", "gaussian_scaling": "scaling_mean"}


def load_train_cameras(cfg, every: int = 4):
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import cameraList_from_camInfos

    data = cfg.data
    info = sceneLoadTypeCallbacks["Colmap"](data.source_path, data.images, data.eval, data.lod)
    return cameraList_from_camInfos(info.train_cameras[::every], 1.0,
                                    SimpleNamespace(resolution=data.resolution, data_device="cuda"))


def requantised(encoder, result, streams, mask, name, beta):
    """(decoded values, change in model bits) with attribute `name`'s step scaled by β."""
    from scaffold_codec.entropy import indexed_gaussian_scale
    from scaffold_codec_int.int_nn_ops import ONE

    residual = pilot0.attribute_residual(encoder, result, name, mask if name == "offset" else None).float()
    symbols = streams[name]["symbols"].cuda().float().reshape(residual.shape)
    levels = streams[name]["levels"].cuda().reshape(residual.shape)
    assert torch.equal(residual.round(), symbols), name
    sigma = indexed_gaussian_scale(levels.float())
    new_symbols = (residual / beta).round()
    old_bits = pilot0.model_bits(symbols.long().cpu(), levels.cpu()).sum()
    new_bits = pilot0.model_bits(new_symbols.long().cpu(), pilot0.nearest_level(sigma / beta).long().cpu()).sum()
    mean = result["integer"][MEAN_KEY[name]].float().reshape(residual.shape) / ONE
    return mean + new_symbols * pilot0.coding_step(encoder, name) * beta, float(new_bits - old_bits)


def with_values(base_attrs, mask, name, values):
    attrs = list(base_attrs)
    if name == "offset":
        offset = attrs[1].clone()
        offset[mask[:, :, None].expand_as(offset)] = values.reshape(-1)
        attrs[1] = offset
    else:
        attrs[ATTRIBUTE_INDEX[name]] = values
    return tuple(attrs)


def step_slopes(encoder, decoded, result, streams, cameras, parts, betas=(0.8, 0.9, 1.12, 1.25)):
    mask = decoded.hard_offset_mask.bool()
    base_attrs = tuple(a.detach() for a in decoded.raw_attrs())
    base = pilot0.render_psnr(decoded, cameras, base_attrs)
    total_bits = 8 * parts["total"]
    report = {"base_psnr": base, "attributes": {}}
    for name in ATTRIBUTE_INDEX:
        rows = []
        for beta in betas:
            values, delta_bits = requantised(encoder, result, streams, mask, name, beta)
            psnr = pilot0.render_psnr(decoded, cameras, with_values(base_attrs, mask, name, values))
            rows.append({"beta": beta, "d_bytes": delta_bits / 8,
                         "d_ln_rate": math.log((total_bits + delta_bits) / total_bits), "d_psnr": psnr - base})
        report["attributes"][name] = rows
    return report


def per_anchor_bits(decoded, result, streams, parts):
    """Exact model bits of every per-anchor stream, plus the octree's per-anchor average."""
    n, slots = decoded.hard_offset_mask.shape
    mask = decoded.hard_offset_mask.bool()
    bits = torch.zeros(n, device="cuda", dtype=torch.float64)
    for name, stream in streams.items():
        b = pilot0.model_bits(stream["symbols"], stream["levels"]).double().reshape(-1)
        if name == "offset":
            owner = torch.arange(n, device="cuda")[:, None, None].expand(n, slots, 3)[mask[:, :, None].expand(n, slots, 3)]
            bits.index_add_(0, owner, b)
        else:
            bits += b.reshape(n, -1).sum(1)
    patterns = result["offset_mask_symbols"].long().cuda()
    counts = torch.bincount(patterns, minlength=1 << slots).double()
    bits += -(counts[patterns] / n).log2()     # mask pattern under the empirical (coded) CDF
    return bits + 8 * parts["geom"] / n


class ColorBias(torch.nn.Module):
    """`mlp_color` plus an additive per-anchor bias (rows = visible anchors). The image is
    linear in colour, so d(sum of image)/d(bias_a) is anchor a's total blending weight."""

    def __init__(self, inner):
        super().__init__()
        self.inner, self.index, self.bias = inner, None, None

    def forward(self, x):
        out = self.inner(x)
        return out if self.bias is None else out + self.bias[self.index, None]


def blending_weight(decoded, cameras):
    from scaffold_codec.renderer import prefilter_voxel, render

    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    attrs = tuple(a.detach() for a in decoded.raw_attrs())
    n = int(decoded.anchor.shape[0])
    hook = ColorBias(decoded.mlp_color)
    decoded.mlp_color = hook
    bias = torch.zeros(n, device="cuda", requires_grad=True)
    weight = torch.zeros(n, device="cuda", dtype=torch.float64)
    try:
        for camera in cameras:
            visible = prefilter_voxel(camera, decoded, pipe, background, attrs)
            hook.index, hook.bias = visible.nonzero()[:, 0], bias
            image = render(camera, decoded, pipe, background, attrs=attrs, visible_mask=visible)["render"]
            (gradient,) = torch.autograd.grad(image.sum(), bias)
            weight += gradient.double()
    finally:
        decoded.mlp_color = hook.inner
    return weight


@torch.no_grad()
def psnr_without(decoded, cameras, removed):
    from scaffold_codec.renderer import prefilter_voxel, render
    from utils.image_utils import psnr

    pipe, background = SimpleNamespace(debug=False), torch.zeros(3, device="cuda")
    attrs = tuple(a.detach() for a in decoded.raw_attrs())
    values = []
    for camera in cameras:
        visible = prefilter_voxel(camera, decoded, pipe, background, attrs) & ~removed
        image = render(camera, decoded, pipe, background, attrs=attrs, visible_mask=visible)["render"]
        image = (image.clamp(0.0, 1.0) * 255).round() / 255
        values.append(psnr(image, camera.original_image.cuda()).mean())
    return float(torch.stack(values).mean())


def anchor_pruning(decoded, result, streams, parts, cfg, test_cameras, fractions=(0.02, 0.05, 0.1, 0.2)):
    n = int(decoded.anchor.shape[0])
    bits = per_anchor_bits(decoded, result, streams, parts)
    weight = blending_weight(decoded, load_train_cameras(cfg))
    none = torch.zeros(n, dtype=torch.bool, device="cuda")
    base = psnr_without(decoded, test_cameras, none)
    total_bits = 8 * parts["total"]
    random = torch.rand(n, device="cuda", generator=torch.Generator(device="cuda").manual_seed(0)).double()
    report = {"base_psnr": base, "bits_per_anchor_mean": float(bits.mean()),
              "zero_weight_anchors": int((weight <= 0).sum()), "rankings": {}}
    for name, score in (("weight_per_bit", weight / bits), ("weight", weight), ("random", random)):
        order = score.argsort()
        rows = []
        for fraction in fractions:
            removed = none.clone()
            removed[order[: int(fraction * n)]] = True
            saved = float(bits[removed].sum())
            rows.append({"fraction": fraction, "d_ln_rate": math.log((total_bits - saved) / total_bits),
                         "d_psnr": psnr_without(decoded, test_cameras, removed) - base})
        report["rankings"][name] = rows
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="finished COSA-GS int run directory")
    args = parser.parse_args(argv)
    run_dir = Path(args.run)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    relative = run_dir.relative_to(OUTPUTS)
    out = OUTPUTS / "E002" / Path(*relative.parts[1:]) / "posthoc.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    cfg, bitstream, encoder, decoded, result, streams = pilot0.load_run(run_dir)
    parts = ledger(bitstream, decoded)
    cameras = pilot0.load_test_cameras(cfg)
    report = {"run": str(relative), "total_bytes": parts["total"],
              "step_slopes": step_slopes(encoder, decoded, result, streams, cameras, parts),
              "anchor_pruning": anchor_pruning(decoded, result, streams, parts, cfg, cameras)}
    report["seconds"] = time.time() - start
    out.write_text(json.dumps(report, indent=2))
    print(f"[posthoc] wrote {out}")


if __name__ == "__main__":
    main()
