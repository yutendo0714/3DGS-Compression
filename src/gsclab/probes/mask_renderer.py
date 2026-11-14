"""Probe (2026-11-14, exploration): how much of COSA's offset mask the renderer itself predicts.

COSA's renderer keeps a Gaussian only for views where its slot's opacity output is > 0, and the codec masks the
Gaussians that do not pay for themselves. The opacity MLP reads [anchor feature, view direction, camera distance /
distance_scale] (the distance with `add_opacity_dist`, on in the configs; distance_scale is in the bitstream), so
a decoder that has the features can evaluate it at fixed directions and relative distances. If the mask (and the
offsets it gates) were coded after the features — a decoder change, the official order is mask before features
— each slot's opacity profile would be free context for the mask. This fits small predictors on half of the
anchors of a trained run and reports bits/anchor on the other half (as `gsclab.probes.mask_context`):
- pattern, global histogram (what COSA pays, up to the table cost);
- the 10 bits independently given the anchor context (mask_context's number);
- the 10 bits given the opacity profiles only, and given context + profiles;
- K (the number of active slots) given context + profiles.
Profile of a slot over D directions on a Fibonacci sphere × relative distances {0.5, 1, 1.5}: max, mean and the share
of the evaluations with opacity > 0.

    python -m gsclab.probes.mask_renderer outputs/E012/deep_blending/playroom/float_lmb0.004_seed2
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..bitstream import ensure_cosa_importable
from .mask_context import entropy_bits, fit

DISTANCES = (0.5, 1.0, 1.5)     # camera distance / distance_scale; training views are mostly near 1


def fibonacci_directions(count: int) -> torch.Tensor:
    index = torch.arange(count, dtype=torch.float64) + 0.5
    z = 1 - 2 * index / count
    radius = torch.sqrt(1 - z * z)
    angle = math.pi * (3 - math.sqrt(5)) * index
    return torch.stack((radius * torch.cos(angle), radius * torch.sin(angle), z), 1).float()


def bits_of(net, inputs, targets, loss) -> float:
    with torch.no_grad():
        return float(loss(net(inputs), targets, reduction="sum")) / len(targets) / math.log(2.0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a finished official-float run (checkpoints/final.pt, config.yaml)")
    parser.add_argument("--directions", type=int, default=64)
    args = parser.parse_args(argv)
    torch.set_num_threads(2)            # training jobs share the CPU; the fits run on the GPU
    ensure_cosa_importable()
    from scaffold_codec import CompressedGaussianModel, load_config

    cfg = load_config(str(args.run / "config.yaml"))
    model = CompressedGaussianModel(cfg.model).cuda()
    model.restore_model_state(torch.load(args.run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    model.eval()
    centers = np.array([camera["position"] for camera in json.loads((args.run / "cameras.json").read_text())])
    model.distance_scale = 1.1 * float(np.linalg.norm(centers - centers.mean(0), axis=1).max())   # 3DGS cameras_extent
    distances = DISTANCES if cfg.model.add_opacity_dist else (None,)
    with torch.no_grad():
        context, _, _ = model.construct_anchor_context()
        mean, _ = model.position_scaling_entropy(context).chunk(2, 1)
        _, position = model.quantize_position_scaling(model.log_position_scaling, mean)
        anchor_context = torch.cat((context, position), 1).float().cpu()
        mask = model.offset_mask().bool().cpu()
        feat = model.anchor_feat
        profiles = []
        for direction in fibonacci_directions(args.directions).cuda():
            for distance in distances:
                inputs = [feat, direction.expand(len(feat), 3)]
                if distance is not None:
                    inputs.append(feat.new_full((len(feat), 1), distance))
                profiles.append(model.mlp_opacity(torch.cat(inputs, 1)).float())
        opacity = torch.stack(profiles, 1)                                      # anchors × directions × slots
        profile = torch.cat((opacity.amax(1), opacity.mean(1), (opacity > 0).float().mean(1)), 1).cpu()
    standardise = lambda x: ((x - x.mean(0)) / (x.std(0) + 1e-6)).cuda()
    anchor_context, profile = standardise(anchor_context), standardise(profile)
    mask = mask.cuda()
    k = mask.shape[1]
    pattern = (mask.long().cpu() << torch.arange(k - 1, -1, -1)).sum(1).numpy()
    count = mask.sum(1)
    rng = np.random.default_rng(0)
    order = rng.permutation(len(mask))
    train, test = order[: len(mask) // 2], order[len(mask) // 2:]
    print(f"{args.run}: {len(mask):,} anchors, mean active slots {count.float().mean():.2f}, {args.directions} directions")
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    ce = torch.nn.functional.cross_entropy
    print(f"pattern, global histogram (COSA):              {entropy_bits(np.bincount(pattern[train], minlength=1 << k), pattern[test]):.3f} bits/anchor")
    for label, inputs in (("context", anchor_context), ("opacity profiles", profile),
                          ("context + opacity profiles", torch.cat((anchor_context, profile), 1))):
        net = fit(inputs[train], mask[train].float(), bce, k)
        print(f"10 bits given {label + ':':28s} {bits_of(net, inputs[test], mask[test].float(), bce):.3f} bits/anchor")
    both = torch.cat((anchor_context, profile), 1)
    print(f"K, global histogram:                           {entropy_bits(np.bincount(count[train].cpu().numpy(), minlength=k + 1), count[test].cpu().numpy()):.3f} bits/anchor")
    net = fit(both[train], count[train].long(), ce, k + 1)
    print(f"K given context + opacity profiles:            {bits_of(net, both[test], count[test].long(), ce):.3f} bits/anchor")
    active, visible = mask.float(), (opacity.amax(1) > 0).float()
    print(f"share of active slots whose max opacity > 0:   {float((visible * active).sum() / active.sum()):.3f}; "
          f"of inactive: {float((visible * (1 - active)).sum() / (1 - active).sum()):.3f}")


if __name__ == "__main__":
    main()
