"""Probe (2026-11-10, exploration): how much of COSA's offset-mask stream its own context could predict.

COSA codes every anchor's 10-bit mask pattern with one transmitted histogram over the 1,024 patterns, no
context. The decoder already has, before the mask, the fused anchor context (coordinates + latent) and
the decoded position scaling. This fits small predictors on half of the anchors of a trained run and
reports cross-entropies (bits/anchor) on the other half:
- pattern, global histogram (what COSA pays, up to the table cost);
- the 10 bits as independent Bernoulli variables given the context (a 2-layer MLP);
- the number of active slots K, global histogram and given the context (Set-T codes the pattern
  "first K" after the canonical order, so its mask cost is the K part; the proposal's p(K | c)).

    python -m gsclab.probes.mask_context outputs/E012/deep_blending/playroom/float_lmb0.004_seed2
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..bitstream import ensure_cosa_importable


def entropy_bits(counts: np.ndarray, test: np.ndarray) -> float:
    """Mean code length on `test` symbols of the histogram `counts` (add-one smoothing)."""
    p = (counts + 1.0) / (counts.sum() + len(counts))
    return float(-np.log2(p[test]).mean())


def fit(inputs, targets, loss, outputs, steps=1500, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(inputs.shape[1], 64), torch.nn.GELU(), torch.nn.Linear(64, outputs)).to(inputs.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(steps):
        optimizer.zero_grad()
        value = loss(net(inputs), targets)
        value.backward()
        optimizer.step()
    return net


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a finished official-float run (checkpoints/final.pt, config.yaml)")
    run = parser.parse_args(argv).run
    ensure_cosa_importable()
    from scaffold_codec import CompressedGaussianModel, load_config

    cfg = load_config(str(run / "config.yaml"))
    model = CompressedGaussianModel(cfg.model).cuda()
    model.restore_model_state(torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    model.eval()
    with torch.no_grad():
        context, _, _ = model.construct_anchor_context()
        mean, _ = model.position_scaling_entropy(context).chunk(2, 1)
        _, position = model.quantize_position_scaling(model.log_position_scaling, mean)
        x = torch.cat((context, position), 1).float().cpu()
        mask = model.offset_mask().bool().cpu()
    x = (x - x.mean(0)) / (x.std(0) + 1e-6)
    k = mask.shape[1]
    pattern = (mask.long() << torch.arange(k - 1, -1, -1)).sum(1).numpy()
    count = mask.sum(1).numpy()
    rng = np.random.default_rng(0)
    order = rng.permutation(len(x))
    train, test = order[: len(x) // 2], order[len(x) // 2:]
    print(f"{run}: {len(x):,} anchors, mean active slots {count.mean():.2f}")

    hist_pattern = entropy_bits(np.bincount(pattern[train], minlength=1 << k), pattern[test])
    hist_k = entropy_bits(np.bincount(count[train], minlength=k + 1), count[test])

    xt, xe = x[train], x[test]
    bits_net = fit(xt, mask[train].float(), torch.nn.functional.binary_cross_entropy_with_logits, k)
    with torch.no_grad():
        bits = torch.nn.functional.binary_cross_entropy_with_logits(bits_net(xe), mask[test].float(), reduction="sum")
    independent = float(bits) / len(test) / np.log(2.0)
    k_net = fit(xt, torch.from_numpy(count[train]).long(), torch.nn.functional.cross_entropy, k + 1)
    with torch.no_grad():
        k_given_c = float(torch.nn.functional.cross_entropy(k_net(xe), torch.from_numpy(count[test]).long())) / np.log(2.0)
    print(f"pattern, global histogram (COSA):          {hist_pattern:.3f} bits/anchor")
    print(f"10 bits given the context (independent):   {independent:.3f} bits/anchor")
    print(f"K, global histogram (Set-T after sorting): {hist_k:.3f} bits/anchor")
    print(f"K given the context (p(K | c)):            {k_given_c:.3f} bits/anchor")
    print(f"which-slots part of COSA's pattern cost:   {hist_pattern - hist_k:.3f} bits/anchor")


if __name__ == "__main__":
    main()
