"""Probe (2026-11-10, exploration): cross-axis / cross-channel correlation of COSA's coded residuals after its own context prediction.

z = (x - mu) * s / sigma (the whitened residual each symbol is coded with). If a stream's z vectors are
correlated, a learned orthogonal coding basis (Orbit-T's mechanism) could still remove bits:
high-rate estimate of the gain of the best global rotation = 0.5 * (sum log2 diag(C) - log2 det C) bits per
vector, C = covariance of z. Reported next to the actual coded bits of the stream (high-rate estimates are
optimistic where sigma < 1 symbol).

    python -m gsclab.probes.residual_correlation outputs/E012/deep_blending/playroom/float_lmb0.004_seed2
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from gsclab.bitstream import ensure_cosa_importable

ensure_cosa_importable()
from scaffold_codec import CompressedGaussianModel, load_config
from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="a finished official-float run (checkpoints/final.pt, config.yaml)")
    run = parser.parse_args(argv).run
    cfg = load_config(str(run / "config.yaml"))
    model = CompressedGaussianModel(cfg.model).cuda()
    checkpoint = torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)
    model.restore_model_state(checkpoint)
    model.eval()


    def report(name, x, mean, index, scale, mask=None):
        r = (x - mean) * scale
        sigma = indexed_gaussian_scale(index.round())
        bits = -gaussian_log_prob(r.round(), sigma) / np.log(2.0)
        z = (r / sigma).double()
        if mask is not None:
            z, bits, sigma = z[mask], bits[mask], sigma[mask]
        z = z.reshape(-1, z.shape[-1]).cpu().numpy()
        c = np.cov(z, rowvar=False)
        gain = 0.5 * (np.log2(np.diag(c)).sum() - np.linalg.slogdet(c)[1] / np.log(2.0))
        corr = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
        off = np.abs(corr[~np.eye(len(c), dtype=bool)])
        total_bits = float(bits.sum())
        print(f"{name:18s} vectors {z.shape[0]:>8,} dim {z.shape[1]:>2}  coded {total_bits / 8e3:>9,.1f} KB  "
              f"median sigma {float(sigma.median()):.2f} sym  |corr| mean {off.mean():.3f} max {off.max():.3f}  "
              f"rotation gain (high-rate) {gain:.3f} bits/vector = {100 * gain * z.shape[0] / total_bits:.1f}% of the stream")


    with torch.no_grad():
        context, _, _ = model.construct_anchor_context()
        ps_mean, ps_index = model.position_scaling_entropy(context).chunk(2, 1)
        _, ps_hat = model.quantize_position_scaling(model.log_position_scaling, ps_mean)
        o_mean, o_index, g_mean, g_index = model.predict_offset_and_log_gaussian_scaling(context, ps_hat)
        f_mean, f_index = model.feat_context_entropy(context).chunk(2, 1)
        s = lambda name: getattr(model, f"log_{name}_coding_scale").exp() + 1e-8
        mask = model.offset_mask().bool()
        report("offset (xyz)", model.offset, o_mean, o_index, s("offset"), mask)
        report("gaussian scaling", model.log_gaussian_scaling, g_mean, g_index, s("gaussian_scaling"))
        report("feature", model.anchor_feat, f_mean, f_index, s("feat"))
        full = mask.all(1)
        if full.sum() > 1000:
            zf = (((model.offset - o_mean) * s("offset")) / indexed_gaussian_scale(o_index.round()))[full].reshape(int(full.sum()), -1)
            c = np.cov(zf.double().cpu().numpy(), rowvar=False)
            gain = 0.5 * (np.log2(np.diag(c)).sum() - np.linalg.slogdet(c)[1] / np.log(2.0))
            print(f"offsets of anchors with all slots active: {int(full.sum()):,} anchors, 30-dim rotation gain {gain:.3f} bits/anchor "
                  f"(vs {3 * 0.5 * 0:.0f}); per-offset {gain / model.cfg.n_offsets:.3f} bits")


if __name__ == "__main__":
    main()
