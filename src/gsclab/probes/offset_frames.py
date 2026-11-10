"""Probe (2026-11-10, exploration): coding gain of offsets in a decoder-derivable local frame (normal from neighbouring anchors).

For each anchor with >= 3 active offsets, quantise its active offsets at COSA's offset step in the
world frame and in a local frame R_i (PCA of its 16 nearest anchor positions: t1, t2, n), and
measure bits under a per-anchor, per-axis discretised Gaussian fitted to the anchor's own symbols
(the same 2x3 parameters in both frames, so the oracle bias is shared). Reports bits per active
offset for both frames and the share of the offset stream that the difference would represent.

    python -m gsclab.probes.offset_frames outputs/E012/deep_blending/playroom/float_lmb0.004_seed2
"""
import argparse

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import ndtr


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", help="a finished official-float run (checkpoints/final.pt)")
    run = parser.parse_args(argv).run
    ck = torch.load(f"{run}/checkpoints/final.pt", map_location="cpu", weights_only=False)
    st = ck["model_state"]
    anchor = st["anchor"].double().numpy()
    offset = st["offset"].double().numpy()            # (n, K, 3) in units of position scaling
    mask = st["hard_offset_mask"].numpy().astype(bool)
    s = float(np.exp(float(st["log_offset_coding_scale"])))
    print("anchors", len(anchor), "active offsets", int(mask.sum()), "offset coding scale", round(s, 3))

    tree = cKDTree(anchor)
    _, nb = tree.query(anchor, k=17)
    P = anchor[nb[:, 1:]] - anchor[nb[:, 1:]].mean(1, keepdims=True)
    C = np.einsum("nki,nkj->nij", P, P)
    w, V = np.linalg.eigh(C)                           # ascending: V[:, :, 0] = normal
    R = V[:, :, ::-1]                                  # columns t1, t2, n
    planarity = w[:, 0] / np.maximum(w.sum(1), 1e-12)

    def bits_per_anchor(sym, m):
        """sum over active symbols of -log2 P under a per-anchor per-axis discretised Gaussian (ML mean/std, std >= 0.11)."""
        total = 0.0
        for a in range(sym.shape[0]):
            x = sym[a][m[a]]                             # (k, 3)
            mu = x.mean(0)
            sd = np.maximum(x.std(0), 0.11)
            p = ndtr((x - mu + 0.5) / sd) - ndtr((x - mu - 0.5) / sd)
            total += -np.log2(np.maximum(p, 1e-9)).sum()
        return total

    rng = np.random.default_rng(0)
    keep = np.where(mask.sum(1) >= 3)[0]
    pick = rng.choice(keep, size=min(20000, len(keep)), replace=False)
    world = np.round(offset[pick] * s)
    local = np.round(np.einsum("nkd,nde->nke", offset[pick], R[pick]) * s)
    m = mask[pick]
    bw, bl = bits_per_anchor(world, m), bits_per_anchor(local, m)
    n_off = m.sum()
    print(f"sampled anchors {len(pick)}, active offsets {n_off}")
    print(f"world frame: {bw / n_off:.3f} bits/offset   local frame: {bl / n_off:.3f} bits/offset   change {100 * (bl - bw) / bw:+.2f}%")
    std_w = np.concatenate([world[i][m[i]] - world[i][m[i]].mean(0) for i in range(len(pick))]).std(0)
    std_l = np.concatenate([local[i][m[i]] - local[i][m[i]].mean(0) for i in range(len(pick))]).std(0)
    print("within-anchor std (steps): world xyz", np.round(std_w, 2), " local t1 t2 n", np.round(std_l, 2))
    print("neighbour planarity (smallest eig share) median", round(float(np.median(planarity)), 4))


if __name__ == "__main__":
    main()
