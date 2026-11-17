"""Probe (2026-11-10, exploration): which basis Orbit-T learned — the features' KLT, or another one.

For a finished Orbit-T run (rotation and channel steps; an official run is read with Q = I, d = 1), with f the trained features (N × C), Q = exp(A − Aᵀ)
the learned rotation, y = f Qᵀ the coded coordinates, d = exp(orbit_log_channel_scale) the learned step
factors (coding scale s = s₀·d, so d > 1 means a finer step), B₀ the KLT of the Scaffold-GS features at load
time (the basis of `gsclab.models.cosa_orbit_klt`) and B₁ the KLT of the trained features:

- decorrelation of the trained features in each basis M ∈ {I, Q, B₀, B₁}: the high-rate coding-gain proxy
  G(M) = ½ Σ log₂ diag(M C Mᵀ) − ½ log₂ det C (bits/anchor; 0 = decorrelated, B₁ attains it) and the share of
  the variance in the 4 / 8 largest coordinates;
- the same for the coded residuals y − μ(c) given COSA's context (`--residuals`, needs the GPU), i.e. after
  the feature head has predicted what it can, with the coded bits per coordinate (how many coordinates carry
  the stream) and the share of zero symbols;
- alignment of Q with B₁: for each row of Q, the largest |cos| with a row of B₁ (1 = the same axis up to
  sign and order) and the participation ratio 1/Σⱼ cos⁴ (how many KLT axes it mixes);
- the step factors against the variances of the coordinates (Spearman), and their range.

KLT runs (E020, `gsclab.models.cosa_orbit_klt`) are read with Q = exp(A − Aᵀ) B₀ (A = 0 for OK), Orbit-L runs
(E021, `gsclab.models.cosa_orbit_gl`) with the non-orthogonal M = exp(G) B₀ in place of Q (B₀ = I without the KLT);
for those the alignment with B₁ uses the orthogonal polar factor of M, and cond(M) is reported.

    python -m gsclab.probes.orbit_basis outputs/E011/deep_blending/playroom/orbit_lmb0.004_rotsteps [--residuals]
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from plyfile import PlyData


def klt(x: np.ndarray) -> np.ndarray:
    """Rows: eigenvectors of the covariance of x, decreasing variance."""
    values, vectors = np.linalg.eigh(np.cov(x, rowvar=False))
    return vectors[:, ::-1].T


def gain(c: np.ndarray, m: np.ndarray) -> float:
    rotated = m @ c @ m.T            # det(rotated) = det(c) for an orthogonal m; Orbit-L's M is not orthogonal
    return 0.5 * (np.log2(np.diag(rotated)).sum() - np.linalg.slogdet(rotated)[1] / np.log(2.0))


def top_share(c: np.ndarray, m: np.ndarray, k: int) -> float:
    variances = np.sort(np.diag(m @ c @ m.T))[::-1]
    return float(variances[:k].sum() / variances.sum())


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    rank = lambda v: np.argsort(np.argsort(v))
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def scaffold_features(run: Path) -> np.ndarray:
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ply = PlyData.read(str(Path(cfg["data"]["scaffold_model"]) / "point_cloud.ply")).elements[0]
    names = sorted((p.name for p in ply.properties if p.name.startswith("f_anchor_feat_")), key=lambda n: int(n.rsplit("_", 1)[1]))
    return np.stack([np.asarray(ply[n]) for n in names], 1).astype(np.float64)


def coded_residuals(run: Path):
    """y − μ(c) of every anchor in the coded coordinates (the unfolded model's feature head predicts μ and σ of
    y), and per coordinate the coded bits (summed over anchors) and the share of zero symbols."""
    from ..bitstream import ensure_cosa_importable, model_and_config_loader

    ensure_cosa_importable()
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    model_class, load_config = model_and_config_loader(run, int_codec=False)
    model = model_class(load_config(str(run / "config.yaml")).model).cuda()
    model.restore_model_state(torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    model.eval()
    with torch.no_grad():
        context, _, _ = model.construct_anchor_context()
        mean, index = model.feat_context_entropy(context).chunk(2, 1)
        orbit = hasattr(model, "orbit_q")
        linear = getattr(model.cfg, "orbit_linear", False)
        if linear:                                         # gsclab.models.cosa_orbit_gl: z = M f, COSA's step
            y, scale = model.anchor_feat @ model.orbit_m().T, model.log_feat_coding_scale.exp() + 1e-8
        else:
            y = model.anchor_feat @ model.orbit_q().T if orbit else model.anchor_feat
            scale = model.feat_coding_scales() if orbit else model.log_feat_coding_scale.exp() + 1e-8
        symbols = ((y - mean) * scale).round()
        bits = -gaussian_log_prob(symbols, indexed_gaussian_scale(index.round())) / np.log(2.0)
    numpy = lambda t: t.detach().double().cpu().numpy()
    return numpy(y - mean), numpy(bits.sum(0)), numpy((symbols == 0).double().mean(0))


def report(label: str, c: np.ndarray, bases: dict) -> None:
    cells = "  ".join(f"{name} {gain(c, m):6.3f} ({100 * top_share(c, m, 4):4.1f}%/{100 * top_share(c, m, 8):4.1f}%)"
                      for name, m in bases.items())
    print(f"  {label:9s} G bits/anchor (top-4/top-8 variance share): {cells}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+", help="finished runs: official (Q = I, d = 1), Orbit-T, KLT, Orbit-L")
    parser.add_argument("--residuals", action="store_true", help="also the coded residuals given the context (GPU)")
    args = parser.parse_args(argv)
    for run in args.runs:
        state = torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False)["model_state"]
        f = state["anchor_feat"].double().numpy()
        channels = f.shape[1]                              # official runs: Q = I, d = 1
        a = state.get("orbit_generator", torch.zeros(channels, channels)).double()
        q = torch.linalg.matrix_exp(a - a.T)
        if "orbit_klt_basis" in state:                     # cosa_orbit_klt / cosa_orbit_gl: Q = exp(A − Aᵀ) B₀
            q = q @ state["orbit_klt_basis"].double()
        g = state.get("orbit_linear_generator", torch.zeros(channels, channels)).double()
        linear = bool(g.abs().max() > 0)                   # Orbit-L: M = exp(G) B₀ (A = 0, d = 1)
        if linear:
            q = torch.linalg.matrix_exp(g) @ q
        q = q.numpy()
        d = state.get("orbit_log_channel_scale", torch.zeros(channels)).double().exp().numpy()
        c = np.cov(f, rowvar=False)
        b0, b1 = klt(scaffold_features(run)), klt(f)
        print(f"{run}: {len(f):,} anchors, C = {f.shape[1]}, |A − Aᵀ|_F = {float(torch.linalg.norm(a - a.T)):.3f}")
        bases = {"I": np.eye(len(c)), "M" if linear else "Q": q, "B0": b0, "B1": b1}
        if linear:
            singular = np.linalg.svd(q, compute_uv=False)
            print(f"  Orbit-L: cond(M) {singular.max() / singular.min():.2f}, singular values {singular.min():.3f}–{singular.max():.3f}, "
                  f"|sym G|_F {float((g + g.T).norm() / 2):.3f}, |skew G|_F {float((g - g.T).norm() / 2):.3f}")
        report("features", c, bases)
        if args.residuals:
            r, bits, zeros = coded_residuals(run)          # coordinates y = f Qᵀ; map back with Q to compare bases
            report("residual", np.cov(r @ np.linalg.inv(q).T, rowvar=False), bases)   # back to f (q⁻ᵀ = q if orthogonal)
            order = np.argsort(bits)[::-1]
            share = np.cumsum(bits[order]) / bits.sum()
            print(f"  coded bits: {bits.sum() / len(f):.2f} bits/anchor; top-4 / top-8 coordinates carry "
                  f"{100 * share[3]:.1f}% / {100 * share[7]:.1f}%; {int(np.searchsorted(share, 0.9)) + 1} coordinates carry 90%; "
                  f"zero symbols per coordinate: median {100 * np.median(zeros):.1f}%, max {100 * zeros.max():.1f}%, "
                  f"{int((zeros > 0.95).sum())} coordinates > 95%")
        y_var = np.diag(q @ c @ q.T)
        if linear:                                         # M = diag(r) M̂ with unit rows: r plays the role of d
            d = np.linalg.norm(q, axis=1)
            y_var = y_var / d ** 2
            u, _, vt = np.linalg.svd(q)                    # compare the orthogonal polar factor of M with B₁
            q = u @ vt
        cos = np.abs(q @ b1.T)
        participation = 1.0 / (cos ** 4).sum(1)
        print(f"  Q vs B1: max |cos| per Q row mean {cos.max(1).mean():.3f} (min {cos.max(1).min():.3f}), "
              f"participation ratio mean {participation.mean():.2f} of {len(c)}")
        cos0 = np.abs(b0 @ b1.T)
        print(f"  B0 vs B1: max |cos| per B0 row mean {cos0.max(1).mean():.3f}")
        print(f"  steps d{' (row norms of M)' if linear else ''}: range {d.min():.3f}–{d.max():.3f}, geometric mean {np.exp(np.log(d).mean()):.3f}, "
              f"Spearman(d, var y) {spearman(d, y_var):+.2f}")


if __name__ == "__main__":
    main()
