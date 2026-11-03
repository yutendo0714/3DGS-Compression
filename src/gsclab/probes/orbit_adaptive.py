"""E009 (Orbit-A): code each anchor's feature residual in its own sensitivity-whitened basis.

With W = S^{γ/2} (S = Σ_i J_iᵀJ_i as in E006, W scaled to unit determinant) and COSA's
predicted per-channel std σ_i, anchor i's residual r_i (in steps) is coded as
y_i = V_iᵀ W r_i, where W diag(σ_i²) W = V_i diag(μ_i) V_iᵀ. The components are
independent by construction (no mixing cost), coded with equal steps β and std √μ_i/β, and
reconstructed as r̂_i = W⁻¹ V_i ŷ_i. Everything the decoder needs (σ_i from the context, W)
is available to it. See docs/experiments/E009_orbit_adaptive_basis.md.

    python -m gsclab.probes.orbit_adaptive --run outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..analysis.rd import bd_rate
from ..bitstream import ensure_cosa_importable, ledger
from ..paths import OUTPUTS, ROOT
from . import pilot0
from .orbit_rotation import BETAS, rotated_coding, sensitivity_matrix
from .posthoc import load_train_cameras

GAMMAS = (0.5, 1.0)
CHUNK = 8192


def whitening(block, gamma):
    """(W, W⁻¹) with W = S^{γ/2} scaled to unit determinant."""
    eigenvalues, basis = torch.linalg.eigh(block)
    power = eigenvalues.pow(gamma / 2)
    power = power / power.log().mean().exp()
    return (basis * power) @ basis.T, (basis / power) @ basis.T


def adaptive_coding(residual, sigma, w, w_inv, beta):
    """Model bits and reconstructed residual (steps) with each anchor's whitened basis."""
    bits, reconstructed = torch.empty_like(residual), torch.empty_like(residual)
    for start in range(0, len(residual), CHUNK):
        part = slice(start, start + CHUNK)
        m = torch.einsum("ab,nb,bc->nac", w, sigma[part].square(), w)
        mu, v = torch.linalg.eigh(m)
        y = torch.einsum("nc,ncd->nd", residual[part] @ w, v)
        symbols = (y / beta).round()
        bits[part] = pilot0.model_bits(symbols, pilot0.nearest_level(mu.clamp_min(0).sqrt() / beta))
        reconstructed[part] = torch.einsum("ncd,nd->nc", v, symbols * beta) @ w_inv
    return bits, reconstructed


def high_rate_gain_bits(block, gamma):
    """(C/2)·log2(tr(S) / (g²·tr(S^{1−γ}))), g² = det(S)^{γ/C}: rate saved at equal S-weighted distortion."""
    eigenvalues = torch.linalg.eigvalsh(block)
    channels = len(eigenvalues)
    g2 = eigenvalues.log().mean().mul(gamma).exp()
    return 0.5 * channels * math.log2(float(eigenvalues.sum() / (g2 * eigenvalues.pow(1 - gamma).sum())))


def main(argv=None):
    ensure_cosa_importable()
    from scaffold_codec.compress_and_evaluate import evaluate_views
    from scaffold_codec.entropy import indexed_gaussian_scale
    from scaffold_codec_int.int_nn_ops import ONE

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="finished COSA-GS int run directory")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    run_dir = Path(args.run)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    relative = run_dir.relative_to(OUTPUTS)
    out_dir = OUTPUTS / "E009" / Path(*relative.parts[1:])
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    cfg, bitstream, encoder, decoded, result, streams = pilot0.load_run(run_dir)
    parts = ledger(bitstream, decoded)
    test_cameras = pilot0.load_test_cameras(cfg)
    feat = streams["feat"]
    symbols, levels = feat["symbols"].cuda().double(), feat["levels"].cuda()
    sigma = indexed_gaussian_scale(levels.float()).double()
    residual = pilot0.feature_residual(encoder, result).double()
    assert torch.equal(residual.round(), symbols)
    step = pilot0.coding_step(encoder, "feat")
    mean = result["integer"]["feat_mean"].double() / ONE
    n, channels = symbols.shape
    original_bits = float(pilot0.model_bits(symbols, levels.double()).sum())
    other_bits = 8 * parts["total"] - original_bits
    block, _ = sensitivity_matrix(decoded, load_train_cameras(cfg))
    identity = torch.eye(channels, dtype=torch.float64, device="cuda")
    ones = torch.ones(channels, dtype=torch.float64, device="cuda")

    attrs = list(a.detach() for a in decoded.raw_attrs())
    arms = {}
    for arm in ["baseline", *(f"adaptive_g{g:g}" for g in GAMMAS)]:
        gamma = None if arm == "baseline" else float(arm.removeprefix("adaptive_g"))
        w, w_inv = (None, None) if gamma is None else whitening(block, gamma)
        side = 0 if gamma is None else channels * (channels + 1) // 2 * 16
        points = []
        for beta in BETAS:
            if gamma is None:
                bits, reconstructed = rotated_coding(residual, sigma, identity, beta * ones)
            else:
                bits, reconstructed = adaptive_coding(residual, sigma, w, w_inv, beta)
            attrs[0] = (mean + step * reconstructed).float()
            metrics, per_view = evaluate_views(decoded, tuple(attrs), test_cameras, cfg.data.white_background, out_dir)
            points.append({"beta": beta, "feat_bits": float(bits.sum()), "total_bits": other_bits + float(bits.sum()) + side,
                           "metrics": metrics, "per_view": per_view})
            print(f"[orbit_adaptive] {arm} β={beta}: feat {float(bits.sum()) / 8:,.0f} B, PSNR {metrics['PSNR']:.4f}, "
                  f"SSIM {metrics['SSIM']:.4f}, LPIPS {metrics['LPIPS']:.4f}", flush=True)
        arms[arm] = {"gamma": gamma, "side_bits": side, "points": points,
                     "high_rate_gain_pct_of_total": None if gamma is None else
                     100 * n * high_rate_gain_bits(block, gamma) / (8 * parts["total"])}

    def curve(arm, metric):
        sign = -1.0 if metric == "LPIPS" else 1.0
        return ([p["total_bits"] for p in arms[arm]["points"]], [sign * p["metrics"][metric] for p in arms[arm]["points"]])

    for arm in arms:
        arms[arm]["bd_rate_pct"] = {} if arm == "baseline" else {
            m: bd_rate(*curve("baseline", m), *curve(arm, m), min_overlap_db=0.05 if m == "PSNR" else 0.0)
            for m in ("PSNR", "SSIM", "LPIPS")}
    base = next(p for p in arms["baseline"]["points"] if p["beta"] == 1.0)
    (stored,) = json.loads((run_dir / "results.json").read_text()).values()
    report = {"run": str(relative), "anchors": n, "total_bytes": parts["total"], "views": len(test_cameras),
              "baseline_check": {"feat_bits": base["feat_bits"], "original_feat_bits": original_bits,
                                 "psnr": base["metrics"]["PSNR"], "stored_psnr": stored["PSNR"]},
              "arms": arms, "seconds": time.time() - start}
    path = out_dir / "orbit_adaptive.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({arm: v["bd_rate_pct"] for arm, v in arms.items()}, indent=2))
    print(f"[orbit_adaptive] wrote {path}")

    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, flatten, git_revision, upsert_registry

        run = wandb.init(project=WANDB_PROJECT, group="E009", job_type="analysis",
                         name=f"E009/{'/'.join(relative.parts[1:])}",
                         tags=["orbit-adaptive", *relative.parts[1:3]], dir=str(ROOT),
                         config={"source_run": str(relative), "betas": BETAS, "gammas": GAMMAS})
        for key, value in flatten("", {"bd_rate_pct": {a: v["bd_rate_pct"] for a, v in arms.items()},
                                       "high_rate_gain_pct_of_total": {a: v["high_rate_gain_pct_of_total"] for a, v in arms.items()}}).items():
            run.summary[key] = value
        artifact = wandb.Artifact(f"orbit-adaptive-{run.id}", type="analysis")
        artifact.add_file(str(path), name="orbit_adaptive.json")
        run.log_artifact(artifact)
        upsert_registry({"exp": "E009", "name": "/".join(relative.parts[1:]), "status": "finished",
                         "output": str(path.relative_to(ROOT)), "wandb": run.url, "wandb_id": run.id,
                         "source_run": str(relative), "project_commit": git_revision(ROOT)["commit"],
                         "wall_seconds": round(report["seconds"], 1)})
        run.finish()


if __name__ == "__main__":
    main()
