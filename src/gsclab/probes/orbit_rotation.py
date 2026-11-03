"""E006 (Orbit-R): code the features in the eigenbasis of the rendering sensitivity with
per-direction steps, measured without training (docs/experiments/E006_orbit_sensitivity_rotation.md).

The decoder rotates COSA's own prediction: mean ν = Uᵀμ and, per direction j, the std
τ_j = sqrt(Σ_k U_kj² σ_k²) the rotated residual would have if COSA's channels were
independent. Symbols are coded with COSA's discretised Gaussian at the nearest scale
level; the features are rotated back (f̂ = Uŷ, the same as folding U into the first layer
of the rendering MLPs) and the test views are rendered with the official `evaluate_views`.
The sensitivity S = Σ_i J_iᵀJ_i is estimated on training views (every 4th) with each
anchor's term capped at the 99.9% point of the per-anchor sums.

    python -m gsclab.probes.orbit_rotation --run outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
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
from .posthoc import load_train_cameras

BETAS = (0.8, 0.9, 1.0, 1.12, 1.25)
ARMS = {"baseline": ("identity", 0.0), "klt": ("klt", 0.0), "sensitivity": ("sensitivity", 0.0),
        "sensitivity_a0.5": ("sensitivity", 0.5), "sensitivity_a1": ("sensitivity", 1.0)}
WINSORIZE = 0.999


def rotated_coding(residual, sigma, basis, c):
    """Model bits and reconstructed residual (both in quantisation steps, [n, C]) when the
    residual is coded in the orthonormal `basis` (columns) with per-direction step factors c."""
    rho = residual @ basis
    tau = (sigma.square() @ basis.square()).sqrt()
    symbols = (rho / c).round()
    bits = pilot0.model_bits(symbols, pilot0.nearest_level(tau / c))
    return bits, (symbols * c) @ basis.T


def sensitivity_matrix(decoded, cameras):
    """Σ_i J_iᵀJ_i with each anchor's term capped at the WINSORIZE point; also the raw sum."""
    diag, raw = pilot0.feature_sensitivity(decoded, cameras)
    per_anchor = diag.sum(1)
    weight = (torch.quantile(per_anchor, WINSORIZE) / per_anchor.clamp_min(1e-30)).clamp(max=1.0)
    _, block = pilot0.feature_sensitivity(decoded, cameras, anchor_weight=weight)
    return block, raw


def am_over_gm(x):
    return float(x.mean() / x.log().mean().exp())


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
    out_dir = OUTPUTS / "E006" / Path(*relative.parts[1:])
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

    block, raw = sensitivity_matrix(decoded, load_train_cameras(cfg))
    eigenvalues, sensitivity_basis = torch.linalg.eigh(block)
    _, klt_basis = torch.linalg.eigh(torch.cov(residual.T))
    bases = {"identity": torch.eye(channels, dtype=torch.float64, device="cuda"),
             "klt": klt_basis, "sensitivity": sensitivity_basis}
    shape = eigenvalues / eigenvalues.log().mean().exp()

    def mixing_cost(basis):   # bits/anchor, high-rate: factorised coding of the rotated residual
        tau2 = sigma.square() @ basis.square()
        return float(0.5 * (tau2.log2() - sigma.square().log2()).sum(1).mean())

    attrs = list(a.detach() for a in decoded.raw_attrs())
    arms = {}
    for arm, (basis_name, alpha) in ARMS.items():
        basis = bases[basis_name]
        side = 0 if basis_name == "identity" else channels * channels * 16 + (channels * 16 if alpha else 0)
        points = []
        for beta in BETAS:
            c = beta * shape.pow(-alpha / 2)
            bits, reconstructed = rotated_coding(residual, sigma, basis, c)
            attrs[0] = (mean + step * reconstructed).float()
            metrics, per_view = evaluate_views(decoded, tuple(attrs), test_cameras, cfg.data.white_background, out_dir)
            points.append({"beta": beta, "feat_bits": float(bits.sum()), "total_bits": other_bits + float(bits.sum()) + side,
                           "metrics": metrics, "per_view": per_view})
            print(f"[orbit_rotation] {arm} β={beta}: feat {float(bits.sum()) / 8:,.0f} B, PSNR {metrics['PSNR']:.4f}, "
                  f"SSIM {metrics['SSIM']:.4f}, LPIPS {metrics['LPIPS']:.4f}", flush=True)
        arms[arm] = {"basis": basis_name, "alpha": alpha, "side_bits": side, "points": points}

    def curve(arm, metric):
        sign = -1.0 if metric == "LPIPS" else 1.0
        return ([p["total_bits"] for p in arms[arm]["points"]], [sign * p["metrics"][metric] for p in arms[arm]["points"]])

    for arm in arms:
        arms[arm]["bd_rate_pct"] = {} if arm == "baseline" else {
            m: bd_rate(*curve("baseline", m), *curve(arm, m), min_overlap_db=0.05 if m == "PSNR" else 0.0)
            for m in ("PSNR", "SSIM", "LPIPS")}
    base = next(p for p in arms["baseline"]["points"] if p["beta"] == 1.0)
    (stored,) = json.loads((run_dir / "results.json").read_text()).values()
    total_bits = 8 * parts["total"]
    report = {
        "run": str(relative), "anchors": n, "total_bytes": parts["total"], "views": len(test_cameras),
        "baseline_check": {"feat_bits": base["feat_bits"], "original_feat_bits": original_bits,
                           "psnr": base["metrics"]["PSNR"], "stored_psnr": stored["PSNR"]},
        "sensitivity": {"eigenvalues": eigenvalues.tolist(), "eigen_max_over_min": float(eigenvalues.max() / eigenvalues.min()),
                        "diag_max_over_min": float(block.diagonal().max() / block.diagonal().min()),
                        "raw_eigen_max_over_min": float(torch.linalg.eigvalsh(raw).max() / torch.linalg.eigvalsh(raw).min())},
        "high_rate": {
            "allocation_gain_eigen_bits_per_anchor": 0.5 * channels * math.log2(am_over_gm(eigenvalues)),
            "allocation_gain_diag_bits_per_anchor": 0.5 * channels * math.log2(am_over_gm(block.diagonal())),
            "mixing_cost_sensitivity_bits_per_anchor": mixing_cost(sensitivity_basis),
            "mixing_cost_klt_bits_per_anchor": mixing_cost(klt_basis),
            "bits_per_anchor_to_pct_of_total": 100 * n / total_bits,
        },
        "arms": arms, "seconds": None,
    }
    report["seconds"] = time.time() - start
    path = out_dir / "orbit_rotation.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({arm: v["bd_rate_pct"] for arm, v in arms.items()}, indent=2))
    print(f"[orbit_rotation] wrote {path}")

    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, flatten, git_revision, upsert_registry

        run = wandb.init(project=WANDB_PROJECT, group="E006", job_type="analysis",
                         name=f"E006/{'/'.join(relative.parts[1:])}",
                         tags=["orbit-rotation", *relative.parts[1:3]], dir=str(ROOT),
                         config={"source_run": str(relative), "betas": BETAS, "arms": ARMS, "winsorize": WINSORIZE})
        for key, value in flatten("", {"high_rate": report["high_rate"],
                                       "bd_rate_pct": {a: v["bd_rate_pct"] for a, v in arms.items()}}).items():
            run.summary[key] = value
        artifact = wandb.Artifact(f"orbit-rotation-{run.id}", type="analysis")
        artifact.add_file(str(path), name="orbit_rotation.json")
        run.log_artifact(artifact)
        upsert_registry({"exp": "E006", "name": "/".join(relative.parts[1:]), "status": "finished",
                         "output": str(path.relative_to(ROOT)), "wandb": run.url, "wandb_id": run.id,
                         "source_run": str(relative), "project_commit": git_revision(ROOT)["commit"],
                         "wall_seconds": round(report["seconds"], 1)})
        run.finish()


if __name__ == "__main__":
    main()
