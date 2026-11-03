"""E005 Stage A: re-encode a finished int run with one attribute's quantisation step × β.

Only the encoder changes: `log_<attribute>_coding_scale` is shifted by ln(1/β) before the
official `compress()`. The steps travel in the bitstream, so the official `decompress()`
decodes it unchanged (the entropy model's scale indices stay as trained), and the decoded
model is evaluated with the official `evaluate_views` on the test views. β = 1 must give
back the run's own scene.bin byte for byte (docs/experiments/E005_encode_time_steps.md).

    python -m gsclab.probes.encode_steps --run outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..bitstream import model_and_config_loader
from ..paths import OUTPUTS, ROOT
from . import pilot0

BETAS = {"feat": (0.8, 0.9, 1.12), "gaussian_scaling": (0.8, 0.9)}


@torch.no_grad()
def reencode(encoder, name: str, beta: float) -> bytes:
    """`encoder.compress()` with attribute `name`'s step scaled by β; the model is left as it was."""
    parameter = getattr(encoder, f"log_{name}_coding_scale")
    original = parameter.detach().clone()
    coded = [p.detach().clone() for _, p in encoder.coded_model_parameters()]
    try:
        parameter.add_(math.log(1 / beta))
        return encoder.compress()
    finally:
        parameter.copy_(original)
        for (_, p), value in zip(encoder.coded_model_parameters(), coded):
            p.copy_(value)


def evaluate(model_class, cfg, bitstream: bytes, cameras, scratch: Path):
    from scaffold_codec.compress_and_evaluate import evaluate_views

    decoded = model_class(cfg.model).cuda()
    decoded.decompress(bitstream)
    decoded.eval()
    metrics, per_view = evaluate_views(decoded, decoded.raw_attrs(), cameras, cfg.data.white_background, scratch)
    del decoded
    torch.cuda.empty_cache()
    return metrics, per_view


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="finished COSA-GS int run directory")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    run_dir = Path(args.run)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    relative = run_dir.relative_to(OUTPUTS)
    out_dir = OUTPUTS / "E005" / Path(*relative.parts[1:])
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    cfg, original, encoder, decoded, _, _ = pilot0.load_run(run_dir)   # sets encoder.distance_scale
    del decoded
    torch.cuda.empty_cache()
    model_class, _ = model_and_config_loader(run_dir, int_codec=True)
    cameras = pilot0.load_test_cameras(cfg)
    (stored,) = json.loads((run_dir / "results.json").read_text()).values()

    variants = []
    for name, beta in [("none", 1.0)] + [(n, b) for n, betas in BETAS.items() for b in betas]:
        # "none": plain re-encoding (β = 1), the control that must reproduce scene.bin
        bitstream = reencode(encoder, "feat" if name == "none" else name, beta)
        metrics, per_view = evaluate(model_class, cfg, bitstream, cameras, out_dir)
        variants.append({"attribute": name, "beta": beta, "bytes": len(bitstream),
                         "identical_to_run": bitstream == original, "metrics": metrics, "per_view": per_view})
        print(f"[encode_steps] {name} β={beta}: {len(bitstream):,} B, PSNR {metrics['PSNR']:.4f}, "
              f"SSIM {metrics['SSIM']:.4f}, LPIPS {metrics['LPIPS']:.4f}", flush=True)
    report = {"run": str(relative), "original_bytes": len(original),
              "stored_results": {k: stored[k] for k in ("PSNR", "SSIM", "LPIPS", "actual_total_bytes")},
              "views": len(cameras), "variants": variants, "seconds": time.time() - start}
    path = out_dir / "encode_steps.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"[encode_steps] wrote {path}")

    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, git_revision, upsert_registry

        run = wandb.init(project=WANDB_PROJECT, group="E005", job_type="analysis",
                         name=f"E005/{'/'.join(relative.parts[1:])}",
                         tags=["encode-steps", *relative.parts[1:3]], dir=str(ROOT),
                         config={"source_run": str(relative), "views": len(cameras), "betas": BETAS})
        for v in variants:
            prefix = f"{v['attribute']}/beta{v['beta']:g}"
            run.summary[f"{prefix}/bytes"] = v["bytes"]
            for metric, value in v["metrics"].items():
                run.summary[f"{prefix}/{metric}"] = value
        artifact = wandb.Artifact(f"encode-steps-{run.id}", type="analysis")
        artifact.add_file(str(path), name="encode_steps.json")
        run.log_artifact(artifact)
        upsert_registry({"exp": "E005", "name": "/".join(relative.parts[1:]), "status": "finished",
                         "output": str(path.relative_to(ROOT)), "wandb": run.url, "wandb_id": run.id,
                         "source_run": str(relative), "project_commit": git_revision(ROOT)["commit"],
                         "wall_seconds": round(report["seconds"], 1)})
        run.finish()


if __name__ == "__main__":
    main()
