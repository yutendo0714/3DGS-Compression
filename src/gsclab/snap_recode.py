"""E059 (docs/experiments/E059_snapped_anchors.md): a finished O3 run coded again from its trained state with the side
coders (gsclab.models.cosa_orbit_side: E056's features-first mask, E057's context-coded coordinates) and the anchors
alone in their cell of 2^L fine voxels snapped to its centre with their offsets compensated (gsclab.models
.context_octree.snap, gsclab.snapcoder), L = 0 (no snapping, the reference), 1 and 2; no training. Per L:

  - encode: the trained state (checkpoints/final.pt; the header's distance scale from scene.bin), snapped, coded by
    O3's compress with the snapped geometry stream, then E056's mask transcoding;
  - decode check: the container decoded by a fresh decoder against COSA's decoder on the O3-level container (every
    decoded value identical), and the decoded offsets, position and Gaussian scaling within half a step of the
    encoder's (snapped, compensated) values, the anchors exactly at the snapped positions;
  - evaluation: the decoded model on the test views (COSA's evaluate_views: PSNR, SSIM, LPIPS);
  - the ledger of the container (components summing to its size).
The encoder's choice is the L with the smallest file. outputs/E059/<the run's path under outputs/>/: scene_L<L>.bin,
snap_recode.json; a W&B analysis run (group E059) and the line in docs/experiments/runs.jsonl.

    python -m gsclab.capped --gpu-fraction 0.17 --threads 4 gsclab.snap_recode outputs/E023/mipnerf360/counter/...
"""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch

from .mask_recode import SOURCE_MODULES, source_module
from .paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E059"
LEVELS = (0, 1, 2)
TOLERANCE = 0.5 + 1e-3


def output_dir(run: Path) -> Path:
    return OUTPUTS / EXP / run.resolve().relative_to(OUTPUTS.resolve())


def test_cameras(cfg):
    """The test views with their images on the CPU (each moved to the GPU when it is evaluated): the 30 images of a
    1.6K scene take about 0.6 GB, which the probe's 3.5 GB cannot spare beside the renders and LPIPS."""
    from types import SimpleNamespace
    ensure_cosa_importable()
    from scene.dataset_readers import sceneLoadTypeCallbacks
    from utils.camera_utils import cameraList_from_camInfos
    data = cfg.data
    info = sceneLoadTypeCallbacks["Colmap"](data.source_path, data.images, data.eval, data.lod)
    return cameraList_from_camInfos(info.test_cameras, 1.0, SimpleNamespace(resolution=data.resolution, data_device="cpu"))


def trained(run: Path, model_class, cfg):
    """The trained state as compress() codes it, with the header's distance scale."""
    model = model_class(cfg.model).cuda()
    model.restore_model_state(torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    header = (run / "scene.bin").read_bytes()[:64]
    at = 24 + (16 if cfg.model.physical_voxel_size == 0 else 0)
    model.distance_scale = float(np.frombuffer(header[at:at + 4], dtype=np.float32)[0])
    return model


@torch.no_grad()
def light_metrics(model, cameras, white: bool) -> dict:
    """PSNR and SSIM of the 8-bit renders (no LPIPS: for checks in little GPU memory)."""
    from types import SimpleNamespace
    from scaffold_codec.renderer import prefilter_voxel, render
    from utils.image_utils import psnr
    from utils.loss_utils import ssim
    pipe = SimpleNamespace(debug=False)
    background = torch.tensor([1.0, 1.0, 1.0] if white else [0.0] * 3, device="cuda")
    attrs = model.raw_attrs()
    ps, ss = [], []
    for camera in cameras:
        visible = prefilter_voxel(camera, model, pipe, background, attrs)
        pred = render(camera, model, pipe, background, attrs=attrs, visible_mask=visible)["render"].clamp(0, 1)
        pred = (pred * 255).round() / 255
        target = camera.original_image.to(pred.device)
        ps.append(psnr(pred, target).mean().item())
        ss.append(ssim(pred, target).item())
    return {"PSNR": float(np.mean(ps)), "SSIM": float(np.mean(ss)), "LPIPS": float("nan")}


@torch.no_grad()
def one(run: Path, levels: int, cameras, light: bool = False) -> tuple[dict, bytes]:
    ensure_cosa_importable()
    from scaffold_codec.compress_and_evaluate import evaluate_views
    from .bitstream import components, ledger
    from .models import cosa_orbit, cosa_orbit_side as side
    from .models.context_octree import snap
    from .models.features_first_mask import FloatModel, decoded_state, transcode

    cfg = cosa_orbit.load_config(str(run / "config.yaml"))
    model = trained(run, side.CompressedGaussianModel, cfg)
    report = {"levels": levels}
    if levels:
        report["snap"] = snap(model, levels)
    t0 = time.perf_counter()
    official = cosa_orbit.CompressedGaussianModel.compress(model)          # O3's container (with our geometry)
    new, mask_report = transcode(side.CompressedGaussianModel, cfg.model, official, "cuda")
    report.update(encode_seconds=round(time.perf_counter() - t0, 1), mask_form=mask_report["form"],
                  geometry=getattr(model, "geometry_report", {}))
    # what the encoder holds (the offsets and scalings it coded; the anchors where the decoder will put them)
    held = {"anchor": model.anchor.detach().clone(), "offset": model.offset.detach().clone(),
            "log_position_scaling": model.log_position_scaling.detach().clone(),
            "log_gaussian_scaling": model.log_gaussian_scaling.detach().clone(),
            "steps": {"offset": float(1 / (model.log_offset_coding_scale.exp() + 1e-8)),
                      "log_position_scaling": float(1 / (model.log_position_scaling_coding_scale.exp() + 1e-8)),
                      "log_gaussian_scaling": float(1 / (model.log_gaussian_scaling_coding_scale.exp() + 1e-8))}}
    del model
    reference = side.CompressedGaussianModel(cfg.model).cuda()
    FloatModel.decompress(reference, official)
    expected = decoded_state(reference)
    del reference
    decoder = side.CompressedGaussianModel(cfg.model).cuda()
    t0 = time.perf_counter()
    decoder.decompress(new)
    report["decode_seconds"] = round(time.perf_counter() - t0, 1)
    got = decoded_state(decoder)
    report["decode_check"] = {k: bool(torch.equal(expected[k], got[k])) for k in expected}
    report["anchors_where_snapped"] = bool(torch.equal(got["anchor"], held["anchor"]))
    mask = got["mask"].bool()
    errors = {}
    for name in ("offset", "log_position_scaling", "log_gaussian_scaling"):
        diff = (got[name] - held[name]).abs() / held["steps"][name]
        if name == "offset":
            diff = diff[mask[:, :, None].expand_as(diff)]
        errors[name] = float(diff.max())
    report["max_error_in_steps"] = errors
    counted = ledger(new, decoder)
    report["ledger"] = {**components(counted), "total": counted["total"]}
    assert counted["total"] == len(new)
    del expected, got, held, mask
    torch.cuda.empty_cache()                       # the coders' working memory, before the renders and LPIPS
    decoder.eval()
    t0 = time.perf_counter()
    if light:
        metrics = light_metrics(decoder, cameras, cfg.data.white_background)
    else:
        metrics, _ = evaluate_views(decoder, decoder.raw_attrs(), cameras, cfg.data.white_background,
                                    output_dir(run))
    report["evaluate_seconds"] = round(time.perf_counter() - t0, 1)
    report.update(bytes=len(new), **{k: float(v) for k, v in metrics.items() if k in ("PSNR", "SSIM", "LPIPS")})
    del decoder
    torch.cuda.empty_cache()
    return report, new


def ok(report: dict) -> bool:
    return all(report["decode_check"].values()) and report["anchors_where_snapped"] and all(
        v <= TOLERANCE for v in report["max_error_in_steps"].values())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    ensure_cosa_importable()
    from .models import cosa_orbit
    for run in args.runs:
        run = run.resolve()
        out = output_dir(run)
        if (out / "snap_recode.json").exists() and not args.force:
            print(f"[snap_recode] {out.relative_to(ROOT)}: done before", flush=True)
            continue
        module = source_module(run)
        assert module in SOURCE_MODULES, f"{run}: {module!r} (O3 runs only)"
        t0 = time.time()
        cfg = cosa_orbit.load_config(str(run / "config.yaml"))
        cameras = test_cameras(cfg)
        out.mkdir(parents=True, exist_ok=True)
        variants = {}
        for levels in LEVELS:
            report, data = one(run, levels, cameras)
            (out / f"scene_L{levels}.bin").write_bytes(data)
            variants[str(levels)] = report
            print(f"[snap_recode] {out.relative_to(ROOT)} L={levels}: {report['bytes']:,} B, PSNR {report['PSNR']:.4f}, "
                  f"SSIM {report['SSIM']:.4f}, LPIPS {report['LPIPS']:.4f}, check {'OK' if ok(report) else 'FAILED'} "
                  f"{report['max_error_in_steps']}", flush=True)
        chosen = min(LEVELS, key=lambda L: variants[str(L)]["bytes"])
        stored = next(iter(json.loads((run / "results.json").read_text()).values()))
        result = {"source_run": str(run.relative_to(ROOT.resolve())), "official_bytes": len((run / "scene.bin").read_bytes()),
                  "stored": {k: stored[k] for k in ("PSNR", "SSIM", "LPIPS")}, "variants": variants, "chosen": chosen,
                  "all_ok": all(ok(r) for r in variants.values()), "seconds": round(time.time() - t0, 1)}
        if not args.no_wandb:
            import wandb
            from .launch import WANDB_PROJECT, git_revision, upsert_registry
            name = "/".join(out.relative_to(OUTPUTS).parts)
            wb = wandb.init(project=WANDB_PROJECT, group=EXP, job_type="analysis", name=name, dir=str(ROOT),
                            tags=["snap-recode", *out.relative_to(OUTPUTS).parts[1:3]],
                            config={"source_run": result["source_run"], "levels": list(LEVELS)})
            summary = {"chosen_levels": chosen, "checks/ok": result["all_ok"]}
            for L, r in variants.items():
                summary.update({f"L{L}/bytes": r["bytes"], f"L{L}/PSNR": r["PSNR"], f"L{L}/SSIM": r["SSIM"],
                                f"L{L}/LPIPS": r["LPIPS"], f"L{L}/geom": r["ledger"]["geom"],
                                f"L{L}/offset": r["ledger"]["offset"]})
            wb.summary.update(summary)
            result["wandb"] = {"id": wb.id, "url": wb.url}
            (out / "snap_recode.json").write_text(json.dumps(result, indent=1))
            artifact = wandb.Artifact(f"snap-recode-{wb.id}", type="analysis")
            artifact.add_file(str(out / "snap_recode.json"), name="snap_recode.json")
            wb.log_artifact(artifact)
            upsert_registry({"exp": EXP, "name": name, "status": "finished" if result["all_ok"] else "failed-check",
                             "output": str(out.relative_to(ROOT)), "wandb": wb.url, "wandb_id": wb.id,
                             "source_run": result["source_run"], "project_commit": git_revision(ROOT)["commit"],
                             "wall_seconds": result["seconds"]})
            wb.finish()
        else:
            (out / "snap_recode.json").write_text(json.dumps(result, indent=1))
        base, best = variants["0"], variants[str(chosen)]
        print(f"[snap_recode] {out.relative_to(ROOT)}: chosen L={chosen}: {100 * (best['bytes'] / base['bytes'] - 1):+.3f}% "
              f"vs L=0, PSNR {best['PSNR'] - base['PSNR']:+.4f} dB, checks {'OK' if result['all_ok'] else 'FAILED'}, "
              f"{result['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
