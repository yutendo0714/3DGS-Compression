"""A check of gsclab.fcgs_render (not an experiment): one DL3DV-GS scene rendered at its test views, as stored (the
pre-trained 3DGS) and as FCGS's public checkpoints code it (the decoded scene compress() returns, computed by
gsclab.fcgs_render.reconstruct without the entropy coder; no bits here: E069 has them). PSNR, SSIM and LPIPS as
FCGS's validation script measures them.

    python -m gsclab.capped --gpu-fraction 0.125 --threads 2 --report-peak gsclab.probes.fcgs_render_check \
        --scene 23a1c8101358 --lambdas 0.0001 0.0004 0.0016 --out outputs/fcgs_render_check
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from .. import dl3dv_imgs as di
from .. import fcgs_bridge as fb
from .. import fcgs_render as fr
from ..paths import ROOT


def scene_paths(prefix: str) -> tuple[Path, Path]:
    for subset, scene in di.e069_scenes():
        if scene.startswith(prefix):
            ply = di.DATA / "3DGS" / subset / scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"
            return ply, di.scene_dir(subset, scene)
    raise SystemExit(f"no E069 scene starts with {prefix}")


@torch.no_grad()
def coded(ply: Path, lam: float) -> tuple[torch.Tensor, torch.Tensor, int, float]:
    """(positions, decoded attributes, fea-path rows, seconds) of FCGS's public checkpoint at `lam`, part by part as
    FCGS's encoder script codes a scene (gsclab.fcgs_render.reconstruct: compress()'s decoded scene without the
    entropy coder)."""
    model = fb.codec(lam)
    xyz, fea = fb.read_gaussians(ply)
    out_xyz, out_fea, on = [], [], 0
    t0 = time.time()
    for s in range(math.ceil(xyz.shape[0] / fb.STEP)):
        rows = slice(s * fb.STEP, (s + 1) * fb.STEP)
        cx, cf, mask = fr.reconstruct(model, xyz[rows], fea[rows])
        out_xyz.append(cx)
        out_fea.append(cf)
        on += int(mask.sum())
    return torch.cat(out_xyz), torch.cat(out_fea), on, time.time() - t0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scene", required=True, help="the start of an E069 scene id (its images fetched)")
    parser.add_argument("--lambdas", type=float, nargs="*", default=[0.0004])
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "fcgs_render_check")
    args = parser.parse_args(argv)
    ply, folder = scene_paths(args.scene)
    vs = fr.views(folder, "test")
    decoded = {}
    for lam in args.lambdas:                       # coding first (its peak), the decoded scenes kept on the CPU
        cx, cf, rows_on, seconds = coded(ply, lam)
        decoded[lam] = (cx.cpu(), cf.cpu(), rows_on, seconds)
        del cx, cf
        torch.cuda.empty_cache()
    xyz, fea = fb.read_gaussians(ply)
    report = {"scene": ply.parents[2].name, "gaussians": int(xyz.shape[0]), "test_views": len(vs),
              "size": [vs[0].width, vs[0].height]}
    t0 = time.time()
    report["original"] = fr.quality(xyz, fea, vs)
    report["original"]["seconds"] = round(time.time() - t0, 1)
    print(f"[render_check] original: PSNR {report['original']['psnr']:.3f}, SSIM {report['original']['ssim']:.4f}, "
          f"LPIPS {report['original']['lpips']:.4f} ({len(vs)} views, {report['original']['seconds']} s)", flush=True)
    del xyz, fea
    for lam, (cx, cf, rows_on, seconds) in decoded.items():
        q = fr.quality(cx.cuda(), cf.cuda(), vs)
        q.update(fea_rows=rows_on, seconds=round(seconds, 1))
        report[f"fcgs_{lam:g}"] = q
        print(f"[render_check] FCGS lambda {lam:g}: fea rows {rows_on}, PSNR {q['psnr']:.3f}, SSIM {q['ssim']:.4f}, "
              f"LPIPS {q['lpips']:.4f}", flush=True)
        torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{report['scene'][:12]}.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
