"""The pictures of a set of scenes as FCGS decodes them at its rates, beside the uncompressed 3DGS (docs/experiments/E094_fcgs_combined_rates.md).

E069's arms, the memories and their heads change FCGS's entropy model alone, so at one rate every one of them decodes the same Gaussians: one run of this module
is the picture side of all their rate-distortion curves. Per scene the test views (gsclab.fcgs_render: every 8th by name, FCGS's validation rules, the rendering
rounded to 8 bits): PSNR, SSIM and LPIPS of the uncompressed scene and of what FCGS's decoder gives at each of `rates` (fcgs_render.reconstruct, part by part).
The sets are gsclab.fcgs_combined_train.plys_of's; 3DGS's standard scenes are read with their own image folders (gsclab.standard_scenes.protocol).

    python -m gsclab.launch --exp E094 --name quality/official --module gsclab.fcgs_rate_quality --config configs/fcgs/e094_quality.yaml \\
        --output outputs/E094/quality/official -- scene_set=official

Scenes are kept as they are measured (gsclab.scene_store): a stopped run goes on. As a guest beside the queues (`give_way`: its reservation's name) it leaves between
two scenes when a queue has let go of the card (exit 75, hand_probes/ops/give_way.py).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

from . import fcgs_bridge as fb
from . import fcgs_render as fr
from .fcgs_memory_train import load_config
from .fcgs_train import scene_id

RAW = "uncompressed"


def views_of(ply: Path) -> list:
    """A scene's test views, by the rules its 3DGS was made with."""
    from . import dl3dv_imgs as di
    from . import standard_scenes as ss

    name = scene_id(ply)
    if name in ss.SCENES:
        return fr.views(ss.scene_dir(name), "test", ss.protocol(name)["images"])
    return fr.views(di.scene_dir(ply.parents[3].name, name), "test")


@torch.no_grad()
def decoded(model, xyz: torch.Tensor, fea: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """What FCGS's decoder gives for a scene (on the CPU in, on the card out), part by part as its encoder's script cuts it."""
    parts = [fr.reconstruct(model, xyz[a: a + fb.STEP].cuda(), fea[a: a + fb.STEP].cuda())[:2] for a in range(0, len(xyz), fb.STEP)]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


@torch.no_grad()
def scene_record(models: dict, ply: Path, with_lpips: bool = True) -> dict:
    """{"gaussians", "views", RAW and per rate {"psnr", "ssim", "lpips", "per_view"}}."""
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    xyz, fea = fb.read_gaussians_cpu(ply)
    vs, out = views_of(ply), {"gaussians": len(xyz)}
    for rate, model in ((RAW, None), *models.items()):
        x, f = (xyz.cuda(), fea.cuda()) if model is None else decoded(model, xyz, fea)
        q = fr.quality(x, f, vs, with_lpips=with_lpips)
        out["views"] = q.pop("views")
        out[rate] = q
        del x, f
        torch.cuda.empty_cache()
    return {**out, "seconds": round(time.time() - t0, 1), "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}


def means(records: dict, rate: str) -> dict:
    """The scenes' averages (a scene's own values are its views' averages), as the papers' tables give them."""
    return {k: sum(r[rate][k] for r in records.values()) / len(records) for k in ("psnr", "ssim", "lpips") if all(r[rate][k] is not None for r in records.values())}


def main(argv=None) -> int:
    from .fcgs_combined_train import plys_of
    from .fcgs_error_train import AGAIN, guest
    from .scene_store import SceneStore

    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    cfg = load_config(argv[0], argv[1:])
    out, rates = Path(cfg["data.model_path"]), [str(r) for r in cfg["rates"]]
    out.mkdir(parents=True, exist_ok=True)
    plys = plys_of(str(cfg["scene_set"]))
    if cfg.get("scene"):
        plys = [p for p in plys if scene_id(p).startswith(str(cfg["scene"]))]
    for ply in plys:                                                    # (before anything is measured)
        assert views_of(ply), f"{ply}: no views"
    way, models = guest(cfg), {r: fb.codec(float(r)) for r in rates}
    store = SceneStore(out, cfg, plys, [fb.FCGS_ROOT / "checkpoints" / f"checkpoint_{float(r)}.pkl" for r in rates])
    for k, ply in enumerate(plys, 1):
        if not store.has(ply):
            if way is not None and way.gone():
                print(f"giving way: {', '.join(way.gone())} let go of the card", flush=True)
                return AGAIN
            rec = scene_record(models, ply, bool(cfg.get("lpips", True)))
            store.keep(ply, rec)
            print(f"[quality] {scene_id(ply)[:12]}: {rec['gaussians']} Gaussians, {rec['views']} views, PSNR "
                  + ", ".join(f"{r} {rec[r]['psnr']:.3f}" for r in (RAW, *rates)) + f", {rec['seconds']} s, peak {rec['peak_gib']} GiB", flush=True)
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps({"iteration": k, **{f"test_psnr_{r}": rec[r]["psnr"] for r in (RAW, *rates)}}) + "\n")
    records = store.records_of(plys)
    summary = {r: means(records, r) for r in (RAW, *rates)}
    (out / "results.json").write_text(json.dumps({"fcgs": {"set": cfg["scene_set"], "rates": rates, "means": summary, "scenes": records}}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
