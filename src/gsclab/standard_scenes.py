"""The standard scenes of 3DGS compression, with the official 3DGS models as input: the final evaluation beyond DL3DV.

Scenes: Mip-NeRF 360's 9 (outdoors: bicycle, flowers, garden, stump, treehill; indoors: room, counter, kitchen,
bonsai), Tanks and Temples' truck and train, and Deep Blending's drjohnson and playroom.

Models: the official 3DGS release (Kerbl et al. 2023), /datasets/3DGS-pretrained/models/<scene>, point_cloud/
iteration_30000. Fetched 2026-12-20 with the user's approval (scripts/data/fetch_3dgs_pretrained.sh,
scripts/data/extract_3dgs_pretrained.py; the files' SHA-256 in /datasets/3DGS-pretrained/manifests/models_zip.json).

Images and poses: /datasets/mipnerf360 and /datasets/hacpp_data/{tandt,blending}, checked against their official
archives on 2026-11-02 (docs/DATASETS.md).

Protocol: what 3DGS's render.py and metrics.py do with a released model.
- The images folder is the one the model was fitted to. render.py merges the model's cfg_args, so `images` is read
  from cfg_args and never assumed: images_4 for Mip-NeRF 360's outdoor scenes, images_2 for its indoor ones, images
  for the others.
- Views are sorted by name, and every 8th is a test view (cfg_args must say eval=True).
- Each image keeps its own size. Every such folder is under 1,600 pixels wide, which 3DGS's resolution -1 keeps.
- Metrics are taken on the 8-bit rendering, as gsclab.fcgs_render.quality does (3DGS's SSIM; LPIPS-VGG on [0, 1]
  inputs, as 3DGS's metrics.py and FCGS's validation script pass them).

Reference (REFERENCE): the 3DGS paper's per-scene values of Ours-30K. They come from arXiv 2308.04079 v1, appendix
tables 4-9, read from the arXiv HTML version on 2026-12-20 through a summary, not verbatim. Each dataset's mean of
them agrees with the paper's table 1 (read verbatim) to its printed digits: Mip-NeRF 360 27.21 / 0.815 / 0.214,
Tanks and Temples 23.14 / 0.841 / 0.183, Deep Blending 29.41 / 0.903 / 0.243. Check before quoting.

    python -m gsclab.standard_scenes inventory [--out J]                # CPU: models, cfg_args, folders, views
    python -m gsclab.standard_scenes quality --out J [--scenes a,b]     # GPU: the uncompressed models' test views
    python -m gsclab.standard_scenes verdict --results R [--out J]      # E090's H90a on a quality run
    python -m gsclab.launch --exp E090 --name ... --module gsclab.standard_scenes --config configs/e090.yaml ...
                                                                        # the same under W&B (`launched`)
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path("/datasets/3DGS-pretrained")
MODELS = ROOT / "models"
MANIFEST = ROOT / "manifests" / "models_zip.json"
DATASETS = {"mipnerf360": Path("/datasets/mipnerf360"), "tandt": Path("/datasets/hacpp_data/tandt"),
            "blending": Path("/datasets/hacpp_data/blending")}
SCENES = {"bicycle": "mipnerf360", "flowers": "mipnerf360", "garden": "mipnerf360", "stump": "mipnerf360",
          "treehill": "mipnerf360", "room": "mipnerf360", "counter": "mipnerf360", "kitchen": "mipnerf360",
          "bonsai": "mipnerf360", "truck": "tandt", "train": "tandt", "drjohnson": "blending",
          "playroom": "blending"}
# Ours-30K of the 3DGS paper: (PSNR, SSIM, LPIPS); see the module's docstring for the source and its check
REFERENCE = {"bicycle": (25.246, 0.771, 0.205), "flowers": (21.520, 0.605, 0.336), "garden": (27.410, 0.868, 0.103),
             "stump": (26.550, 0.775, 0.210), "treehill": (22.490, 0.638, 0.317), "room": (30.632, 0.914, 0.220),
             "counter": (28.700, 0.905, 0.204), "kitchen": (30.317, 0.922, 0.129), "bonsai": (31.980, 0.938, 0.205),
             "truck": (25.187, 0.879, 0.148), "train": (21.097, 0.802, 0.218),
             "drjohnson": (28.766, 0.899, 0.244), "playroom": (30.044, 0.906, 0.241)}
TABLE1 = {"mipnerf360": (27.21, 0.815, 0.214), "tandt": (23.14, 0.841, 0.183), "blending": (29.41, 0.903, 0.243)}
_ARG = re.compile(r"(\w+)=('(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"|[^,()]*)")


def scene_dir(scene: str) -> Path:
    return DATASETS[SCENES[scene]] / scene


def model_ply(scene: str, iteration: int = 30000) -> Path:
    return MODELS / scene / "point_cloud" / f"iteration_{iteration}" / "point_cloud.ply"


def cfg_args(scene: str) -> dict:
    """The model's cfg_args (an argparse Namespace's repr, written by 3DGS's train.py), parsed as text: quoted values
    as strings, True/False, integers and floats; nothing is evaluated."""
    text = (MODELS / scene / "cfg_args").read_text().strip()
    out = {}
    for key, raw in _ARG.findall(text):
        raw = raw.strip()
        if raw[:1] in "'\"" and raw[-1:] == raw[:1]:
            out[key] = raw[1:-1]
        elif raw in ("True", "False"):
            out[key] = raw == "True"
        else:
            try:
                out[key] = int(raw)
            except ValueError:
                try:
                    out[key] = float(raw)
                except ValueError:
                    out[key] = raw
    return out


def protocol(scene: str) -> dict:
    """The model's evaluation settings from its cfg_args, checked against what this module renders."""
    cfg = cfg_args(scene)
    images = cfg.get("images") or "images"
    assert cfg.get("eval") is True, f"{scene}: cfg_args eval={cfg.get('eval')!r} (the test views were not held out)"
    assert cfg.get("white_background") in (False, None), f"{scene}: white background"
    assert cfg.get("sh_degree", 3) == 3, f"{scene}: sh_degree {cfg.get('sh_degree')}"
    assert cfg.get("resolution", -1) in (-1, 1), f"{scene}: resolution {cfg.get('resolution')} (not handled here)"
    return {"images": images, "resolution": cfg.get("resolution", -1), "eval": True}


def ply_vertices(path: Path) -> int:
    with path.open("rb") as f:
        head = f.read(4096)
    m = re.search(rb"element vertex (\d+)", head)
    assert head.startswith(b"ply") and m, f"{path}: no PLY vertex count"
    return int(m.group(1))


def inventory() -> dict:
    """Per scene: the models' Gaussians, the cfg_args protocol, the images folder's size and the test views."""
    from . import fcgs_render as fr

    out = {}
    for scene in SCENES:
        p = protocol(scene)
        vs = fr.views(scene_dir(scene), "test", p["images"])
        everything = fr.views(scene_dir(scene), "all", p["images"])
        out[scene] = {"dataset": SCENES[scene], "gaussians_30k": ply_vertices(model_ply(scene)),
                      "gaussians_7k": ply_vertices(model_ply(scene, 7000)), "protocol": p,
                      "cfg_args": cfg_args(scene), "views": len(everything), "test_views": len(vs),
                      "size": [vs[0].width, vs[0].height]}
    return out


def quality(scenes: list[str], with_lpips: bool = True, store=None) -> dict:
    """The uncompressed 30K models at their test views; each with the paper's Ours-30K beside it. The smallest scene
    goes first; before a scene is read, main memory is asked for (gsclab.main_memory). `store` (gsclab.scene_store)
    keeps the finished scenes, so that a stopped run goes on."""
    import torch

    from . import fcgs_bridge as fb
    from . import fcgs_render as fr
    from . import main_memory
    from .fcgs_rate_quality import PER_MILLION, decoded

    out = {}
    for scene in sorted(scenes, key=lambda s: model_ply(s).stat().st_size):
        ply = model_ply(scene)
        if store is not None and store.has(ply):
            continue
        p = protocol(scene)
        main_memory.wait_for(PER_MILLION * ply_vertices(ply) / 1e6, f"the pictures of {scene}")
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        xyz, geo, colours = decoded(None, *fb.read_gaussians_cpu(ply))
        vs, count = fr.views(scene_dir(scene), "test", p["images"]), int(xyz.shape[0])
        shown = fr.pictures(xyz, geo, vs, colours)     # (all views are drawn before they are judged: the Gaussians
        del xyz, geo, colours                          #  have left the card when LPIPS's network needs it)
        torch.cuda.empty_cache()
        q = fr.scores(shown, vs, with_lpips=with_lpips)
        ref = REFERENCE[scene]
        out[scene] = {"gaussians": count, "images": p["images"], **q,
                      "paper": {"psnr": ref[0], "ssim": ref[1], "lpips": ref[2]},
                      "psnr_minus_paper": q["psnr"] - ref[0], "seconds": round(time.time() - t0, 1),
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
        print(f"{scene}: {count} Gaussians, PSNR {q['psnr']:.3f} (paper {ref[0]:.3f}), SSIM {q['ssim']:.4f}, "
              f"LPIPS {q['lpips'] if q['lpips'] is None else round(q['lpips'], 4)}, {out[scene]['seconds']} s, "
              f"peak {out[scene]['peak_gib']} GiB", flush=True)
        if store is not None:
            store.keep(ply, out[scene])
        torch.cuda.empty_cache()
    if store is not None:
        out = store.records_of([model_ply(s) for s in scenes])       # (by the models' folders: the scenes' names)
    return {s: out[s] for s in scenes}


REPRODUCED_DB, CLOSE_DB = 0.10, 0.30       # E090's H90a, fixed before any run (docs/experiments/E090_*.md)
EPS_DB = 1e-9                              # the floats' representation at a threshold (0.1 + 21.097 - 21.097 > 0.1)


def verdict(results: dict) -> dict:
    """E090's H90a on a quality run's results ({scene: {...}} or results.json's {"standard_scenes": {...}}): our
    PSNR minus the paper's Ours-30K per scene; reproduced if every scene is within 0.10 dB, close if every scene is
    within 0.30 dB (and one is beyond 0.10), not reproduced otherwise. All 13 scenes are required."""
    res = results.get("standard_scenes", results)
    missing = [s for s in SCENES if s not in res]
    assert not missing, f"scenes missing: {missing}"
    diff = {s: res[s]["psnr"] - REFERENCE[s][0] for s in SCENES}
    worst = max(abs(d) for d in diff.values())
    word = ("reproduced" if worst <= REPRODUCED_DB + EPS_DB else "close" if worst <= CLOSE_DB + EPS_DB
            else "not reproduced")
    means = {d: {"psnr": sum(res[s]["psnr"] for s in SCENES if SCENES[s] == d) / sum(SCENES[s] == d for s in SCENES),
                 "paper": TABLE1[d][0]} for d in TABLE1}
    return {"verdict": word, "worst_abs_db": worst, "psnr_minus_paper": diff,
            "beyond_0.10": [s for s, d in diff.items() if abs(d) > REPRODUCED_DB + EPS_DB],
            "ssim_minus_paper": {s: res[s]["ssim"] - REFERENCE[s][1] for s in SCENES},
            "lpips_minus_paper": {s: (None if res[s]["lpips"] is None else res[s]["lpips"] - REFERENCE[s][2])
                                  for s in SCENES},
            "dataset_means": means}


def _cap_gpu():
    import os

    import torch
    frac = os.environ.get("GSCLAB_GPU_FRACTION")
    if frac:
        torch.cuda.set_per_process_memory_fraction(float(frac))


def launched(config: str, overrides: list[str]) -> int:
    """Under gsclab.launch (`python -m gsclab.standard_scenes <config.yaml> key=value ... data.model_path=<out>`):
    mode=quality (scenes: a list, default all 13; lpips: true). Writes results.json (one entry per scene),
    per_view.json (one row per scene, the launcher's W&B table), views.json (each test view's PSNR) and metrics.jsonl
    (one test record per scene, in SCENES order: W&B's test/*)."""
    import yaml

    cfg = yaml.safe_load(Path(config).read_text()) or {}
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    out = Path(cfg["data.model_path"])
    out.mkdir(parents=True, exist_ok=True)
    assert cfg.get("mode", "quality") == "quality", f"mode {cfg.get('mode')!r}"
    scenes = list(cfg.get("scenes") or SCENES)
    _cap_gpu()
    from . import fcgs_rate_quality  # noqa: F401  (the store's key holds the modules this process has loaded)
    from .scene_store import SceneStore

    res = quality(scenes, bool(cfg.get("lpips", True)), SceneStore(out, cfg, [model_ply(s) for s in scenes]))
    views = {s: r.pop("per_view") for s, r in res.items()}
    (out / "views.json").write_text(json.dumps(views, indent=1) + "\n")
    (out / "results.json").write_text(json.dumps({"standard_scenes": res}, indent=1) + "\n")
    (out / "per_view.json").write_text(json.dumps({"standard_scenes": {
        s: {"PSNR": r["psnr"], "SSIM": r["ssim"], "LPIPS": r["lpips"]} for s, r in res.items()}}) + "\n")
    with (out / "metrics.jsonl").open("a") as f:
        for k, s in enumerate(SCENES, 1):
            if s in res:
                r = res[s]
                f.write(json.dumps({"iteration": k, "test_scene": s, "test_psnr": r["psnr"], "test_ssim": r["ssim"],
                                    "test_lpips": r["lpips"], "test_psnr_minus_paper": r["psnr_minus_paper"],
                                    "test_gaussians": r["gaussians"]}) + "\n")
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0].endswith((".yaml", ".yml")):
        return launched(argv[0], argv[1:])
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("inventory", "quality", "verdict"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--no-lpips", action="store_true")
    ap.add_argument("--results", type=Path, help="verdict: a quality run's results.json")
    a = ap.parse_args(argv)
    if a.mode == "inventory":
        res = inventory()
    elif a.mode == "verdict":
        res = verdict(json.loads(a.results.read_text()))
        print(f"E090 H90a: {res['verdict']} (largest |PSNR - paper| {res['worst_abs_db']:.3f} dB; beyond 0.10 dB: "
              f"{res['beyond_0.10'] or 'none'})", flush=True)
    else:
        _cap_gpu()
        res = quality([s.strip() for s in a.scenes.split(",") if s.strip()], with_lpips=not a.no_lpips)
    text = json.dumps(res, indent=1)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
