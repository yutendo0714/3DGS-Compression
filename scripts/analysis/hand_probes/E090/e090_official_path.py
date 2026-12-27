"""E090's second look (docs/experiments/E090_standard_scenes_protocol.md): the released 3DGS models drawn and measured by 3DGS's own code, as FCGS's repository carries it (scene/dataset_readers,
utils/camera_utils, scene/gaussian_model, gaussian_renderer, utils/image_utils.psnr, utils/loss_utils.ssim), in the way of 3DGS's render.py and metrics.py: the pictures are written as PNG and read
back. Beside them gsclab.fcgs_render's numbers (outputs/E090/phase1/uncompressed_30k). Nothing is written into the datasets' folders (the points3D.ply that 3DGS's Scene would make is not asked for).

    e090_official_path.py <out.json> <scene> [<scene> ...]          (GSCLAB_GPU_FRACTION caps it)"""
import json
import os
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

import torch
import torchvision
from PIL import Image

from gsclab import fcgs_bridge as fb
from gsclab import main_memory
from gsclab import standard_scenes as ss

ROOT = Path(__file__).resolve().parents[4]
OURS = ROOT / "outputs" / "E090" / "phase1" / "uncompressed_30k" / "scenes.jsonl"     # (gsclab.scene_store's records)


def cameras(scene: str) -> list:
    """The test views, as readColmapSceneInfo and Scene make them (sorted by name, every 8th)."""
    from scene.colmap_loader import read_extrinsics_binary, read_intrinsics_binary
    from scene.dataset_readers import readColmapCameras
    from utils.camera_utils import cameraList_from_camInfos

    folder, args = ss.scene_dir(scene), ss.cfg_args(scene)
    sparse = folder / "sparse" / "0"
    infos = readColmapCameras(cam_extrinsics=read_extrinsics_binary(str(sparse / "images.bin")), cam_intrinsics=read_intrinsics_binary(str(sparse / "cameras.bin")),
                              images_folder=str(folder / args["images"]), presample_cam_infos=None)
    infos = [c for i, c in enumerate(sorted(infos, key=lambda c: c.image_name)) if i % 8 == 0]
    return cameraList_from_camInfos(infos, 1.0, Namespace(resolution=int(args["resolution"]), data_device="cuda"), None)


@torch.no_grad()
def measured(scene: str) -> dict:
    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from utils.image_utils import psnr
    from utils.loss_utils import ssim

    main_memory.wait_for(2.0 * ss.ply_vertices(ss.model_ply(scene)) / 1e6, f"3DGS's own reading of {scene}")
    gaussians = GaussianModel(3)
    gaussians.load_ply(str(ss.model_ply(scene)))
    pipe = Namespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    background, out = torch.zeros(3, device="cuda"), {"psnr": [], "ssim": [], "names": []}
    with tempfile.TemporaryDirectory() as tmp:
        for view in cameras(scene):
            for name, picture in (("render", render(view, gaussians, pipe, background)["render"]), ("gt", view.original_image[0:3, :, :])):
                torchvision.utils.save_image(picture, f"{tmp}/{name}.png")
            a, b = (torchvision.transforms.functional.to_tensor(Image.open(f"{tmp}/{name}.png")).unsqueeze(0)[:, :3, :, :].cuda() for name in ("render", "gt"))
            out["psnr"].append(psnr(a, b).mean().item())
            out["ssim"].append(ssim(a, b).mean().item())
            out["names"].append(view.image_name)
    return {"psnr": sum(out["psnr"]) / len(out["psnr"]), "ssim": sum(out["ssim"]) / len(out["ssim"]), "views": len(out["names"]), "per_view": dict(zip(out["names"], out["psnr"])),
            "gaussians": len(gaussians.get_xyz)}


def beside(scene: str, r: dict) -> dict:
    """gsclab's numbers of the scene minus this record's, once phase 1 has kept them."""
    mine = {line["scene"]: line["record"] for line in map(json.loads, OURS.read_text().splitlines())}.get(scene)
    if mine is None:
        return {}
    assert mine["gaussians"] == r["gaussians"] and list(mine["per_view"]) == list(r["per_view"]), f"{scene}: other views or Gaussians"
    return {"ours_minus_this": {k: mine[k] - r[k] for k in ("psnr", "ssim")}, "largest_of_a_view": max(abs(mine["per_view"][n] - v) for n, v in r["per_view"].items())}


def main() -> int:
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    file = Path(sys.argv[1])
    got = json.loads(file.read_text()) if file.exists() else {}
    for scene in sys.argv[2:]:
        r = got[scene] if scene in got else measured(scene)
        got[scene] = {**r, **beside(scene, r)}
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(got, indent=1) + "\n")
        r = got[scene]
        print(f"{scene}: {r['gaussians']} Gaussians, {r['views']} views, PSNR {r['psnr']:.4f}, SSIM {r['ssim']:.5f}"
              + (f"; ours minus this {r['ours_minus_this']['psnr']:+.6f} dB, {r['ours_minus_this']['ssim']:+.8f}, a view at most {r['largest_of_a_view']:.6f} dB" if "ours_minus_this" in r else ""), flush=True)
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
