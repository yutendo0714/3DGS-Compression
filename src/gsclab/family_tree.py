"""3DGS trained anew with every Gaussian's family on record (docs/experiments/E097_family_tree.md): of which Gaussian it is a copy, since which step, by cloning or by splitting.

The training is 3DGS's own recipe: the loop of its train.py (2023) with the defaults of its OptimizationParams, 30,000 steps, over FCGS's copy of its scene/gaussian_model.py, gaussian_renderer and
utils/loss_utils.py. 3DGS writes the copies it makes behind its other rows and drops the rows it prunes or has split; a number per row that moves along with them is all a family needs. Written
otherwise, with the same numbers: the pictures wait on the card in 8 bits, SSIM's window is made once, and the statistics of a step are kept without asking the card which rows were seen.

    python -m gsclab.family_tree configs/fcgs/e097.yaml scene=<id> data.model_path=<out>          (through gsclab.launch)
    ... start=<a model's .ply>          the same scene without a copy: a Gaussian at every position of that model from the first step on, all grey, round and alike but for the size that 3DGS gives
                                        its first points (the distance to their neighbours), and the recipe without its cloning, splitting, pruning and resetting of opacities. Whatever two
                                        near Gaussians have in common afterwards, neither has it from the other

Writes point_cloud/iteration_30000/point_cloud.ply (3DGS's), family.npz (`Family.table`) and results.json (the test views' quality beside that of DL3DV-GS-960P's own model of the scene)."""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

CLONE, SPLIT = 1, 2


# ---------------------------------------------------------------- families

class Family:
    """The numbers of a growing population. Individuals are numbered in the order of their birth; the first `count` are the points of the scene's sparse cloud. A clone leaves the one it is copied
    from alive, under its old number; a split ends it and puts its copies in its place."""

    def __init__(self, count: int, device="cpu"):
        self.who = torch.arange(count, device=device)                    # the living ones, row by row
        self.parent, self.birth, self.kind = [np.full(count, -1, np.int64)], [np.zeros(count, np.int32)], [np.zeros(count, np.uint8)]
        self.total = count

    def born(self, parents: torch.Tensor, step: int, kind: int) -> None:
        """New rows behind the others: copies of the individuals `parents`."""
        n = len(parents)
        self.who = torch.cat([self.who, torch.arange(self.total, self.total + n, device=self.who.device)])
        self.parent.append(parents.cpu().numpy().astype(np.int64))
        self.birth.append(np.full(n, step, np.int32))
        self.kind.append(np.full(n, kind, np.uint8))
        self.total += n

    def gone(self, mask: torch.Tensor) -> None:
        self.who = self.who[~mask]

    def table(self) -> dict:
        """who [rows]: the number of each living one; parent, birth, kind [individuals], parent -1 for a point of the sparse cloud."""
        return {"who": self.who.cpu().numpy(), "parent": np.concatenate(self.parent), "birth": np.concatenate(self.birth), "kind": np.concatenate(self.kind)}


def roots(parent: np.ndarray) -> np.ndarray:
    """The point of the sparse cloud that each individual descends from."""
    up = np.where(parent < 0, np.arange(len(parent)), parent)
    while True:
        further = up[up]
        if np.array_equal(further, up):
            return up
        up = further


def parted(parent: np.ndarray, birth: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The step since which the lines of the individuals a and b (arrays of one shape) are two: -1 if they never were one (they descend from different points), and for an individual and itself the
    largest number of its type (they never parted). Back in time: of two different individuals the later born, which has the larger number, gives way to the one it was copied from, until both are
    the same one; the lines parted when the last one that gave way was born."""
    a, b, shape = np.asarray(a).ravel().copy(), np.asarray(b).ravel().copy(), np.shape(a)
    out = np.full(len(a), np.iinfo(np.int64).max, np.int64)
    left = np.flatnonzero(a != b)
    while len(left):
        later, other = np.maximum(a[left], b[left]), np.minimum(a[left], b[left])
        up = parent[later]
        out[left] = np.where(up < 0, -1, birth[later])
        a[left], b[left] = up, other
        left = left[(up >= 0) & (up != other)]
    return out.reshape(shape)


# ---------------------------------------------------------------- 3DGS's model, watched

def watched():
    """FCGS's copy of 3DGS's GaussianModel, whose rows' family is kept beside them (`family`; `step`: the training's)."""
    from scene.gaussian_model import GaussianModel

    class Watched(GaussianModel):
        family, step, coming = None, 0, None

        def chosen(self, grads: torch.Tensor, threshold: float, extent: float, large: bool) -> torch.Tensor:
            """The rows that 3DGS splits (`large`) or clones, by its own conditions."""
            size = self.get_scaling.max(dim=1).values
            if not large:
                return (torch.norm(grads, dim=-1) >= threshold) & (size <= self.percent_dense * extent)
            padded = torch.zeros(len(size), device=size.device)
            padded[: len(grads)] = grads.squeeze()
            return (padded >= threshold) & (size > self.percent_dense * extent)

        def densify_and_clone(self, grads, grad_threshold, scene_extent):
            self.coming = self.family.who[self.chosen(grads, grad_threshold, scene_extent, False)], CLONE
            super().densify_and_clone(grads, grad_threshold, scene_extent)

        def densify_and_split(self, grads, grad_threshold, scene_extent, N=2):
            self.coming = self.family.who[self.chosen(grads, grad_threshold, scene_extent, True)].repeat(N), SPLIT
            super().densify_and_split(grads, grad_threshold, scene_extent, N)

        def densification_postfix(self, new_xyz, *others):
            super().densification_postfix(new_xyz, *others)
            parents, kind = self.coming
            assert len(parents) == len(new_xyz), (len(parents), len(new_xyz))
            self.family.born(parents, self.step, kind)
            self.coming = None

        def prune_points(self, mask):
            super().prune_points(mask)
            self.family.gone(mask)
            assert len(self.family.who) == len(self._xyz), (len(self.family.who), len(self._xyz))

        def seen(self, points: torch.Tensor, radii: torch.Tensor) -> None:
            """3DGS's two lines after a step (the largest radius on the screen, add_densification_stats) for the rows with a radius above 0, the others left alone by a product instead of an index."""
            there = radii > 0
            self.max_radii2D = torch.where(there, torch.maximum(self.max_radii2D, radii.to(self.max_radii2D.dtype)), self.max_radii2D)
            self.xyz_gradient_accum += torch.where(there[:, None], torch.norm(points.grad[:, :2], dim=-1, keepdim=True), 0.0)
            self.denom += there[:, None]

    return Watched


# ---------------------------------------------------------------- the training

def camera(view) -> SimpleNamespace:
    """What 3DGS's render asks of a camera."""
    from . import fcgs_render as fr

    wv, full, centre = fr.matrices(view)
    return SimpleNamespace(FoVx=view.fovx, FoVy=view.fovy, image_height=view.height, image_width=view.width, world_view_transform=wv, full_proj_transform=full, camera_center=centre)


def picture(view) -> torch.Tensor:
    """[3, H, W] in 8 bits, on the card."""
    from PIL import Image

    with Image.open(view.path) as im:
        a = np.asarray(im.convert("RGB"))
    assert a.shape[:2] == (view.height, view.width), f"{view.path}: size {a.shape[:2]}"
    return torch.from_numpy(a.copy()).cuda().permute(2, 0, 1).contiguous()


def recipe():
    """The defaults of 3DGS's OptimizationParams."""
    from arguments import OptimizationParams

    return OptimizationParams(argparse.ArgumentParser())


def positions_of(ply: Path) -> np.ndarray:
    """[N, 3] fp32: where a model's Gaussians are."""
    from plyfile import PlyData

    v = PlyData.read(str(ply)).elements[0].data
    return np.stack([np.asarray(v[c], dtype=np.float32) for c in "xyz"], 1)


def grown(folder: Path, seed: int, steps: int | None, log, start: str | None = None) -> tuple:
    """(the trained model, its recipe) of the scene in `folder` ({images, sparse/0}); log(record) every 1,000 steps. `steps`: fewer than the recipe's, for a trial. `start`: a model whose
    positions are taken in the place of the scene's sparse cloud, and no Gaussian is ever copied or dropped."""
    from gaussian_renderer import render
    from scene.colmap_loader import read_points3D_binary
    from scene.dataset_readers import getNerfppNorm
    from utils.graphics_utils import BasicPointCloud
    from utils.loss_utils import _ssim, create_window, l1_loss

    from . import fcgs_render as fr

    random.seed(seed)                                                    # (3DGS's safe_state)
    np.random.seed(seed)
    torch.manual_seed(seed)
    opt = recipe()
    vs = fr.views(folder, "train")
    random.shuffle(vs)
    pictures, cameras = [picture(v) for v in vs], [camera(v) for v in vs]
    extent = getNerfppNorm([SimpleNamespace(R=v.R, T=v.T) for v in vs])["radius"]
    if start:
        points = positions_of(Path(start))
        colours = np.full_like(points, 127.5)
    else:
        points, colours, _ = read_points3D_binary(str(folder / "sparse" / "0" / "points3D.bin"))
        points = points.astype(np.float32)                               # (3DGS reads them back from a .ply in fp32)
    model = watched()(3)
    model.create_from_pcd(BasicPointCloud(points=points, colors=colours / 255.0, normals=np.zeros_like(points)), extent)
    model.training_setup(opt)
    model.family = Family(len(points), "cuda")
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    background, window = torch.zeros(3, device="cuda"), create_window(11, 3).cuda()
    stack, t0, since = [], time.time(), torch.zeros((), device="cuda")
    for step in range(1, (steps or opt.iterations) + 1):
        model.step = step
        model.update_learning_rate(step)
        if step % 1000 == 0:
            model.oneupSHdegree()
        if not stack:
            stack = list(range(len(vs)))
        k = stack.pop(random.randint(0, len(stack) - 1))
        shown = render(cameras[k], model, pipe, background)
        image, wanted = shown["render"], pictures[k].float() / 255.0
        loss = (1.0 - opt.lambda_dssim) * l1_loss(image, wanted) + opt.lambda_dssim * (1.0 - _ssim(image, wanted, window, 11, 3))
        loss.backward()
        with torch.no_grad():
            since += loss.detach()
            if step < opt.densify_until_iter and not start:
                model.seen(shown["viewspace_points"], shown["radii"])
                if step > opt.densify_from_iter and step % opt.densification_interval == 0:
                    model.densify_and_prune(opt.densify_grad_threshold, 0.005, extent, 20 if step > opt.opacity_reset_interval else None)
                if step % opt.opacity_reset_interval == 0:
                    model.reset_opacity()
            if step < opt.iterations:
                model.optimizer.step()
                model.optimizer.zero_grad(set_to_none=True)
            if step % 1000 == 0:
                log({"iteration": step, "loss": since.item() / 1000, "gaussians": len(model._xyz), "born": model.family.total, "seconds": round(time.time() - t0),
                     "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)})
                since.zero_()
    return model, opt


# ---------------------------------------------------------------- one scene

def released(sid: str) -> Path:
    """DL3DV-GS-960P's own model of the scene."""
    found = sorted(Path("/datasets/DL3DV-GS-960P/3DGS").glob(f"*/{sid}*/point_cloud/iteration_30000/point_cloud.ply"))
    assert len(found) == 1, (sid, found)
    return found[0]


@torch.no_grad()
def drawn(ply: Path, vs: list) -> dict:
    """The quality of a model at the views, and how many Gaussians it has."""
    from . import fcgs_bridge as fb
    from . import fcgs_render as fr

    xyz, fea = fb.read_gaussians(ply)
    q = fr.quality(xyz, fea, vs, with_lpips=False)
    return {"gaussians": len(xyz), "views": q["views"], "psnr": q["psnr"], "ssim": q["ssim"]}


def fcgs_alone() -> None:
    """FCGS's folders (utils, scene, gaussian_renderer, arguments) on the path without COSA-GS's: gsclab.launch runs a job in COSA-GS's folder, whose `utils` is a package and would be taken
    before FCGS's, a folder without an __init__.py."""
    from . import fcgs_bridge as fb
    from .paths import COSA_ROOT

    sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != COSA_ROOT.resolve()]
    taken = [m for m in sys.modules if m.split(".")[0] in ("utils", "scene", "gaussian_renderer", "arguments")]
    assert not taken, taken
    fb.fcgs()


def run(cfg: dict) -> dict:
    from . import dl3dv_imgs as di
    from . import fcgs_render as fr
    from . import main_memory

    fcgs_alone()
    own, out = released(str(cfg["scene"])), Path(cfg["data.model_path"])
    sid, subset = own.parents[2].name, own.parents[3].name
    folder = di.scene_dir(subset, sid)
    assert di.complete(subset, sid), folder
    out.mkdir(parents=True, exist_ok=True)
    main_memory.wait_for(float(cfg.get("ram_gb", 3.0)), f"the training of {sid[:12]}")
    with (out / "metrics.jsonl").open("a") as f:
        def log(record: dict) -> None:
            f.write(json.dumps(record) + "\n")
            f.flush()
            print(f"[family] {sid[:12]} {json.dumps(record)}", flush=True)

        t0 = time.time()
        model, opt = grown(folder, int(cfg.get("seed", 0)), cfg.get("steps"), log, cfg.get("start"))
        seconds = time.time() - t0
        ply = out / "point_cloud" / "iteration_30000" / "point_cloud.ply"
        model.save_ply(str(ply))
        table = model.family.table()
        assert len(table["who"]) == len(model._xyz) and table["who"].max() < len(table["parent"])
        np.savez_compressed(out / "family.npz", **table)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30
        del model
        torch.cuda.empty_cache()
        test = fr.views(folder, "test")
        here, theirs = drawn(ply, test), drawn(own, test)
        living = roots(table["parent"])[table["who"]]
        result = {"scene": sid, "subset": subset, "start": cfg.get("start"), "steps": int(cfg.get("steps") or opt.iterations), "seconds": round(seconds), "peak_gib": round(peak, 3), "points": int((table["parent"] < 0).sum()),
                  "born": len(table["parent"]), "families": len(np.unique(living)), "clones": int((table["kind"][table["who"]] == CLONE).sum()),
                  "splits": int((table["kind"][table["who"]] == SPLIT).sum()), "here": here, "released": theirs}
        log({"iteration": result["steps"], "test_psnr": here["psnr"], "test_ssim": here["ssim"], "test_gaussians": here["gaussians"], "test_psnr_minus_released": here["psnr"] - theirs["psnr"],
             "test_gaussians_ratio": here["gaussians"] / theirs["gaussians"]})
    (out / "results.json").write_text(json.dumps({"family": result}, indent=1) + "\n")
    (out / "per_view.json").write_text(json.dumps({"family": {}}))      # (gsclab.launch reads both)
    return result


def main(argv=None) -> int:
    from .fcgs_train import load_config

    argv = sys.argv[1:] if argv is None else argv
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    r = run(load_config(argv[0], argv[1:]))
    assert math.isfinite(r["here"]["psnr"])
    print(f"[family] {r['scene'][:12]}: {r['here']['gaussians']} Gaussians of {r['families']} families ({r['born']} were born of {r['points']} points), PSNR {r['here']['psnr']:.3f}; the released model "
          f"{r['released']['gaussians']} and {r['released']['psnr']:.3f}; {r['seconds']} s, peak {r['peak_gib']} GiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
