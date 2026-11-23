"""Learn a render MLP set shared by several scenes: Scaffold-GS 15K on all of them at once (form 3, E035).

    python -m gsclab.models.scaffold_shared_pretrain <scaffold config> [dotlist overrides] \
        "pretrain.scenes=[/datasets/DL3DV/<hash>, ...]" pretrain.hidden=32 data.model_path=<out>
    GSCLAB_GPU_FRACTION=0.25 ...                         # caps the process's GPU memory (beside other jobs)

Every scene is an official Scaffold-GS 15K run (its own anchors, densification, optimiser and learning-rate
schedule at its own iteration), except that the three render MLPs are one set shared by all of them, trained by
one Adam optimiser with the official MLP learning-rate schedule. The scenes take turns, one iteration each
(scene k at global iteration t: k = (t - 1) mod K, local iteration (t - 1) // K + 1), so each sees 15K iterations
and the shared set sees 15K x K updates, each from one view of one scene.

With `pretrain.film: true` each scene also learns its own FiLM of the set (gsclab.models.film_render: gamma and
beta per hidden unit, in the scene's MLP groups and schedules), so the set is learnt as one that scenes correct
(E042's form); only the set is saved, each scene's FiLM is described in the meta.

Output (data.model_path): shared_mlp.pt (gsclab.models.shared_render), results.json (the mean over the scenes of
the test PSNR / SSIM / LPIPS of their final state, and each scene's), per_view.json (views as <scene>/<view>),
metrics.jsonl (training loss every 500 global iterations; every scene's test metrics at the end). Only the MLPs
are kept; the scenes' anchors are not saved. Images stay on the CPU (data.data_device: cpu by default here), the
training views as uint8 (the sources are 8-bit, so exactly).
"""
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import lpips
import numpy as np
import torch

import scaffold.config as scaffold_config
from scaffold.model import GaussianModel
from scaffold.renderer import prefilter_voxel, render
from scaffold.scene import Scene
from scaffold.train import evaluate
from utils.loss_utils import l1_loss, ssim
from utils.simple_config import SimpleConfig

from . import film_render, shared_render

FRACTION_ENV = "GSCLAB_GPU_FRACTION"
LOG_EVERY = 500
MLP_GROUPS = ("mlp_opacity", "mlp_cov", "mlp_color")


@dataclass
class PretrainConfig(SimpleConfig):
    scenes: list[str] = field(default_factory=list)     # COLMAP scene folders (images/, sparse/0)
    hidden: int = 32                                    # the shared MLPs' hidden width (official: 32)
    init_seed: int = 0                                  # the shared MLPs' initialisation
    film: bool = False                                  # each scene also learns its own FiLM of the set (E042's form)


@dataclass
class ExperimentConfig(scaffold_config.ExperimentConfig):
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.data.data_device = "cpu"            # the scaffold configs say cuda; K scenes' images would not fit
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    assert cfg.pretrain.scenes, "pretrain.scenes is empty"
    assert cfg.model.appearance_dim == 0 and not cfg.model.use_feat_bank, "per-camera parts are not shared"
    return cfg


def new_model(cfg) -> GaussianModel:
    m = cfg.model
    return GaussianModel(m.anchor_feat_channels, m.n_offsets, m.physical_voxel_size, m.anchor_grid_size,
                         m.grow_physical_size_factors, m.grow_grid_size_factors, m.grow_threshold_factors,
                         m.use_feat_bank, m.appearance_dim, m.point_ratio, m.add_opacity_dist, m.add_cov_dist,
                         m.add_color_dist)


class Member:
    """One scene of the pretraining: its model (sharing the MLPs), cameras and camera stack."""

    def __init__(self, cfg, source: str, mlps: dict, output: Path):
        self.name = Path(source).name
        data = SimpleNamespace(source_path=source, model_path=str(output / "scenes" / self.name[:16]),
                               images=cfg.data.images, resolution=cfg.data.resolution,
                               data_device=cfg.data.data_device, eval=cfg.data.eval, lod=cfg.data.lod,
                               white_background=cfg.data.white_background)
        self.model = new_model(cfg)
        self.scene = Scene(data, self.model, save_metadata=False)
        shared_render.install(self.model, mlps, freeze=False)
        if cfg.pretrain.film:
            film_render.wrap(self.model)                 # this scene's FiLM around the shared set
        self.model.training_setup(cfg.train)
        groups = self.model.optimizer.param_groups
        if cfg.pretrain.film:     # the scene's MLP groups (and schedules) train its FiLM; the shared optimiser the set
            for group in groups:
                if group["name"] in MLP_GROUPS:
                    module = getattr(self.model, group["name"])
                    group["params"] = [module.gamma, module.beta]
        else:
            self.model.optimizer.param_groups = [g for g in groups if g["name"] not in MLP_GROUPS]
            assert len(self.model.optimizer.param_groups) == len(groups) - len(MLP_GROUPS)
        self.model.train()
        self.cameras, self.stack = self.scene.getTrainCameras(), []
        for camera in self.cameras:            # 8-bit sources: uint8 holds them exactly, in a quarter of the memory
            camera.original_image = (camera.original_image * 255).round().to(torch.uint8)

    def camera(self):
        if not self.stack:
            self.stack = self.cameras.copy()
        return self.stack.pop(random.randrange(len(self.stack)))


def shared_optimiser(cfg, mlps: dict, schedules) -> tuple[torch.optim.Adam, callable]:
    t = cfg.train
    groups = [{"params": list(mlps["opacity"].parameters()), "lr": t.mlp_opacity_lr_init, "name": "mlp_opacity"},
              {"params": list(mlps["cov"].parameters()), "lr": t.mlp_cov_lr_init, "name": "mlp_cov"},
              {"params": list(mlps["color"].parameters()), "lr": t.mlp_color_lr_init, "name": "mlp_color"}]
    optimiser = torch.optim.Adam(groups, lr=0.0, betas=(0.9, 0.999), eps=1.0e-15)

    def update(local_iteration: int):
        for group in optimiser.param_groups:
            group["lr"] = schedules[group["name"]](local_iteration)
    return optimiser, update


def step(cfg, member: Member, local: int, pipe, background, shared, update_shared) -> float:
    """One official Scaffold-GS iteration of one scene (scaffold.train's loop body), the shared MLPs stepped too."""
    model = member.model
    model.update_learning_rate(local)
    update_shared(local)
    camera = member.camera()
    visible = prefilter_voxel(camera, model, pipe, background)
    collect_stats = cfg.train.start_stat < local < cfg.train.update_until
    result = render(camera, model, pipe, background, visible_mask=visible, retain_grad=collect_stats)
    image = result["render"]
    target = camera.original_image.to(image.device).float() / 255
    loss = ((1.0 - cfg.train.lambda_dssim) * l1_loss(image, target)
            + cfg.train.lambda_dssim * (1.0 - ssim(image, target))
            + cfg.train.scaling_regularization * result["scaling"].prod(1).mean())
    loss.backward()
    with torch.no_grad():
        if collect_stats:
            model.training_statis(result["viewspace_points"], result["neural_opacity"],
                                  result["visibility_filter"], result["selection_mask"], visible)
            if local > cfg.train.update_from and local % cfg.train.update_interval == 0:
                model.adjust_anchor(check_interval=cfg.train.update_interval,
                                    success_threshold=cfg.train.success_threshold,
                                    grad_threshold=cfg.train.densify_grad_threshold,
                                    min_opacity=cfg.train.min_opacity)
        elif local == cfg.train.update_until:
            del model.opacity_accum, model.offset_gradient_accum, model.offset_denom, model.anchor_demon
            torch.cuda.empty_cache()
        if local < cfg.train.iterations:
            model.optimizer.step()
            model.optimizer.zero_grad(set_to_none=True)
            shared.step()
        shared.zero_grad(set_to_none=True)
    return float(loss)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get(FRACTION_ENV)
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = load_config(argv[0], argv[1:])
    output = Path(cfg.data.model_path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    torch.cuda.manual_seed_all(cfg.train.seed)

    probe = new_model(cfg)                                # only for the MLPs' input widths
    spec = shared_render.spec_of(probe)
    del probe
    mlps = {name: m.cuda() for name, m in
            shared_render.build(spec, cfg.pretrain.hidden, seed=cfg.pretrain.init_seed).items()}
    members = [Member(cfg, source, mlps, output) for source in cfg.pretrain.scenes]
    first = members[0].model
    schedules = {"mlp_opacity": first.mlp_opacity_scheduler_args, "mlp_cov": first.mlp_cov_scheduler_args,
                 "mlp_color": first.mlp_color_scheduler_args}
    shared, update_shared = shared_optimiser(cfg, mlps, schedules)
    pipe = SimpleNamespace(debug=False, compute_cov3D_python=False)
    background = torch.tensor([1.0, 1.0, 1.0] if cfg.data.white_background else [0.0, 0.0, 0.0], device="cuda")
    metrics = (output / "metrics.jsonl").open("a", encoding="utf-8")
    k, total = len(members), cfg.train.iterations * len(members)
    print(f"[scaffold_shared_pretrain] {k} scenes, hidden {cfg.pretrain.hidden}, {total} global iterations", flush=True)
    start, ema = time.perf_counter(), 0.0
    for t in range(1, total + 1):
        member, local = members[(t - 1) % k], (t - 1) // k + 1
        ema = 0.4 * step(cfg, member, local, pipe, background, shared, update_shared) + 0.6 * ema
        if t % LOG_EVERY == 0:
            metrics.write(json.dumps({"iteration": t, "loss_ema": ema, "local_iteration": local,
                                      "anchors": sum(m.model.get_anchor.shape[0] for m in members)}) + "\n")
            metrics.flush()
            print(f"[{t}/{total}] loss {ema:.5f} anchors " + " ".join(str(m.model.get_anchor.shape[0]) for m in members),
                  flush=True)
    train_seconds = time.perf_counter() - start

    lpips_model = lpips.LPIPS(net="vgg").cuda().eval()
    per_scene, per_view = {}, {}
    for member in members:
        torch.cuda.empty_cache()
        values, views = evaluate(member.scene.getTestCameras(), member.model, pipe, background, lpips_model)
        per_scene[member.name] = {**values, "anchors": int(member.model.get_anchor.shape[0])}
        if cfg.pretrain.film:
            per_scene[member.name]["film_stats"] = film_render.stats(member.model)
        per_view.update({f"{member.name[:16]}/{view}": v for view, v in views.items()})
        metrics.write(json.dumps({"iteration": total, "scene": member.name, **values}) + "\n")
        metrics.flush()
        print(f"[scaffold_shared_pretrain] {member.name[:16]}: test PSNR {values['test_psnr']:.3f}", flush=True)
    metrics.close()

    shared_render.save(output / "shared_mlp.pt", mlps, spec,
                       meta={"scenes": cfg.pretrain.scenes, "hidden": cfg.pretrain.hidden, "film": cfg.pretrain.film,
                             "iterations_per_scene": cfg.train.iterations, "train_seconds": train_seconds,
                             "per_scene": per_scene})
    mean = {key: float(np.mean([s[name] for s in per_scene.values()]))
            for key, name in (("PSNR", "test_psnr"), ("SSIM", "test_ssim"), ("LPIPS", "test_lpips"))}
    key = f"ours_{cfg.train.iterations}"
    (output / "results.json").write_text(json.dumps({key: {**mean, "scenes": k, "train_seconds": train_seconds,
                                                          "per_scene": per_scene}}, indent=2))
    (output / "per_view.json").write_text(json.dumps({key: per_view}, indent=2))
    print(f"[scaffold_shared_pretrain] saved {output / 'shared_mlp.pt'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
