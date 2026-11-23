"""Learn a shared prior (E041, stage C): COSA's float codec on several scenes at once, one prior for all of them.

    python -m gsclab.models.cosa_prior_pretrain <codec config> [dotlist overrides] model.orbit_linear=true \
        model.dict_entries=128 model.dict_dim=32 model.dict_hidden=64 model.physical_voxel_size=0.0 \
        "pretrain.sources=[<COLMAP folder>, ...]" "pretrain.scaffolds=[<.../point_cloud/iteration_15000>, ...]" \
        "pretrain.lambdas=[0.002, ...]" data.model_path=<out>
    GSCLAB_GPU_FRACTION=0.35 ...                         # caps the process's GPU memory (beside other jobs)

Every scene is an official float-codec run (gsclab.models.cosa_shared_prior's model, from its own Scaffold-GS 15K, at
its own lambda: its anchors' attributes, coordinate encoder, scale heads' last layers, Orbit-L gauge, render MLPs,
coding scales, optimiser and schedule), except that the shared prior (gsclab.models.shared_prior: COSA's prior after
the coordinate encoder, and the dictionary) is one set of parameters used by all of them. The scenes take turns,
one iteration each (scene k at global iteration t: k = (t - 1) mod K, local iteration (t - 1) // K + 1), each running
scaffold_codec.train's loop body (offset-mask pruning, rate warm-ups, learning rates, clipping). After each scene's
step the shared prior takes one Adam step on that scene's gradient, at the codec group's learning rate of that
iteration (the same for every scene) and clipped together with the scene's codec parameters, as COSA clips its codec
group. So every scene sees the official schedule and the prior sees K x iterations updates.

Output (data.model_path):
- shared_prior.pt (gsclab.models.shared_prior), written at the end;
- scenes/<name>/: checkpoints/final.pt, scene.bin (the scene coded with the shared prior, which is not sent),
  results.json, per_view.json, config.yaml (with model.shared_prior set, so gsclab's ledger and decode checks
  rebuild the scene's decoder), launch.json (the module);
- results.json (the mean test metrics and each scene's metrics and bytes), per_view.json (views as
  <scene>/<view>), metrics.jsonl (every scene's losses and predicted rates every log_interval, in one line, with the
  peak GPU memory and the peak resident memory so far).
Views are kept on the CPU as uint8 (8-bit sources: uint8 holds COSA's float32 k / 255 exactly, in a quarter of the
memory). A scene's test views are turned back into COSA's float32 on the CPU, bit for bit, only while it is evaluated.
A training view is turned into float32 on the GPU at its step, where PyTorch divides by a scalar as a product with its
reciprocal: for 126 of the 256 values the target is one ulp off COSA's (as in E041's and E045's pretrainings; kept, so
that every pretraining learns alike). Once a scene is loaded, the C heap's freed pages (its views' float32 copies) go
back to the system.
"""
import copy
import ctypes
import gc
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import lpips
import torch

from scaffold.scene import Scene
from scaffold_codec.renderer import prefilter_voxel, render
from scaffold_codec.train import BITS_PER_MB, evaluate, rate_weight, set_seed
from utils.loss_utils import l1_loss, ssim
from utils.simple_config import SimpleConfig

from . import cosa_shared_prior, shared_prior

FRACTION_ENV = "GSCLAB_GPU_FRACTION"
MODULE = "gsclab.models.cosa_shared_prior"


@dataclass
class PretrainConfig(SimpleConfig):
    sources: list[str] = field(default_factory=list)      # COLMAP scene folders
    scaffolds: list[str] = field(default_factory=list)    # their Scaffold-GS 15K (point_cloud/iteration_15000)
    lambdas: list[float] = field(default_factory=list)    # each scene's rate weight


@dataclass
class ExperimentConfig(cosa_shared_prior.ExperimentConfig):
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)


def load_config(path, overrides=()):
    cfg = ExperimentConfig()
    cfg.merge_with_yaml(path)
    cfg.merge_with_dotlist(overrides)
    cfg.check()
    cosa_shared_prior.check(cfg)
    p = cfg.pretrain
    assert p.sources and len(p.sources) == len(p.scaffolds) == len(p.lambdas), "one scaffold and lambda per scene"
    assert not cfg.model.shared_prior, "the pretraining learns the prior; model.shared_prior must be empty"
    assert not (cfg.model.orbit_rotation or cfg.model.orbit_channel_steps or cfg.model.orbit_klt), \
        "a shared prior takes Orbit-L (or no gauge)"
    return cfg


class SceneOptimiserWithoutShared:
    """Mixed into a scene's model: its optimiser leaves out the shared part (stepped once, by the shared optimiser)."""

    shared_ids: frozenset = frozenset()

    def training_setup(self, train_cfg):
        super().training_setup(train_cfg)
        if self.shared_ids:
            for group in self.optimizer.param_groups:
                group["params"] = [p for p in group["params"] if id(p) not in self.shared_ids]
            self.codec_parameters = [p for p in self.codec_parameters if id(p) not in self.shared_ids]


class PretrainModel(SceneOptimiserWithoutShared, cosa_shared_prior.CompressedGaussianModel):
    """The scene's model; its optimiser leaves out the shared prior (stepped once, by the shared optimiser)."""


CompressedGaussianModel, ModelConfig = PretrainModel, cosa_shared_prior.ModelConfig     # the variant protocol


def scene_name(source: str) -> str:
    return Path(source).name[:16]


def to_uint8(cameras):
    """8-bit sources: COSA's views are float32 k / 255, which uint8 holds exactly in a quarter of the memory (a view
    that is not, e.g. one masked by an alpha channel, raises instead of being rounded)."""
    for camera in cameras:
        image = camera.original_image
        values = (image * 255).round().to(torch.uint8)
        if not torch.equal(values.float() / 255, image):
            raise ValueError(f"{getattr(camera, 'image_name', '?')}: not an 8-bit view (k / 255)")
        camera.original_image = values


def to_float(cameras):
    """The views back as COSA's loader makes them (float32 k / 255.0), bit for bit on the CPU (the codec configs'
    data.data_device; on the GPU a scalar divisor would be applied as its reciprocal)."""
    for camera in cameras:
        camera.original_image = camera.original_image.float() / 255


def peak_rss_gib() -> float | None:
    """The process's peak resident memory so far (VmHWM), in GiB; None where /proc has no such line."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024 ** 2
    except OSError:
        pass
    return None


def release_heap():
    """Give the C heap's freed pages back to the system (glibc keeps the freed float32 views otherwise)."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class Member:
    """One scene of the pretraining: its config, model, cameras, camera stack and pruning plan."""

    def __init__(self, cfg, k: int, output: Path, model_class=None):
        p = cfg.pretrain
        self.cfg = copy.deepcopy(cfg)
        self.cfg.data.source_path, self.cfg.data.scaffold_model = p.sources[k], p.scaffolds[k]
        self.cfg.train.lambda_rate = float(p.lambdas[k])
        self.name = scene_name(p.sources[k])
        self.output = output / "scenes" / self.name
        self.output.mkdir(parents=True, exist_ok=True)
        self.cfg.data.model_path = str(self.output)
        self.model = (model_class or PretrainModel)(self.cfg.model).cuda()
        self.scene = Scene(SimpleNamespace(**vars(self.cfg.data)), self.model, shuffle=False, initialize_model=False)
        self.model.distance_scale = self.scene.cameras_extent
        self.model.load_scaffold_model(self.cfg.data.scaffold_model)
        self.cameras, self.stack = self.scene.getTrainCameras(), []
        self.test_cameras = self.scene.getTestCameras()
        to_uint8(self.cameras)
        to_uint8(self.test_cameras)            # back to float32 while the scene is evaluated (finish)
        release_heap()
        t = self.cfg.train
        modes = t.preserve_optimizer_after_mask_pruning
        modes = modes * len(t.offset_mask_prune_iterations) if len(modes) == 1 else modes
        assert len(modes) == len(t.offset_mask_prune_iterations)
        self.prune = dict(zip(t.offset_mask_prune_iterations, modes))
        self.final_prune = t.offset_mask_prune_iterations[-1]
        self.ema = torch.zeros((), device="cuda")

    def camera(self):
        if not self.stack:
            self.stack = self.cameras.copy()
        return self.stack.pop(random.randrange(len(self.stack)))


def shared_optimiser(cfg, parameters) -> torch.optim.Adam:
    t = cfg.train
    return torch.optim.Adam([{"params": parameters, "lr": 0.0, "betas": (t.adam_beta1, t.codec_network_beta2),
                              "eps": t.codec_network_eps, "name": "codec"}],
                            lr=0.0, betas=(t.adam_beta1, t.adam_beta2), eps=1.0e-15)


def step(member: Member, local: int, shared, optimiser, pipe, background, log: bool) -> dict | None:
    """One iteration of one scene: scaffold_codec.train's loop body, and the shared prior's step on its gradient."""
    cfg, model, t = member.cfg, member.model, member.cfg.train
    if local in member.prune:
        stats = model.apply_offset_mask(finalize=local == member.final_prune, preserve_optimizer=member.prune[local])
        if member.prune[local] == 0:
            model.training_setup(t)
        (member.output / f"offset_mask_pruning_{local}.json").write_text(json.dumps(stats, indent=2))
    rd = max(local - t.rd_start_iteration, 0)
    model.update_learning_rate(local, rd)
    codec_lr = next(g["lr"] for g in model.optimizer.param_groups if g["name"] == "codec")
    for group in optimiser.param_groups:
        group["lr"] = codec_lr
    camera = member.camera()

    summary, quantization = model(rd)
    geom_attr_bits = summary.offset_bits + summary.position_scaling_bits + summary.gaussian_scaling_bits
    rate = (rate_weight(t.lambda_rate, rd, t.anchor_latent_rate_warmup_steps) * summary.anchor_latent_bits
            + rate_weight(t.lambda_rate, rd, t.geom_attr_rate_warmup_steps) * geom_attr_bits
            + rate_weight(t.lambda_rate, rd, t.feat_rate_warmup_steps) * summary.feat_bits) / BITS_PER_MB
    rate.backward()
    bits = None
    if log:
        with torch.no_grad():
            bits = {k: float(getattr(summary, f"{k}_bits")) for k in
                    ("anchor_latent", "offset", "position_scaling", "gaussian_scaling", "feat")}
    del summary, geom_attr_bits

    attrs = model.training_attrs(rd, quantization)
    del quantization
    visible = prefilter_voxel(camera, model, pipe, background, attrs)
    result = render(camera, model, pipe, background, attrs=attrs, visible_mask=visible)
    prediction = result["render"]
    target = camera.original_image.to(prediction.device).float() / 255    # on the GPU: within one ulp of k / 255.0
    l1 = l1_loss(prediction, target)
    dssim = 1.0 - ssim(prediction, target)
    scaling = result["scaling"]
    scaling_reg = scaling.prod(1).mean() if scaling.shape[0] else prediction.new_zeros(())
    distortion = (1.0 - t.lambda_dssim) * l1 + t.lambda_dssim * dssim + t.scaling_regularization * scaling_reg
    distortion.backward()
    del attrs, visible, result, prediction, target, scaling

    torch.nn.utils.clip_grad_norm_(
        (model.log_feat_coding_scale, model.log_offset_coding_scale, model.log_position_scaling_coding_scale,
         model.log_gaussian_scaling_coding_scale, model.log_anchor_latent_coding_scale),
        t.coding_scale_grad_clip or float("inf"), error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_([*model.codec_parameters, *shared], t.codec_grad_clip, error_if_nonfinite=True)
    model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)
    optimiser.step()
    optimiser.zero_grad(set_to_none=True)

    loss = distortion.detach() + rate.detach()
    member.ema = 0.4 * loss + 0.6 * member.ema
    if not log:
        return None
    return {"rd_iteration": rd, "loss": float(loss), "ema_loss": float(member.ema),
            "distortion_loss": float(distortion), "rate_loss": float(rate),
            "pred_MB": {k: v / BITS_PER_MB for k, v in bits.items()}, "codec_lr": codec_lr,
            "anchors": int(model.anchor.shape[0])}


def finish(member: Member, digest: str, prior_path: Path, pipe, background, lpips_model, iterations: int,
           experiment_class=None, module: str = MODULE) -> dict:
    """The scene coded with the shared prior (not sent) and evaluated as scaffold_codec.train does."""
    model = member.model
    model.cfg.shared_prior = str(prior_path)       # the decoder (evaluate builds it from the config) loads the prior
    member.cfg.model.shared_prior = str(prior_path)
    model.mark_shared(digest)
    model.save_checkpoint(member.output / "checkpoints" / "final.pt", iterations)
    to_float(member.test_cameras)
    metrics, per_view, decoded, bitstream = evaluate(model, member.test_cameras, pipe, background, lpips_model)
    to_uint8(member.test_cameras)
    assert decoded.shared_prior_fingerprint == digest
    (member.output / "scene.bin").write_bytes(bitstream)
    decoded.save_ply(member.output / "point_cloud" / "decoded.ply")        # for gsclab.analysis.decode_check
    experiment_class = experiment_class or cosa_shared_prior.ExperimentConfig
    scene_cfg = experiment_class(data=member.cfg.data, model=member.cfg.model, train=member.cfg.train)
    (member.output / "config.yaml").write_text(scene_cfg.to_yaml(), encoding="utf-8")   # a plain codec run's config
    (member.output / "launch.json").write_text(json.dumps({"module": module, "pretrain": True}))
    key = f"ours_{iterations}"
    results = {"PSNR": metrics["test_psnr"], "SSIM": metrics["test_ssim"], "LPIPS": metrics["test_lpips"],
               "L1": metrics["test_l1"], "actual_total_bytes": metrics["actual_total_bytes"],
               "actual_total_MB": metrics["actual_total_MB"], "anchors": metrics["anchors"],
               "lambda_rate": member.cfg.train.lambda_rate}
    (member.output / "results.json").write_text(json.dumps({key: results}, indent=2))
    (member.output / "per_view.json").write_text(json.dumps({key: per_view}, indent=2))
    del decoded, bitstream
    torch.cuda.empty_cache()
    return results


def main(argv=None, config_loader=None, model_class=None, experiment_class=None, module: str = MODULE):
    """The pretraining of a shared part. The defaults learn E041's shared prior (gsclab.models.cosa_shared_prior);
    another family of models with the same shared-part protocol (gsclab.models.cosa_geo_pretrain) passes its
    config loader, its scene model (with SceneOptimiserWithoutShared), its experiment config and its module."""
    argv = list(sys.argv[1:] if argv is None else argv)
    fraction = os.environ.get(FRACTION_ENV)
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = (config_loader or load_config)(argv[0], argv[1:])
    output = Path(cfg.data.model_path).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(cfg.to_yaml(), encoding="utf-8")
    set_seed(cfg.train.seed)
    members = [Member(cfg, k, output, model_class) for k in range(len(cfg.pretrain.sources))]
    shared = shared_prior.tie([m.model for m in members])
    ids = frozenset(id(p) for p in shared)
    for member in members:
        member.model.shared_ids = ids
        member.model.training_setup(member.cfg.train)
        member.model.train()
        assert not any(id(p) in ids for g in member.model.optimizer.param_groups for p in g["params"])
    optimiser = shared_optimiser(cfg, shared)
    listing = ", ".join(f"{m.name} lambda {m.cfg.train.lambda_rate:g} ({m.model.anchor.shape[0]} anchors)"
                        for m in members)
    print(f"[pretrain] {len(members)} scenes: {listing}; {sum(p.numel() for p in shared)} shared parameters",
          flush=True)
    set_seed(cfg.train.seed)
    pipe = SimpleNamespace(debug=False)
    background = torch.tensor([1.0, 1.0, 1.0] if cfg.data.white_background else [0.0] * 3, device="cuda")
    metrics_path = output / "metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    iterations = min(cfg.train.stop_iteration or cfg.train.iterations, cfg.train.iterations)
    start = time.perf_counter()
    for local in range(1, iterations + 1):
        log = local == 1 or local % cfg.train.log_interval == 0
        records = {}
        for member in members:
            record = step(member, local, shared, optimiser, pipe, background, log)
            if record is not None:
                records[member.name] = record
        if log:                                   # one line per logged iteration (W&B: train/scenes/<name>/...)
            with metrics_path.open("a") as f:
                f.write(json.dumps({"iteration": local, "seconds": time.perf_counter() - start,
                                    "peak_memory_gib": torch.cuda.max_memory_allocated() / 1024 ** 3,
                                    "peak_rss_gib": peak_rss_gib(), "scenes": records}) + "\n")
            print(f"[pretrain] iteration {local}/{iterations}: "
                  + ", ".join(f"{m.name[:6]} {float(m.ema):.4f}" for m in members)
                  + f" ({time.perf_counter() - start:.0f} s)", flush=True)
    train_seconds = time.perf_counter() - start
    prior_path = output / "shared_prior.pt"
    digest = shared_prior.save(prior_path, members[0].model, meta={
        "scenes": [m.cfg.data.source_path for m in members], "lambdas": [m.cfg.train.lambda_rate for m in members],
        "iterations": iterations, "model": {k: v for k, v in vars(cfg.model).items() if k != "shared_prior"}})
    lpips_model = lpips.LPIPS(net="vgg").cuda().eval()
    per_scene = {m.name: finish(m, digest, prior_path, pipe, background, lpips_model, iterations, experiment_class, module)
                 for m in members}
    key = f"ours_{iterations}"
    views = {f"{m.name}/{view}": values for m in members
             for view, values in json.loads((m.output / "per_view.json").read_text())[key].items()}
    (output / "per_view.json").write_text(json.dumps({key: views}, indent=2))
    keys = ("PSNR", "SSIM", "LPIPS")
    summary = {"scenes": len(members), "train_seconds": train_seconds, "fingerprint": digest,
               **{k: sum(r[k] for r in per_scene.values()) / len(per_scene) for k in keys}, "per_scene": per_scene}
    (output / "results.json").write_text(json.dumps({key: summary}, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
