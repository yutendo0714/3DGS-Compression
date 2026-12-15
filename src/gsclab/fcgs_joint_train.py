"""H-E's trainer (not registered yet; the objective and its exact gradients are gsclab.fcgs_joint's): FCGS's colour
transform, the fea probability model and the fea extra component learnt jointly from one of E069's 80,000-step runs
(same lambda and seed), by distortion of rendered training views + lambda x bits / (N x 56), on E069's 480 training
scenes (their images: gsclab.dl3dv_imgs). The feq and geo streams, the mask and the steps stay as the run has them.

Arms (the start): FMj from FM, FDj from FD, FDrj from FDr, FRj from FR (no extra component).
A step: one scene (the scenes are visited in a sequence fixed by the seed; each visit lasts `steps_per_scene` steps,
each with `views` of the visit's training views and its own sampled rows); loader threads read the next visits'
Gaussians and images in order. Adam with two rates (the transform; the probability model and the extra component),
cosine to 1/100, gradient clipping.
The dev curve (every `dev_every` steps) and the final evaluation: the main symbols' ideal bits
(gsclab.fcgs_train.evaluate, which encodes with the current transform), the rendering quality of the decoded scene on
the test views (gsclab.fcgs_render), and the objective J = D + lambda x bits / (N x 56) per scene.

    python -m gsclab.fcgs_joint_train configs/fcgs/<config>.yaml arm=FDj lam=0.0004 seed=0 data.model_path=...
"""
import json
import math
import os
import random
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from . import dl3dv_imgs as di
from . import fcgs_bridge as fb
from . import fcgs_joint as fj
from . import fcgs_render as fr
from .fcgs_dict import Extra, parameter_counts
from .fcgs_train import ARMS as E069_ARMS
from .fcgs_train import STREAMS, TRAINED, evaluate, load_config, scene_id, splits
from .paths import OUTPUTS

E069 = OUTPUTS / "E069"
ARMS = {"FMj": "FM", "FDj": "FD", "FDrj": "FDr", "FRj": "FR",
        "FM": "FM", "FD": "FD", "FDr": "FDr", "FR": "FR"}       # the plain names: E069's run measured, not trained
FIXED = ("FM", "FD", "FDr", "FR")


def fidelity_weights(cfg: dict) -> dict:
    """The fidelity terms' weights: a dict in the config, or "E079": E079's reading (fixed before its probe),
    from outputs/E079/objective.json."""
    if cfg["fidelity"] != "E079":
        return {k: float(v) for k, v in cfg["fidelity"].items()}
    from .analysis import fcgs_objective as fo
    return fo.reading(fo.analyse(json.loads(fo.DATA.read_text())))["weights"]


def start(cfg: dict):
    """FCGS's released network with the E069 run's trained modules and extra components."""
    base, lam, seed = ARMS[cfg["arm"]], float(cfg["lam"]), int(cfg["seed"])
    model = fb.codec(lam)
    ckpt = torch.load(E069 / f"lmb{lam}" / f"{base}_seed{seed}_80k" / "checkpoint.pt", map_location="cuda",
                      weights_only=False)
    for name in TRAINED:
        getattr(model, name).load_state_dict(ckpt["fcgs"][name])
    extras = {}
    if E069_ARMS[base] is not None:
        for i, s in enumerate(STREAMS):
            e = Extra(s, E069_ARMS[base], ckpt["cfg"]["width"], ckpt["cfg"]["entries"], ckpt["cfg"]["heads"],
                      seed=seed + 17 * i).cuda()
            e.load_state_dict(ckpt["extras"][s])
            extras[s] = e
    return model, extras


def ply_of(subset: str, scene: str) -> Path:
    return di.DATA / "3DGS" / subset / scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"


def visit_plan(scenes: list[tuple[str, str]], visits: int, seed: int, first: str | None = None) -> list[tuple]:
    """(subset, scene, view seed) of every visit, fixed by the seed; with `first` (a scene id prefix, the trial),
    the first visit is that scene."""
    rng = random.Random(seed)
    plan = [(*rng.choice(scenes), rng.randrange(2 ** 31)) for _ in range(visits)]
    if first and plan:
        subset, scene = next(s for s in scenes if s[1].startswith(first))
        plan[0] = (subset, scene, plan[0][2])
    return plan


def load_visit(subset: str, scene: str, view_seed: int, count: int) -> dict:
    """A visit's Gaussians (CPU) and `count` of its training views with their images (CPU)."""
    xyz, fea = fb.read_gaussians_cpu(ply_of(subset, scene))
    train = fr.views(di.scene_dir(subset, scene), "train")
    chosen = random.Random(view_seed).sample(train, min(count, len(train)))
    return {"scene": scene, "xyz": xyz, "fea": fea, "views": chosen,
            "images": [fr.image(v, "cpu") for v in chosen]}


def scene_parts(model, xyz: torch.Tensor, fea: torch.Tensor, gpu_limit: int) -> list[dict]:
    """The scene's fixed parts (gsclab.fcgs_joint.fixed_part, computed on the GPU), kept on the GPU when the scene
    has at most `gpu_limit` Gaussians, else on the CPU (each pass then moves what it needs: E069's largest training
    scene has 9,992,906 Gaussians)."""
    keep = xyz.shape[0] <= gpu_limit
    out = []
    for s in range(math.ceil(xyz.shape[0] / fb.STEP)):
        p = fj.fixed_part(model, xyz[s * fb.STEP: (s + 1) * fb.STEP].cuda(), fea[s * fb.STEP: (s + 1) * fb.STEP].cuda())
        out.append(p if keep else fj.to(p, "cpu"))
    return out


@torch.no_grad()
def quality_and_objective(model, scenes: list[Path], lam: float, weights: dict, bits: dict) -> dict:
    """Per scene: rendering quality on the test views (rounded to 8 bits, as FCGS's validation) and the objective
    J = D + lambda x main bits / (N x 56), D the fidelity terms of the objective on the unrounded renderings."""
    out = {}
    for ply in scenes:
        sid = scene_id(ply)
        xyz, fea = fb.read_gaussians_cpu(ply)
        dec_xyz, dec_fea = [], []
        for s in range(math.ceil(xyz.shape[0] / fb.STEP)):
            cx, cf, _ = fr.reconstruct(model, xyz[s * fb.STEP: (s + 1) * fb.STEP].cuda(),
                                       fea[s * fb.STEP: (s + 1) * fb.STEP].cuda())
            dec_xyz.append(cx)
            dec_fea.append(cf)
        cx, cf = torch.cat(dec_xyz), torch.cat(dec_fea)
        vs = fr.views(di.scene_dir(ply.parents[3].name, sid), "test")
        q = fr.quality(cx, cf, vs)
        d = 0.0
        for v in vs:
            d += fj.distortion(fr.render(cx, cf, v), fr.image(v), weights).item() / len(vs)   # as in training
        main = sum(bits[sid][s]["ideal"] for s in STREAMS)
        n = bits[sid]["gaussians"]
        q.pop("per_view")
        out[sid] = {**q, "fidelity": d, "objective": d + lam * main / (n * 56), "bits_per_gaussian": main / n}
        del xyz, fea, cx, cf
        torch.cuda.empty_cache()
    return out


def run(cfg: dict) -> dict:
    lam, seed, out = float(cfg["lam"]), int(cfg["seed"]), Path(cfg["data.model_path"])
    weights = fidelity_weights(cfg)
    torch.manual_seed(seed)
    model, extras = start(cfg)
    if cfg["arm"] in FIXED:                    # E069's run as it is: measured with the same code, not trained
        for prm in model.parameters():
            prm.requires_grad_(False)
        dev = splits()["dev"]
        bits = evaluate(model, extras, dev)
        return {"arm": cfg["arm"], "lam": lam, "seed": seed, "fidelity": weights, "trained": False,
                "dev": {"bits": bits, "quality": quality_and_objective(model, dev, lam, weights, bits)}}
    params = fj.trainable(model, extras)
    transform = [p for name in fj.TRANSFORM for p in getattr(model, name).parameters()]
    rest = [p for p in params if all(p is not q for q in transform)]
    optimiser = torch.optim.Adam([{"params": transform, "lr": cfg["lr_transform"]},
                                  {"params": rest, "lr": cfg["lr_model"]}])
    steps = int(cfg["steps"])
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda k: 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * min(k, steps) / steps)))
    data = splits()
    train = [(p.parents[3].name, p.parents[2].name) for p in data["train"]]
    missing = [s for s in train if not di.complete(*s)]
    assert not missing, f"images not fetched for {len(missing)} training scenes"
    per_visit = int(cfg["steps_per_scene"]) * int(cfg["views"])
    plan = visit_plan(train, math.ceil(steps / int(cfg["steps_per_scene"])), seed, cfg.get("first_scene"))
    pool = ThreadPoolExecutor(max_workers=int(cfg.get("loaders", 2)))
    ahead = deque(pool.submit(load_visit, *v, per_visit) for v in plan[: int(cfg.get("prefetch", 3))])
    metrics = (out / "metrics.jsonl").open("a")

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    info = {"arm": cfg["arm"], "lam": lam, "seed": seed, "fidelity": weights,
            "extra_parameters": {s: parameter_counts(e) for s, e in extras.items()},
            "trained_parameters": sum(p.numel() for p in params)}
    dev = data["dev"]
    t0, step, running = time.time(), 0, []
    for v in range(len(plan)):
        visit = ahead.popleft().result()
        if v + len(ahead) + 1 < len(plan):
            ahead.append(pool.submit(load_visit, *plan[v + len(ahead) + 1], per_visit))
        parts = scene_parts(model, visit["xyz"], visit["fea"], int(cfg.get("gpu_scene_limit", 4_000_000)))
        k_views = int(cfg["views"])
        for k in range(int(cfg["steps_per_scene"])):
            if step >= steps:
                break
            step += 1
            views = visit["views"][k * k_views: (k + 1) * k_views]
            targets = [im.cuda() for im in visit["images"][k * k_views: (k + 1) * k_views]]
            gen = torch.Generator().manual_seed(seed * 1_000_003 + step)
            rate_part = fj.part_choice(parts, gen)
            p = parts[rate_part]
            rows_fea = fj.sample_rows(p["x56"].shape[0], int(cfg["rows"]), gen, "cuda")
            rows_feq = fj.sample_rows(p["n"] - p["x56"].shape[0], int(cfg["rows"]), gen, "cuda")
            optimiser.zero_grad(set_to_none=True)
            r = fj.step_loss_and_gradients(model, extras, parts, views, targets, lam, weights, rate_part, rows_fea,
                                           rows_feq, seed * 1_000_003 + step)
            norm = torch.nn.utils.clip_grad_norm_(params, float(cfg["clip"]))
            optimiser.step()
            schedule.step()
            running.append((r["loss"], r["distortion"], r["bits_per_gaussian"], float(norm)))
            if step % int(cfg["log_every"]) == 0:
                loss, d, b, g = (sum(x[i] for x in running) / len(running) for i in range(4))
                log({"iteration": step, "loss": loss, "fidelity": d, "bits_per_gaussian": b, "grad_norm": g,
                     "lr_transform": schedule.get_last_lr()[0], "seconds": round(time.time() - t0)})
                running = []
            if step % int(cfg["dev_every"]) == 0 or step == steps:
                del parts
                torch.cuda.empty_cache()
                scenes = dev[: int(cfg["dev_scenes"])]
                bits = evaluate(model, extras, scenes)
                q = quality_and_objective(model, scenes, lam, weights, bits)
                log({"iteration": step, "test_dev_objective": sum(x["objective"] for x in q.values()) / len(q),
                     "test_dev_psnr": sum(x["psnr"] for x in q.values()) / len(q),
                     "test_dev_bits": sum(bits[s][k]["ideal"] for s in bits for k in STREAMS)})
                parts = scene_parts(model, visit["xyz"], visit["fea"], int(cfg.get("gpu_scene_limit", 4_000_000))) if k + 1 < int(cfg["steps_per_scene"]) else None
        del parts, visit
        torch.cuda.empty_cache()
    pool.shutdown(wait=False, cancel_futures=True)
    info["train_seconds"] = round(time.time() - t0)
    state = {name: getattr(model, name).state_dict() for name in fj.TRANSFORM + fj.FEA_MODEL}
    torch.save({"fcgs": state, "extras": {s: e.state_dict() for s, e in extras.items()}, "cfg": cfg},
               out / "checkpoint.pt")
    if cfg["final_eval"]:
        bits = evaluate(model, extras, dev)
        info["dev"] = {"bits": bits, "quality": quality_and_objective(model, dev, lam, weights, bits)}
    metrics.close()
    return info


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues)."""
    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    info = run(cfg)
    (out / "results.json").write_text(json.dumps({"fcgs_joint": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs_joint": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
