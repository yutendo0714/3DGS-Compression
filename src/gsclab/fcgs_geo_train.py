"""E074 (docs/experiments/E074_fcgs_geo_context.md): training and evaluation of one geo arm at one lambda
(gsclab.fcgs_geo). Runs under gsclab.launch (W&B, docs/experiments/runs.jsonl):

    python -m gsclab.launch --exp E074 --name explore/lmb0.0004/G3_seed0 --module gsclab.fcgs_geo_train \
        --config <abs path>/configs/fcgs/e074.yaml --output outputs/E074/explore/lmb0.0004/G3_seed0 --no-ledger \
        -- arm=G3 lam=0.0004 seed=0

Only geo is trained and evaluated; fea and feq stay as E069's (their FCGS parts and extra components are other
modules, and the loss is a sum over streams, so geo's parts see geo's loss alone; E069 clipped the gradient of all
streams together, so geo's training here is not E069's exactly: G0 is this experiment's own control).
Arms (the extra component's form, its channel groups, the geometry features):
  G0  mlp, none, no   E069's FM for geo (E069's query);
  G1  mlp, cc3, no    G1e  mlp, cc8, no
  G2  mlp, none, yes
  G3  mlp, cc3, yes   G3e  mlp, cc8, yes
What is trained: FCGS's geo parts (context_analyzer_geo, Decoder_geo_hyp) and the extra component; the transform,
quantisation, grids and hyperprior encoders stay as released (every arm codes the same symbols).
Scenes, buffer, batch, optimiser and schedule as E069 (gsclab.fcgs_train): the 480 training scenes, rows from 12
prepared parts (12.5 % of their rows), 16,384 Gaussians a step, Adam 1e-4 with a cosine to 1/100, clip 1. Every arm
of a seed draws the same scenes, parts and rows (each draw has its own generator seeded from the seed alone; the
geometry features are computed in the loader thread and draw nothing).
Outputs (mode=train): metrics.jsonl (train geo bits per Gaussian, dev geo bits), results.json (every dev scene, every
part: geo's ideal bits), checkpoint.pt. mode=decode_check: geo coded and decoded on the first part of the first
`dev_scenes` dev scenes (gsclab.fcgs_geo.decode_check). Never a test scene of E069.
"""
import json
import queue
import random
import sys
import threading
import time
from pathlib import Path

import torch
import yaml

from . import fcgs_bridge as fb
from .fcgs_dict import effective_entries, parameter_counts, row_bits
from .fcgs_entropy import Grids, prepare
from .fcgs_geo import GeoExtra, decode_check, geo_bits, geo_rows, geometry, voxels
from .fcgs_train import parts_of, scene_id, splits

ARMS = {"G0": ("mlp", "none", False), "G1": ("mlp", "cc3", False), "G1e": ("mlp", "cc8", False),
        "G2": ("mlp", "none", True), "G3": ("mlp", "cc3", True), "G3e": ("mlp", "cc8", True)}
TRAINED = ("context_analyzer_geo", "Decoder_geo_hyp")


def arm_spec(cfg: dict) -> tuple[str, str, bool]:
    return ARMS[cfg["arm"]]


def part_rows(xyz: torch.Tensor, part: int) -> slice:
    return slice(part * fb.STEP, (part + 1) * fb.STEP)


def part_geometry(xyz: torch.Tensor, threads: int) -> torch.Tensor:
    return geometry(*voxels(xyz), threads=threads)


class GeoBuffer:
    """Prepared parts of training scenes on the CPU (geo's rows only); a loader thread reads the next scenes and,
    for arms with the geometry features, computes them for the drawn part."""

    def __init__(self, scenes: list[Path], size: int, seed: int, keep: float, use_geometry: bool, threads: int):
        self.scenes, self.size, self.keep, self.use_geometry, self.threads = scenes, size, keep, use_geometry, threads
        self.rng = random.Random(seed)
        self.generator = torch.Generator().manual_seed(seed + 1)
        self.parts: list[dict] = []
        self.loaded: queue.Queue = queue.Queue(maxsize=2)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        while True:
            ply = self.rng.choice(self.scenes)
            xyz, fea, count = parts_of(ply, device="cpu")
            rows = part_rows(xyz, self.rng.randrange(count))
            xyz, fea = xyz[rows].clone(), fea[rows].clone()
            g = part_geometry(xyz, self.threads) if self.use_geometry else None
            self.loaded.put((xyz, fea, g))

    @torch.no_grad()
    def refresh(self, model):
        xyz, fea, g = self.loaded.get()
        p = prepare(model, xyz.cuda(), fea.cuda())
        grids = Grids(model, p, "geo")
        keep = torch.randperm(grids.n, generator=self.generator)[: int(round(self.keep * grids.n))]
        rows = keep.to(grids.xyz.device)
        r = geo_rows(p, grids, rows, grids.context(rows), g)
        part = {k: v.float().cpu() for k, v in r.items() if k != "q"}
        part["q"] = r["q"][:1].float().cpu()
        part["gaussians"] = len(keep)
        self.parts.append(part)
        del p, grids, r
        torch.cuda.empty_cache()
        if len(self.parts) > self.size:
            self.parts.pop(0)

    def batch(self, gaussians: int, generator: torch.Generator) -> dict:
        """Rows of `gaussians` Gaussians drawn uniformly over the buffer (one geo row per Gaussian)."""
        total = sum(p["gaussians"] for p in self.parts)
        pieces = []
        for p in self.parts:
            take = int(round(gaussians * p["gaussians"] / total))
            if take:
                idx = torch.randint(p["gaussians"], (take,), generator=generator)
                pieces.append({k: v[idx] for k, v in p.items() if k not in ("q", "gaussians")})
        out = {k: torch.cat([q[k] for q in pieces]).cuda() for k in pieces[0]}
        out["q"] = self.parts[0]["q"].cuda()                     # the same steps in every part (one model)
        return out


@torch.no_grad()
def evaluate(model, extra, scenes: list[Path], use_geometry: bool, threads: int, first_part_only: bool = False,
             coded: bool = False, store=None) -> dict:
    """geo's ideal bits (and coded bits) of every part of every scene. With `store` (gsclab.scene_store): the scenes
    it holds are not measured again, the others are kept in it."""
    out = {}
    for ply in scenes:
        if store is not None and store.has(ply):
            continue
        xyz, fea, count = parts_of(ply, device="cpu")
        total = {"ideal": 0.0, "rows": 0, **({"coded": 0} if coded else {})}
        for k in range(1 if first_part_only else count):
            rows = part_rows(xyz, k)
            g = part_geometry(xyz[rows], threads) if use_geometry else None
            p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
            bits = geo_bits(model, p, extra, g, coded)
            for key in total:
                total[key] += bits[key]
            del p
            torch.cuda.empty_cache()
        out[scene_id(ply)] = {"geo": total, "gaussians": total["rows"]}
        if store is not None:
            store.keep(ply, out[scene_id(ply)])
    return out if store is None else store.records_of(scenes)


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    return cfg


def make_extra(cfg: dict) -> GeoExtra:
    form, groups, use_geometry = arm_spec(cfg)
    return GeoExtra(form, groups, use_geometry, cfg["width"], cfg["entries"], cfg["heads"],
                    seed=int(cfg["seed"]) + 17 * 2).cuda()         # E069's seed for geo's block (stream index 2)


def run(cfg: dict) -> dict:
    lam, seed, out = float(cfg["lam"]), int(cfg["seed"]), Path(cfg["data.model_path"])
    form, groups, use_geometry = arm_spec(cfg)
    torch.manual_seed(seed)
    model = fb.codec(lam)
    for prm in model.parameters():
        prm.requires_grad_(False)
    extra = make_extra(cfg)
    scenes = splits()
    metrics = (out / "metrics.jsonl").open("a")

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    info = {"arm": cfg["arm"], "lam": lam, "seed": seed, "form": form, "groups": groups, "geometry": use_geometry,
            "extra_parameters": parameter_counts(extra)}
    for name in TRAINED:
        for prm in getattr(model, name).parameters():
            prm.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad] + [p for p in extra.parameters() if p.requires_grad]
    optimiser = torch.optim.Adam(trainable, lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg["steps"], eta_min=cfg["lr"] * 0.01)
    buffer = GeoBuffer(scenes["train"], cfg["buffer_parts"], seed, cfg["keep"], use_geometry, cfg["threads"])
    generator = torch.Generator().manual_seed(seed)
    while len(buffer.parts) < cfg["buffer_parts"]:
        buffer.refresh(model)
    t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        if step % cfg["refresh_every"] == 0:
            buffer.refresh(model)
        rows = buffer.batch(cfg["batch"], generator)
        optimiser.zero_grad(set_to_none=True)
        bits = row_bits(model, "geo", rows, extra).sum() / cfg["batch"]
        bits.backward()
        torch.nn.utils.clip_grad_norm_(trainable, cfg["clip"])
        optimiser.step()
        schedule.step()
        if step % cfg["log_every"] == 0:
            record = {"iteration": step, "bits_geo": bits.item(), "lr": schedule.get_last_lr()[0],
                      "seconds": round(time.time() - t0)}
            if getattr(extra.read, "last_weights", None) is not None:
                record["entries_geo"] = effective_entries(extra.read.last_weights)
            log(record)
        if step % cfg["dev_every"] == 0 or step == cfg["steps"]:
            dev = evaluate(model, extra, scenes["dev"][: cfg["dev_scenes"]], use_geometry, cfg["threads"],
                           first_part_only=True)
            log({"iteration": step, "test_dev_geo_bits": sum(v["geo"]["ideal"] for v in dev.values())})
    info["train_seconds"] = round(time.time() - t0)
    state = {name: getattr(model, name).state_dict() for name in TRAINED}
    torch.save({"fcgs": state, "extra": extra.state_dict(), "cfg": cfg}, out / "checkpoint.pt")
    del optimiser, schedule, buffer, rows, bits
    for prm in trainable:
        prm.grad = None
    torch.cuda.empty_cache()
    if cfg["final_eval"]:                       # every dev scene, every part; never a test scene
        info["dev"] = evaluate(model, extra, scenes["dev"], use_geometry, cfg["threads"])
    metrics.close()
    return info


def trained(cfg: dict):
    """The arm's network as its checkpoint left it: (model, extra), no gradients."""
    model = fb.codec(float(cfg["lam"]))
    extra = make_extra(cfg)
    state = torch.load(cfg["checkpoint"], map_location="cuda", weights_only=False)
    for name in TRAINED:
        getattr(model, name).load_state_dict(state["fcgs"][name])
    extra.load_state_dict(state["extra"])
    for prm in list(model.parameters()) + list(extra.parameters()):
        prm.requires_grad_(False)
    return model, extra.eval()


def decode_checks(cfg: dict) -> dict:
    """mode=decode_check (checkpoint=<the run's checkpoint.pt>): geo coded and decoded on the first part of the first
    `dev_scenes` dev scenes; the decoder computes its geometry features again from its own positions."""
    model, extra = trained(cfg)
    use_geometry = arm_spec(cfg)[2]
    out = {}
    for ply in splits()["dev"][: cfg["dev_scenes"]]:
        xyz, fea, _ = parts_of(ply, device="cpu")
        rows = part_rows(xyz, 0)
        g_enc = part_geometry(xyz[rows], cfg["threads"]) if use_geometry else None
        g_dec = part_geometry(xyz[rows].clone(), cfg["threads"]) if use_geometry else None
        p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
        out[scene_id(ply)] = decode_check(model, p, extra, g_enc, g_dec)
        del p
        torch.cuda.empty_cache()
    ok = all(v["symbols_equal"] and v["context_equal"] and v["features_equal"] for v in out.values())
    return {"arm": cfg["arm"], "lam": float(cfg["lam"]), "seed": int(cfg["seed"]), "all_equal": ok, "dev": out}


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues), as the COSA modules do."""
    import os

    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    mode = cfg.get("mode", "train")
    info = {"train": run, "decode_check": decode_checks}[mode](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs_geo": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs_geo": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
