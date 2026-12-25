"""The dictionary theme on FCGS: training and evaluation of one arm at one lambda (gsclab.fcgs_dict; docs/RESEARCH_PLAN.md
§7, 2026-12-08). Runs under gsclab.launch (W&B, docs/experiments/runs.jsonl):

    python -m gsclab.launch --exp E069 --name lmb0.0004/FD_seed0 --module gsclab.fcgs_train \
        --config <abs path>/configs/fcgs/e069.yaml --output outputs/E069/lmb0.0004/FD_seed0 --no-ledger \
        -- arm=FD lam=0.0004 seed=0

Arms: F0 FCGS as released (no training); FR FCGS's own entropy modules fine-tuned; FM / FD / FDr = FR plus the extra
component in the forms mlp / dict / dict_frozen. What is trained in FR, FM, FD, FDr: the context analysers, the
hyperprior decoders, the channel contexts (and the extra block); the grid projection, the transform, the
quantisation and the hyperprior encoders stay as released (the coded symbols are fixed).
Scenes (the local DL3DV-GS-960P subset, FCGS's official split): the 9 official test scenes (evaluation only), 20
of the 500 official training scenes held out as dev (the 20 lowest SHA-256 of their ids; training curves only),
the other 480 for training. Parts as FCGS's encoder script cuts a scene (<= 1M Gaussians each).
Outputs (mode=train): metrics.jsonl (train loss, dev bits), results.json (the dev scenes: ideal bits per scene and
stream), checkpoint.pt (the trained modules). mode=test (a separate run, after every training run and the note's
budget check): results.json with the test scenes' ideal bits and the bits FCGS's arithmetic coder writes. Both
write an empty per_view.json (no rendering: every arm decodes the same scene). mode=final_eval: a finished
training run's final dev evaluation from its checkpoint (see `final_eval`).
"""
import hashlib
import json
import math
import queue
import random
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from . import fcgs_bridge as fb
from .fcgs_dict import STREAMS, Extra, effective_entries, parameter_counts, row_bits, rows_of, side_bits, stream_bits
from .fcgs_entropy import prepare

MANIFEST = Path("/datasets/DL3DV-GS-960P/manifests/fcgs_official_train500_test9_seed20260917.json")
DATA = Path("/datasets/DL3DV-GS-960P")
ARMS = {"F0": None, "FR": None, "FM": "mlp", "FD": "dict", "FDr": "dict_frozen"}
TRAINED = ("context_analyzer_fea", "context_analyzer_feq", "context_analyzer_geo", "Decoder_fea_hyp",
           "Decoder_feq_hyp", "Decoder_geo_hyp", "fea_channel_ctx", "feq_channel_ctx")
DEV_COUNT = 20


# ---------------------------------------------------------------- scenes

def splits(manifest: Path = MANIFEST) -> dict[str, list[Path]]:
    """train / dev from the local subset of FCGS's official training list; test: all 100 scenes of FCGS's official
    test list (third_party/FCGS/dataset/hash_name_test.txt; 91 fetched by gsclab.dl3dv_gs on 12-08, the note's
    amendment before any run)."""
    from .dl3dv_gs import official, ply_path

    m = json.loads(manifest.read_text())
    train = sorted(m["train"], key=lambda r: hashlib.sha256(r["scene_id"].encode()).hexdigest())
    ply = lambda r: DATA / r["relative_ply"]                       # noqa: E731
    return {"dev": [ply(r) for r in train[:DEV_COUNT]], "train": [ply(r) for r in train[DEV_COUNT:]],
            "test": [ply_path(subset, scene) for subset, scene in official("test")]}


def scene_id(ply: Path) -> str:
    return ply.parents[2].name


def parts_of(ply: Path, device: str = "cuda") -> tuple[torch.Tensor, torch.Tensor, int]:
    xyz, fea = fb.read_gaussians_cpu(ply)
    return xyz.to(device), fea.to(device), int(math.ceil(xyz.shape[0] / fb.STEP))


# ---------------------------------------------------------------- rows of the training buffer

def cpu_rows(model, xyz, fea, part: int, keep: float, generator: torch.Generator) -> dict:
    """A random share `keep` of a part's coded rows (each stream alike), on the CPU in fp32 (the spatial context
    exceeds fp16's range). The steps are the model's constants: one row per stream."""
    rows = slice(part * fb.STEP, (part + 1) * fb.STEP)
    p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())         # only the part on the GPU
    r = rows_of(model, p, keep, generator, device="cpu")
    out = {}
    for s in STREAMS:
        out[s] = {k: v for k, v in r[s].items() if k != "q"}
        out[s]["q"] = r[s]["q"][:1]
    out["gaussians"] = int(round(keep * p["n"]))
    return out


class Buffer:
    """Prepared parts of training scenes on the CPU; a reader thread loads the next scenes' Gaussians."""

    def __init__(self, scenes: list[Path], size: int, seed: int, keep: float):
        self.scenes, self.size, self.rng, self.keep = scenes, size, random.Random(seed), keep
        self.generator = torch.Generator().manual_seed(seed + 1)
        self.parts: list[dict] = []
        self.loaded: queue.Queue = queue.Queue(maxsize=2)
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.reader.start()

    def read(self):
        while True:
            ply = self.rng.choice(self.scenes)
            xyz, fea, count = parts_of(ply, device="cpu")
            self.loaded.put((ply, xyz, fea, self.rng.randrange(count)))

    def refresh(self, model):
        ply, xyz, fea, part = self.loaded.get()
        self.parts.append(cpu_rows(model, xyz, fea, part, self.keep, self.generator))
        torch.cuda.empty_cache()
        if len(self.parts) > self.size:
            self.parts.pop(0)

    def batch(self, gaussians: int, generator: torch.Generator) -> tuple[dict, int]:
        """Rows of `gaussians` Gaussians drawn uniformly over the buffer: every Gaussian has one geo row and one fea
        or feq row, so each stream is drawn in proportion to its rows."""
        total = sum(p["gaussians"] for p in self.parts)
        out = {}
        for s in STREAMS:
            pieces = []
            for p in self.parts:
                n = p[s]["x"].shape[0]
                take = int(round(gaussians * n / total))
                if take and n:
                    idx = torch.randint(n, (take,), generator=generator)
                    pieces.append({k: v[idx] for k, v in p[s].items() if k != "q"})
            out[s] = {k: torch.cat([q[k] for q in pieces]).cuda().float() for k in pieces[0]}
            out[s]["q"] = self.parts[0][s]["q"].cuda()               # the same steps in every part (one model)
        return out, gaussians


# ---------------------------------------------------------------- evaluation of whole parts

@torch.no_grad()
def part_bits(model, extras: dict, xyz, fea, part: int, coded: bool = False, side: bool = False) -> dict:
    """Ideal bits per stream of one part (rows in chunks); with `coded`, the bits FCGS's coder writes; with `side`,
    the shared streams (positions, mask, hyperpriors) as compress() codes them."""
    rows = slice(part * fb.STEP, (part + 1) * fb.STEP)
    p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
    out = {s: stream_bits(model, p, s, extras.get(s), coded) for s in STREAMS}
    if side:
        out["side"] = side_bits(model, p)
    out["gaussians"] = p["n"]
    return out


def evaluate(model, extras: dict, scenes: list[Path], coded: bool = False, first_part_only: bool = False,
             side: bool = False, store=None) -> dict:
    """With `store` (gsclab.scene_store): the scenes it holds are not measured again, the others are kept in it."""
    out = {}
    for ply in scenes:
        if store is not None and store.has(ply):
            continue
        xyz, fea, count = parts_of(ply, device="cpu")
        parts = [part_bits(model, extras, xyz, fea, k, coded, side) for k in range(1 if first_part_only else count)]
        out[scene_id(ply)] = {s: {key: sum(p[s][key] for p in parts) for key in parts[0][s]} for s in STREAMS}
        out[scene_id(ply)]["gaussians"] = sum(p["gaussians"] for p in parts)
        if side:
            out[scene_id(ply)]["side"] = {key: sum(p["side"][key] for p in parts) for key in parts[0]["side"]}
        if store is not None:
            store.keep(ply, out[scene_id(ply)])
        del xyz, fea
        torch.cuda.empty_cache()
    return out if store is None else store.records_of(scenes)


# ---------------------------------------------------------------- one run

def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    return cfg


def run(cfg: dict) -> dict:
    arm, lam, seed, out = cfg["arm"], float(cfg["lam"]), int(cfg["seed"]), Path(cfg["data.model_path"])
    torch.manual_seed(seed)
    model = fb.codec(lam)
    for prm in model.parameters():
        prm.requires_grad_(False)
    extras = {}
    if ARMS[arm] is not None:
        extras = {s: Extra(s, ARMS[arm], cfg["width"], cfg["entries"], cfg["heads"], seed=seed + 17 * i).cuda()
                  for i, s in enumerate(STREAMS)}
    scenes = splits()
    metrics = (out / "metrics.jsonl").open("a")

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    info = {"arm": arm, "lam": lam, "seed": seed,
            "extra_parameters": {s: parameter_counts(e) for s, e in extras.items()}}
    if arm != "F0":
        for name in TRAINED:
            for prm in getattr(model, name).parameters():
                prm.requires_grad_(True)
        trainable = [p for p in model.parameters() if p.requires_grad]
        for e in extras.values():
            trainable += [p for p in e.parameters() if p.requires_grad]
        optimiser = torch.optim.Adam(trainable, lr=cfg["lr"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg["steps"], eta_min=cfg["lr"] * 0.01)
        buffer = Buffer(scenes["train"], cfg["buffer_parts"], seed, cfg["keep"])
        generator = torch.Generator().manual_seed(seed)
        while len(buffer.parts) < cfg["buffer_parts"]:
            buffer.refresh(model)
        t0 = time.time()
        for step in range(1, cfg["steps"] + 1):
            if step % cfg["refresh_every"] == 0:
                buffer.refresh(model)
            rows, gaussians = buffer.batch(cfg["batch"], generator)
            optimiser.zero_grad(set_to_none=True)
            bits = {}
            for s in STREAMS:                  # one stream's graph at a time; the gradients add up to the total's
                b = row_bits(model, s, rows[s], extras.get(s)).sum() / gaussians
                b.backward()
                bits[s] = b.detach() * gaussians
            loss = sum(bits.values()) / gaussians
            torch.nn.utils.clip_grad_norm_(trainable, cfg["clip"])
            optimiser.step()
            schedule.step()
            if step % cfg["log_every"] == 0:
                record = {"iteration": step, "bits_per_gaussian": loss.item(), "lr": schedule.get_last_lr()[0],
                          "seconds": round(time.time() - t0)}
                record.update({f"bits_{s}": (bits[s].item() / gaussians) for s in STREAMS})
                for s, e in extras.items():
                    if getattr(e.read, "last_weights", None) is not None:
                        record[f"entries_{s}"] = effective_entries(e.read.last_weights)
                log(record)
            if step % cfg["dev_every"] == 0 or step == cfg["steps"]:
                dev = evaluate(model, extras, scenes["dev"][: cfg["dev_scenes"]], first_part_only=True)
                log({"iteration": step, "test_dev_bits": sum(v[s]["ideal"] for v in dev.values() for s in STREAMS)})
        info["train_seconds"] = round(time.time() - t0)
        state = {name: getattr(model, name).state_dict() for name in TRAINED}
        torch.save({"fcgs": state, "extras": {s: e.state_dict() for s, e in extras.items()}, "cfg": cfg},
                   out / "checkpoint.pt")
        del optimiser, schedule, buffer, rows, bits, b, loss     # the training state, before the final evaluation
        for prm in trainable:
            prm.grad = None
        torch.cuda.empty_cache()
    if cfg["final_eval"]:                       # every dev scene, every part (ideal bits); never a test scene here
        info["dev"] = evaluate(model, extras, scenes["dev"])
    metrics.close()
    return info


def trained(cfg: dict):
    """The arm's network as its checkpoint left it (FCGS as released for F0): (model, extras), no gradients."""
    arm, lam, seed = cfg["arm"], float(cfg["lam"]), int(cfg["seed"])
    model = fb.codec(lam)
    extras = {}
    if arm != "F0":
        state = torch.load(cfg["checkpoint"], map_location="cuda", weights_only=False)
        for name in TRAINED:
            getattr(model, name).load_state_dict(state["fcgs"][name])
        if ARMS[arm] is not None:
            extras = {s: Extra(s, ARMS[arm], cfg["width"], cfg["entries"], cfg["heads"], seed=seed + 17 * i).cuda()
                      for i, s in enumerate(STREAMS)}
            for s, e in extras.items():
                e.load_state_dict(state["extras"][s])
    for prm in list(model.parameters()) + [p for e in extras.values() for p in e.parameters()]:
        prm.requires_grad_(False)
    for e in extras.values():
        e.eval()
    return model, extras


def final_eval(cfg: dict) -> dict:
    """mode=final_eval (checkpoint=<the run's checkpoint.pt>, in the run's own output directory): the end of a
    training run whose training finished and whose final evaluation did not (E069 FD_seed0_80k, 12-08 19:29: out of
    its 4 GB before fcgs_dict.ROW_CHUNK). The same results.json as `run` (train_seconds: the last training record
    of metrics.jsonl). Also the first parts of the first `dev_scenes` dev scenes again, against the run's last
    logged dev bits: the checkpoint is the state the training ended in."""
    arm, lam, seed, out = cfg["arm"], float(cfg["lam"]), int(cfg["seed"]), Path(cfg["data.model_path"])
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines() if line.strip()]
    steps = [r for r in records if "bits_per_gaussian" in r]
    logged = [r for r in records if "test_dev_bits" in r][-1]
    assert steps[-1]["iteration"] == cfg["steps"] == logged["iteration"], "the run's training did not finish"
    counts = {}                                 # as `run` counts them (trained() leaves no parameter learnt)
    if ARMS[arm] is not None:
        counts = {s: parameter_counts(Extra(s, ARMS[arm], cfg["width"], cfg["entries"], cfg["heads"],
                                            seed=seed + 17 * i)) for i, s in enumerate(STREAMS)}
    model, extras = trained(cfg)
    scenes = splits()["dev"]
    first = evaluate(model, extras, scenes[: cfg["dev_scenes"]], first_part_only=True)
    bits = sum(v[s]["ideal"] for v in first.values() for s in STREAMS)
    return {"arm": arm, "lam": lam, "seed": seed, "extra_parameters": counts, "train_seconds": steps[-1]["seconds"],
            "final_eval_from": str(cfg["checkpoint"]),
            "checkpoint_check": {"iteration": logged["iteration"], "logged_dev_bits": logged["test_dev_bits"],
                                 "dev_bits": bits, "relative": bits / logged["test_dev_bits"] - 1},
            "dev": evaluate(model, extras, scenes)}


def decode_checks(cfg: dict) -> dict:
    """mode=decode_check: the arm's mixture coded and decoded on the first part of the first `dev_scenes` dev
    scenes (fcgs_dict.decode_check); before the test runs."""
    from .fcgs_dict import decode_check

    model, extras = trained(cfg)
    out = {}
    for ply in splits()["dev"][: cfg["dev_scenes"]]:
        xyz, fea, _ = parts_of(ply, device="cpu")
        p = prepare(model, xyz[: fb.STEP].cuda(), fea[: fb.STEP].cuda())
        out[scene_id(ply)] = decode_check(model, p, extras)
        del p
        torch.cuda.empty_cache()
    ok = all(v[s]["symbols_equal"] and v[s]["context_equal"] for v in out.values() for s in STREAMS) and \
        all(v["colours_equal"] for v in out.values())
    return {"arm": cfg["arm"], "lam": float(cfg["lam"]), "seed": int(cfg["seed"]), "all_equal": ok, "dev": out}


def test(cfg: dict) -> dict:
    """mode=test: the trained arm (checkpoint=<its run's checkpoint.pt>; none for F0) on the 100 test scenes, every
    part, ideal bits and the bits FCGS's arithmetic coder writes; for F0 also the shared streams. Run only after every
    training run is done, the note's budget check is written and the decode checks have passed."""
    arm, lam, seed = cfg["arm"], float(cfg["lam"]), int(cfg["seed"])
    model, extras = trained(cfg)
    scenes = splits()["test"]
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"test scenes missing: {missing}"
    if arm == "F0":
        fb.fcgs(gpcc=True)                     # the shared streams once per lambda (the same in every arm)
    return {"arm": arm, "lam": lam, "seed": seed, "checkpoint": cfg.get("checkpoint"),
            "test": evaluate(model, extras, scenes, coded=True, side=arm == "F0")}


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
    info = {"train": run, "test": test, "decode_check": decode_checks, "final_eval": final_eval}[mode](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
