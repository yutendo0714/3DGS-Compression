"""E077 (docs/experiments/E077_fcgs_part_token.md): training and evaluation of one per-part-token arm at one lambda
(gsclab.fcgs_token). Runs under gsclab.launch (W&B, docs/experiments/runs.jsonl):

    python -m gsclab.launch --exp E077 --name explore/lmb0.0004/FMt_seed0 --module gsclab.fcgs_token_train \
        --config <abs path>/configs/fcgs/e077.yaml --output outputs/E077/explore/lmb0.0004/FMt_seed0 --no-ledger \
        -- arm=FMt lam=0.0004 seed=0

Arms:
  FMt / FDt / FDrt  E069's FM / FD / FDr with a token input (TokenExtra, token_dim numbers per part and stream),
                    trained as E069 trains (the same scenes, buffer, rows, batch, optimiser, schedule, clipping and
                    80,000 steps; every arm of a seed draws the same parts and rows), plus a table of the training
                    parts' tokens (one per part and stream, from zero; SparseAdam at token_lr, constant).
  FMpT / FDpT / FDrpT  E069's FM / FD / FDr checkpoint (80,000 steps; no training) with a token of the extra's
                    width added to its first layer's output (E075's adjustment T, sent): the token a model never
                    trained with tokens can use.
Evaluation of a part (every arm): per stream, the encoder fits the part's token (gsclab.fcgs_token.fit_token: rows
drawn with a generator seeded from the scene's index, the part and the stream), quantises it (8 bits a number) and
codes the part's symbols with it; the side information is token_dim x 8 bits per stream and part.
Modes: train (the run; then every dev scene, every part, ideal bits with fitted tokens); evaluate (scene_set=dev or
heldout, every part, ideal and coded bits); decode_check (the first part of the first `dev_scenes` dev scenes coded
and decoded with the fitted, quantised tokens).
"""
import json
import sys
import time
from pathlib import Path

import torch
import yaml
from torch import nn

from . import fcgs_bridge as fb
from .fcgs_dict import STREAMS, decode_check, effective_entries, parameter_counts, row_bits, stream_bits
from .fcgs_entropy import prepare
from .fcgs_token import FixedToken, TokenExtra, part_tokens, token_bits
from .fcgs_train import TRAINED, Buffer, cpu_rows, parts_of, scene_id, splits
from .scene_store import SceneStore

ARMS = {"FMt": "mlp", "FDt": "dict", "FDrt": "dict_frozen",
        "FMpT": "mlp", "FDpT": "dict", "FDrpT": "dict_frozen"}
POSTHOC = {"FMpT": "FM", "FDpT": "FD", "FDrpT": "FDr"}      # E069's arm whose checkpoint the token is added to
E069 = Path(__file__).resolve().parents[2] / "outputs" / "E069"


def vertex_count(ply: Path) -> int:
    """The Gaussians of a PLY file, from its header alone."""
    with open(ply, "rb") as f:
        for line in f:
            text = line.decode("ascii", "replace").strip()
            if text.startswith("element vertex"):
                return int(text.split()[-1])
            if text == "end_header":
                break
    raise ValueError(f"no vertex count in {ply}")


def part_table(scenes: list[Path]) -> dict[str, int]:
    """The first token row of each training scene (its parts follow): {scene id: offset}, plus "_total"."""
    out, offset = {}, 0
    for ply in scenes:
        out[scene_id(ply)] = offset
        offset += -(-vertex_count(ply) // fb.STEP)
    out["_total"] = offset
    return out


class TokenBuffer(Buffer):
    """E069's buffer; each part also knows its row of the token table. The batch draws the same rows as E069's
    (the same calls to the same generator) and adds each row's token row."""

    def __init__(self, scenes, size, seed, keep, table: dict[str, int]):
        self.table = table
        super().__init__(scenes, size, seed, keep)

    def refresh(self, model):
        ply, xyz, fea, part = self.loaded.get()
        rows = cpu_rows(model, xyz, fea, part, self.keep, self.generator)
        rows["token_row"] = self.table[scene_id(ply)] + part
        self.parts.append(rows)
        torch.cuda.empty_cache()
        if len(self.parts) > self.size:
            self.parts.pop(0)

    def batch(self, gaussians: int, generator: torch.Generator) -> tuple[dict, int]:
        total = sum(p["gaussians"] for p in self.parts)
        out = {}
        for s in STREAMS:
            pieces, index = [], []
            for p in self.parts:
                n = p[s]["x"].shape[0]
                take = int(round(gaussians * n / total))
                if take and n:
                    idx = torch.randint(n, (take,), generator=generator)
                    pieces.append({k: v[idx] for k, v in p[s].items() if k != "q"})
                    index.append(torch.full((take,), p["token_row"], dtype=torch.long))
            out[s] = {k: torch.cat([q[k] for q in pieces]).cuda().float() for k in pieces[0]}
            out[s]["q"] = self.parts[0][s]["q"].cuda()
            out[s]["token_row"] = torch.cat(index).cuda()
        return out, gaussians


def make_extras(cfg: dict) -> dict:
    arm, seed = cfg["arm"], int(cfg["seed"])
    dim = cfg["width"] if arm in POSTHOC else cfg["token_dim"]
    extras = {s: TokenExtra(s, ARMS[arm], cfg["width"], cfg["entries"], cfg["heads"], seed=seed + 17 * i,
                            token_dim=dim).cuda() for i, s in enumerate(STREAMS)}
    if arm in POSTHOC:                          # E075's T: the token itself added to the first layer's output
        for e in extras.values():
            e.token_in = nn.Identity()
    return extras


@torch.no_grad()
def part_eval(model, extras: dict, xyz, fea, part: int, generator: torch.Generator, coded: bool, steps: int,
              rows: int) -> dict:
    """One part: per stream the fitted, quantised token and the ideal (and coded) bits of all its rows with it."""
    sl = slice(part * fb.STEP, (part + 1) * fb.STEP)
    p = prepare(model, xyz[sl].cuda(), fea[sl].cuda())
    with torch.enable_grad():
        tokens = part_tokens(model, p, extras, generator, steps, rows)
    out = {"gaussians": p["n"]}
    for s in STREAMS:
        fixed = FixedToken(extras[s], tokens[s]["values"])
        out[s] = stream_bits(model, p, s, fixed, coded)
        out[s]["token_bits"] = token_bits(tokens[s]["values"].numel())
        out[s]["token"] = {k: tokens[s][k] for k in ("ints", "curve", "scale")}
    del p
    torch.cuda.empty_cache()
    return out


def evaluate(model, extras: dict, scenes: list[Path], seed: int, coded: bool = False, first_part_only: bool = False,
             steps: int = 300, rows: int = 32768, store=None) -> dict:
    """Per scene and stream: ideal (and coded) bits and token bits summed over its parts; the parts' tokens. With
    `store` (gsclab.scene_store): the scenes it holds are not measured again, the others are kept in it."""
    out = {}
    for index, ply in enumerate(scenes):
        if store is not None and store.has(ply):
            continue
        xyz, fea, count = parts_of(ply, device="cpu")
        parts = []
        for k in range(1 if first_part_only else count):
            generator = torch.Generator().manual_seed(77_000_000 + 1000 * index + k + 100_000 * seed)
            parts.append(part_eval(model, extras, xyz, fea, k, generator, coded, steps, rows))
        sid = scene_id(ply)
        out[sid] = {s: {key: sum(p[s][key] for p in parts) for key in ("ideal", "rows", "token_bits")
                        + (("coded",) if coded else ())} for s in STREAMS}
        out[sid]["gaussians"] = sum(p["gaussians"] for p in parts)
        out[sid]["tokens"] = [{s: p[s]["token"] for s in STREAMS} for p in parts]
        if store is not None:
            store.keep(ply, out[sid])
        del xyz, fea
        torch.cuda.empty_cache()
    return out if store is None else store.records_of(scenes)


def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        cfg[key] = yaml.safe_load(value)
    return cfg


def dev_bits(info: dict) -> dict:
    main = sum(v[s]["ideal"] for v in info.values() for s in STREAMS)
    side = sum(v[s]["token_bits"] for v in info.values() for s in STREAMS)
    return {"main": main, "token": side, "total": main + side}


def run(cfg: dict) -> dict:
    arm, lam, seed, out = cfg["arm"], float(cfg["lam"]), int(cfg["seed"]), Path(cfg["data.model_path"])
    assert arm in ("FMt", "FDt", "FDrt"), arm
    torch.manual_seed(seed)
    model = fb.codec(lam)
    for prm in model.parameters():
        prm.requires_grad_(False)
    extras = make_extras(cfg)
    scenes = splits()
    table = part_table(scenes["train"])
    tokens = {s: nn.Embedding(table["_total"], cfg["token_dim"], sparse=True).cuda() for s in STREAMS}
    for t in tokens.values():
        nn.init.zeros_(t.weight)
    metrics = (out / "metrics.jsonl").open("a")

    def log(record):
        metrics.write(json.dumps(record) + "\n")
        metrics.flush()

    info = {"arm": arm, "lam": lam, "seed": seed, "token_dim": cfg["token_dim"], "training_parts": table["_total"],
            "extra_parameters": {s: parameter_counts(e) for s, e in extras.items()}}
    for name in TRAINED:
        for prm in getattr(model, name).parameters():
            prm.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    for e in extras.values():
        trainable += [p for p in e.parameters() if p.requires_grad]
    optimiser = torch.optim.Adam(trainable, lr=cfg["lr"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, cfg["steps"], eta_min=cfg["lr"] * 0.01)
    token_optimiser = torch.optim.SparseAdam([t.weight for t in tokens.values()], lr=cfg["token_lr"])
    buffer = TokenBuffer(scenes["train"], cfg["buffer_parts"], seed, cfg["keep"], table)
    generator = torch.Generator().manual_seed(seed)
    while len(buffer.parts) < cfg["buffer_parts"]:
        buffer.refresh(model)
    t0 = time.time()
    for step in range(1, cfg["steps"] + 1):
        if step % cfg["refresh_every"] == 0:
            buffer.refresh(model)
        rows, gaussians = buffer.batch(cfg["batch"], generator)
        optimiser.zero_grad(set_to_none=True)
        token_optimiser.zero_grad(set_to_none=True)
        bits = {}
        for s in STREAMS:                      # one stream's graph at a time; the gradients add up to the total's
            r = dict(rows[s], token=tokens[s](rows[s]["token_row"]))
            b = row_bits(model, s, r, extras[s]).sum() / gaussians
            b.backward()
            bits[s] = b.detach() * gaussians
        loss = sum(bits.values()) / gaussians
        torch.nn.utils.clip_grad_norm_(trainable, cfg["clip"])     # the networks' gradients, as E069 clips them
        optimiser.step()
        schedule.step()
        token_optimiser.step()
        if step % cfg["log_every"] == 0:
            record = {"iteration": step, "bits_per_gaussian": loss.item(), "lr": schedule.get_last_lr()[0],
                      "seconds": round(time.time() - t0)}
            record.update({f"bits_{s}": (bits[s].item() / gaussians) for s in STREAMS})
            record.update({f"token_rms_{s}": float(tokens[s].weight.detach().pow(2).mean().sqrt()) for s in STREAMS})
            for s, e in extras.items():
                if getattr(e.read, "last_weights", None) is not None:
                    record[f"entries_{s}"] = effective_entries(e.read.last_weights)
            log(record)
        if step % cfg["dev_every"] == 0 or step == cfg["steps"]:
            for prm in trainable:                # the fits move the tokens alone; no gradient into the networks
                prm.requires_grad_(False)
            dev = evaluate(model, extras, scenes["dev"][: cfg["dev_scenes"]], seed, first_part_only=True,
                           steps=cfg["fit_steps"], rows=cfg["fit_rows"])
            for prm in trainable:
                prm.requires_grad_(True)
            d = dev_bits(dev)
            log({"iteration": step, "test_dev_bits": d["total"], "dev_main_bits": d["main"],
                 "dev_token_bits": d["token"]})
    info["train_seconds"] = round(time.time() - t0)
    state = {name: getattr(model, name).state_dict() for name in TRAINED}
    torch.save({"fcgs": state, "extras": {s: e.state_dict() for s, e in extras.items()},
                "tokens": {s: t.weight.detach().cpu() for s, t in tokens.items()}, "table": table, "cfg": cfg},
               out / "checkpoint.pt")
    del optimiser, schedule, token_optimiser, buffer, rows, bits, b, loss
    for prm in trainable:
        prm.grad = None
    torch.cuda.empty_cache()
    for prm in trainable:
        prm.requires_grad_(False)
    for e in extras.values():
        e.eval()
    if cfg["final_eval"]:                       # every dev scene, every part, with fitted tokens
        info["dev"] = evaluate(model, extras, scenes["dev"], seed, steps=cfg["fit_steps"], rows=cfg["fit_rows"])
    metrics.close()
    return info


def checkpoint_of(cfg: dict) -> str:
    """The weights `trained` loads."""
    if cfg["arm"] in POSTHOC and not cfg.get("checkpoint"):
        return str(E069 / f"lmb{cfg['lam']}" / f"{POSTHOC[cfg['arm']]}_seed{int(cfg['seed'])}_80k" / "checkpoint.pt")
    return cfg["checkpoint"]


def trained(cfg: dict):
    """(model, extras) as the arm's checkpoint left them (a post-hoc arm: E069's arm of the seed at 80,000 steps)."""
    arm, lam, seed = cfg["arm"], float(cfg["lam"]), int(cfg["seed"])
    model = fb.codec(lam)
    extras = make_extras(cfg)
    if arm in POSTHOC:
        state = torch.load(checkpoint_of(cfg), map_location="cuda", weights_only=False)
        for s, e in extras.items():
            missing, unexpected = e.load_state_dict(state["extras"][s], strict=False)
            assert not unexpected and all(k.startswith("token_in") for k in missing), (missing, unexpected)
    else:
        state = torch.load(cfg["checkpoint"], map_location="cuda", weights_only=False)
        for s, e in extras.items():
            e.load_state_dict(state["extras"][s])
    for name in TRAINED:
        getattr(model, name).load_state_dict(state["fcgs"][name])
    for prm in list(model.parameters()) + [p for e in extras.values() for p in e.parameters()]:
        prm.requires_grad_(False)
    for e in extras.values():
        e.eval()
    return model, extras


def scene_list(cfg: dict) -> list[Path]:
    """scene_set=dev (E069's 20 dev scenes) or the path of a held-out draw (gsclab.dl3dv_gs_heldout's format,
    relative to the repository); `limit` keeps the first scenes."""
    from .dl3dv_gs_heldout import plys
    from .paths import ROOT

    which = cfg.get("scene_set", "dev")
    scenes = splits()["dev"] if which == "dev" else plys(ROOT / which)
    return scenes[: int(cfg["limit"])] if cfg.get("limit") else scenes


def evaluate_mode(cfg: dict) -> dict:
    model, extras = trained(cfg)
    scenes = scene_list(cfg)
    missing = [str(p) for p in scenes if not p.exists()]
    assert not missing, f"scenes missing: {missing}"
    store = SceneStore(cfg["data.model_path"], cfg, scenes, [checkpoint_of(cfg)])
    return {"arm": cfg["arm"], "lam": float(cfg["lam"]), "seed": int(cfg["seed"]), "scene_set": cfg.get("scene_set"),
            "checkpoint": cfg.get("checkpoint"),
            "scenes": evaluate(model, extras, scenes, int(cfg["seed"]), coded=bool(cfg.get("coded", True)),
                               steps=cfg["fit_steps"], rows=cfg["fit_rows"], store=store),
            "scenes_kept_from_earlier_attempts": store.reused}


def decode_checks(cfg: dict) -> dict:
    """The first part of the first `dev_scenes` dev scenes: tokens fitted and quantised as in the evaluation, then
    every stream coded and decoded with them (fcgs_dict.decode_check; the decoder gets the tokens' integers)."""
    model, extras = trained(cfg)
    out = {}
    for index, ply in enumerate(splits()["dev"][: cfg["dev_scenes"]]):
        xyz, fea, _ = parts_of(ply, device="cpu")
        p = prepare(model, xyz[: fb.STEP].cuda(), fea[: fb.STEP].cuda())
        generator = torch.Generator().manual_seed(77_000_000 + 1000 * index + 100_000 * int(cfg["seed"]))
        with torch.enable_grad():
            tokens = part_tokens(model, p, extras, generator, cfg["fit_steps"], cfg["fit_rows"])
        fixed = {s: FixedToken(extras[s], tokens[s]["values"]) for s in STREAMS}
        out[scene_id(ply)] = decode_check(model, p, fixed)
        del p
        torch.cuda.empty_cache()
    ok = all(v[s]["symbols_equal"] and v[s]["context_equal"] for v in out.values() for s in STREAMS) and \
        all(v["colours_equal"] for v in out.values())
    return {"arm": cfg["arm"], "lam": float(cfg["lam"]), "seed": int(cfg["seed"]), "all_equal": ok, "dev": out}


def main(argv=None) -> int:
    """GSCLAB_GPU_FRACTION caps the process's GPU memory (beside the other queues)."""
    import os

    argv = sys.argv[1:] if argv is None else argv
    fraction = os.environ.get("GSCLAB_GPU_FRACTION")
    if fraction:
        torch.cuda.set_per_process_memory_fraction(float(fraction))
    cfg = load_config(argv[0], argv[1:])
    out = Path(cfg["data.model_path"])
    mode = cfg.get("mode", "train")
    info = {"train": run, "evaluate": evaluate_mode, "decode_check": decode_checks}[mode](cfg)
    (out / "results.json").write_text(json.dumps({"fcgs_token": info}, indent=1))
    (out / "per_view.json").write_text(json.dumps({"fcgs_token": {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
