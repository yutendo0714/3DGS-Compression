"""Probe (E055, docs/experiments/E055_transfer_probe.md): where does shared knowledge stop transferring? Heads of the
entropy model fitted on one representation and applied, unchanged, to another: the same scene's other codec seed
(S1), the same scene from a Scaffold-GS stage learnt again with another seed (S2), other scenes (S3: the other
development scenes; S4: twelve DL3DV scenes), against the head fitted on the target itself (SELF, 2-fold).

Inputs (decodable in a features-first order, standardised by each run's own statistics, which the decoder can compute):
  r(f)  the scene's opacity / cov / color MLPs on the decoded features, 26 fixed directions, distance context 1:
        per slot opacity mean, max, fraction > 0, sigmoid(scale) mean (3), color mean (3); per anchor the mean over
        slots of the three opacity summaries;
  p~    log position scaling minus the log of the scene's median nearest-anchor distance;
  e     the decoded anchors' neighbourhood description (gsclab.models.anchor_geometry, 25 numbers);
  c, f  COSA's context and the decoded features (meaningful only within a scene: the MC reference).
Heads:
  MS  mask, one logit per slot from [p~, every slot's r(f), anchor summaries] (MLP 2 x 64; on S4 also with E034's
      MLP block, DCAE dictionary block, and the dictionary block with its table frozen at random);
  ME  mask, one head shared by every slot (the slot's own r(f) + anchor inputs -> its logit);
  MC  mask from [c, p~, f] (SELF only: how much the scene's own features say);
  GS  Gaussian scaling, PS position scaling, FE features: corrections of COSA's prior B0 (E034's heads) from
      [p~, r(f)], [r(f)] and [e].
Bits: the mask's ideal length (-log2), the others the rANS coder's cost (E034's element_bits); % of the file.
A transferred head is also reported with a calibration refitted on the target (mask: one bias per slot; the others:
one mean shift and one scale-index shift), whose bytes would be sent.
--zero-bias (descriptive, after the 12-06 finding): GS, PS, FE again, with heads started at B0 (E034's Head zeroes
only its output weights, so it starts at B0 plus its output bias) and with E034's start once more (the steps kept,
and a check against the first computation); the reports go to outputs/E055/probe_zero_bias/.

    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer --settings S1 S3
    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer --zero-bias --settings S1 S2 S3 S4
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from ..models.anchor_geometry import describe
from ..paths import OUTPUTS
from .context_headroom import (BATCH, CHECK, LR, Dictionary, Head, Residual, element_bits, extract, relaxed_bits,
                               split)
from .step_oracle import load_model

EXP = "E055"
SCENES = ("counter", "kitchen", "bonsai")
LAMBDAS = ("0.0006", "0.002", "0.008")
DIRECTIONS = 26
MASK_STEPS, STREAM_STEPS = 3000, 2000
POOL_ROWS, POOL_MIN = 160000, 40000      # a pool draws max(POOL_MIN, POOL_ROWS / its runs) anchors per run
DL3DV_SCENES = ("074b65972001df85", "43975facb299a580", "6fbb0354e2b93927", "9689fea83d4cb285", "a9b62a7796b03c59",
                "bc292846ddda1896", "4309efd5678aa6cf", "a06d96bf0e3499f1", "a54a280853ad7f4c", "c3419fd9fafc4e05",
                "797fb920781ea34e", "2624272e8c77dbf4")
LOG2 = math.log(2.0)
STREAM_KEYS = {"gs": "gaussian_scaling", "ps": "position_scaling", "fe": "feat"}


def o3_run(scene: str, lam: str, seed: int) -> Path:
    return OUTPUTS / ("E023" if seed == 0 else "E039") / "mipnerf360" / scene / f"orbit_lmb{lam}_rotsteps_seed{seed}"


def reseeded_run(scene: str) -> Path:
    return OUTPUTS / EXP / "mipnerf360" / scene / "orbit_lmb0.002_rotsteps_sg1_seed0"


def dl3dv_run(scene: str) -> Path:
    return OUTPUTS / EXP / "dl3dv" / scene / "orbit_lmb0.002_rotsteps_seed0"


def report_path(run: Path, zero_bias: bool = False) -> Path:
    """The target's report; --zero-bias keeps its own (no write races with the first probe)."""
    folder = "probe_zero_bias" if zero_bias else "probe"
    return OUTPUTS / EXP / folder / (run.relative_to(OUTPUTS).as_posix().replace("/", "__") + ".json")


# ---------------------------------------------------------------- what a run's decoder has

def standardise(x: torch.Tensor, dims=(0,)) -> torch.Tensor:
    return (x - x.mean(dims, keepdim=True)) / x.std(dims, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def response(model, f: torch.Tensor):
    """Per slot (n, k, 9) and per anchor (n, 3) summaries of the renderer's response to the decoded features."""
    grid = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    dirs = torch.tensor(grid, dtype=f.dtype, device=f.device)
    dirs = dirs / dirs.norm(dim=1, keepdim=True)
    k, n = model.cfg.n_offsets, f.shape[0]
    op_sum, op_max = f.new_zeros(n, k, dtype=torch.float32), f.new_full((n, k), -2.0, dtype=torch.float32)
    op_pos = f.new_zeros(n, k, dtype=torch.float32)
    sc_sum, co_sum = f.new_zeros(n, k, 3, dtype=torch.float32), f.new_zeros(n, k, 3, dtype=torch.float32)
    distance = torch.ones(n, 1, dtype=f.dtype, device=f.device)
    for d in dirs:
        fv = torch.cat([f, d.expand(n, 3)], 1)
        fvd = torch.cat([fv, distance], 1)
        op = model.mlp_opacity(fvd if model.cfg.add_opacity_dist else fv).float()
        op_sum += op
        op_max = torch.maximum(op_max, op)
        op_pos += (op > 0).float()
        cov = model.mlp_cov(fvd if model.cfg.add_cov_dist else fv).float().reshape(n, k, 7)
        sc_sum += torch.sigmoid(cov[:, :, :3])
        co_sum += model.mlp_color(fvd if model.cfg.add_color_dist else fv).float().reshape(n, k, 3)
    D = float(len(dirs))
    slot = torch.cat([(op_sum / D)[..., None], op_max[..., None], (op_pos / D)[..., None], sc_sum / D, co_sum / D], 2)
    anchor = torch.stack([(op_sum / D).mean(1), op_max.mean(1), (op_pos / D).mean(1)], 1)
    return slot, anchor


def representation(run: Path) -> dict:
    """Everything the heads read for one run, on the CPU."""
    data = extract(run)
    _, model = load_model(run)
    dtype = next(model.mlp_opacity.parameters()).dtype
    slot, anchor = response(model, data["f"].to(dtype))
    world = model.anchor.detach().float().cpu().numpy()
    nearest, _ = cKDTree(world).query(world, k=2)
    p = data["p"].float() - math.log(float(np.median(nearest[:, 1])))
    n, k = slot.shape[:2]
    r = torch.cat([slot.reshape(n, -1), anchor], 1)
    e = describe(data["voxel"].cpu())
    me = torch.cat([slot, torch.cat([p, anchor], 1)[:, None].expand(n, k, 4)], 2)
    me = standardise(me.reshape(-1, me.shape[2])).reshape(n, k, -1)
    ledger = json.loads((run / "ledger.json").read_text())
    streams = {name: {key: value.cpu() if torch.is_tensor(value) else value for key, value in data["streams"][name].items()}
               for name in ("gaussian_scaling", "position_scaling", "feat")}
    out = {
        "run": run, "m": data["m"].float().cpu(), "fold": split(data["voxel"]).cpu(),
        "ms": standardise(torch.cat([p, r], 1)).cpu(), "me": me.cpu(),
        "mc": standardise(torch.cat([data["c"], p, data["f"]], 1)).cpu(),
        "gs": standardise(torch.cat([p, r], 1)).cpu(), "ps": standardise(r).cpu(), "fe": standardise(e.float()).cpu(),
        "streams": streams, "file_bits": 8 * ledger["total"], "ledger_mask_bits": 8 * ledger["offset_mask"],
    }
    del model, data
    torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------- mask heads

class SlotHead(nn.Module):
    """ME: one head for every slot (b, k, w) -> (b, k); the slots' order does not matter."""

    def __init__(self, width: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class MaskHead(nn.Module):
    """MS / MC: [anchor inputs] -> one logit per slot, with an optional block before the MLP (E034's blocks)."""

    def __init__(self, width: int, slots: int, block: str | None = None):
        super().__init__()
        self.block = nn.Identity()
        if block in ("dict", "dict_frozen"):
            self.block = Dictionary(width)
            if block == "dict_frozen":
                self.block.table.requires_grad_(False)
        elif block == "residual":
            self.block = Residual(width)
        self.net = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, slots))

    def forward(self, x):
        return self.net(self.block(x))


def train_mask(x: torch.Tensor, m: torch.Tensor, kind: str, block=None, steps=MASK_STEPS, seed=0) -> nn.Module:
    torch.manual_seed(seed)
    head = (SlotHead(x.shape[2]) if kind == "me" else MaskHead(x.shape[1], m.shape[1], block)).cuda()
    optimiser = torch.optim.Adam([q for q in head.parameters() if q.requires_grad], lr=2e-3)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, x.shape[0], (8192,), generator=generator)
        loss = nn.functional.binary_cross_entropy_with_logits(head(x[idx].cuda()), m[idx].cuda())
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
    return head.eval()


@torch.no_grad()
def mask_logits(head, x: torch.Tensor) -> torch.Tensor:
    return torch.cat([head(chunk.cuda()).float() for chunk in x.split(65536)])


def mask_bits(logits: torch.Tensor, m: torch.Tensor, bias=None) -> float:
    m = m.cuda()
    logits = logits if bias is None else logits + bias
    return nn.functional.binary_cross_entropy_with_logits(logits, m, reduction="sum").item() / LOG2


def slot_bias(logits: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """The per-slot logit shift that minimises the target's bits (10 numbers, sent)."""
    bias = torch.zeros(m.shape[1], device="cuda", requires_grad=True)
    optimiser = torch.optim.LBFGS([bias], max_iter=60)
    m = m.cuda()

    def closure():
        optimiser.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(logits + bias, m)
        loss.backward()
        return loss

    optimiser.step(closure)
    return bias.detach()


# ---------------------------------------------------------------- B0-correction heads (E034's, fitted on pools)

def fit_correction(x: torch.Tensor, stream: dict, steps=STREAM_STEPS, seed=0, zero_bias=False, kept=None):
    """E034's correction head (mean = B0 + d_mean, index = B0 + d_index) fitted on all rows of `x` (a tenth held out
    for early stopping on the coder's bits); returns the head and the inputs' standardisation.
    E034's Head zeroes only its output layer's weights, so it starts at B0 plus its output bias (PyTorch's default,
    U(+-1/8) here), not at B0 (found 12-06). zero_bias also zeroes that bias, so that the head starts at B0; the other
    initial weights and the batches are the same. `kept` (a list) gets the step of the head kept (0: the start)."""
    torch.manual_seed(seed)
    target, coded, mean0, index0 = (stream[k].cuda() for k in ("target", "coded", "mean0", "index0"))
    x = x.cuda()
    head = Head(x.shape[1], target.shape[1], 64, 2, None).cuda()
    if zero_bias:
        nn.init.zeros_(head.out.bias)
    optimiser = torch.optim.Adam(head.parameters(), lr=LR)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=LR, total_steps=steps)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    order = torch.randperm(x.shape[0], device="cuda", generator=generator)
    held, fit = order[: x.shape[0] // 10], order[x.shape[0] // 10:]

    @torch.no_grad()
    def bits(rows):
        total = 0.0
        for chunk in rows.split(65536):
            d_mean, d_index = head(x[chunk])
            b = element_bits(target[chunk], mean0[chunk] + d_mean, index0[chunk] + d_index)
            total += b[coded[chunk]].double().sum().item()
        return total

    best, state, best_step = bits(held), {k: v.clone() for k, v in head.state_dict().items()}, 0
    for step in range(1, steps + 1):
        batch = fit[torch.randint(len(fit), (BATCH,), device="cuda", generator=generator)]
        d_mean, d_index = head(x[batch])
        noise = torch.rand(d_mean.shape, device="cuda", generator=generator) - 0.5
        loss = relaxed_bits(target[batch], mean0[batch] + d_mean, index0[batch] + d_index, coded[batch].float(), noise)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        optimiser.step()
        schedule.step()
        if step % CHECK == 0 or step == steps:
            held_bits = bits(held)
            if held_bits < best:
                best, state, best_step = held_bits, {k: v.clone() for k, v in head.state_dict().items()}, step
    head.load_state_dict(state)
    if kept is not None:
        kept.append(best_step)
    return head.eval()


@torch.no_grad()
def correction_bits(head, x: torch.Tensor, stream: dict, shift=(0.0, 0.0), rows=None) -> float:
    target, coded, mean0, index0 = (stream[k] for k in ("target", "coded", "mean0", "index0"))
    rows = torch.arange(x.shape[0]) if rows is None else rows.nonzero()[:, 0]
    total = 0.0
    for chunk in rows.split(65536):
        d_mean, d_index = head(x[chunk].cuda())
        b = element_bits(target[chunk].cuda(), mean0[chunk].cuda() + d_mean + shift[0],
                         index0[chunk].cuda() + d_index + shift[1])
        total += b[coded[chunk].cuda()].double().sum().item()
    return total


def best_shift(head, x: torch.Tensor, stream: dict) -> tuple[float, float]:
    """The (mean, index) shift with the fewest target bits on a coarse grid (2 numbers, sent)."""
    best = (correction_bits(head, x, stream), (0.0, 0.0))
    for dm in (-0.5, -0.25, 0.0, 0.25, 0.5):
        for di in (-2.0, -1.0, 0.0, 1.0, 2.0):
            if (dm, di) != (0.0, 0.0):
                b = correction_bits(head, x, stream, (dm, di))
                if b < best[0]:
                    best = (b, (dm, di))
    return best[1]


# ---------------------------------------------------------------- one target

def subsample(rep: dict, count: int = POOL_ROWS, seed: int = 0) -> torch.Tensor:
    n = rep["m"].shape[0]
    generator = torch.Generator().manual_seed(seed)
    return torch.randperm(n, generator=generator)[: min(n, count)]


def pool(reps: list[dict], key: str):
    """The pooled rows of already-pooled runs (see `pooled`)."""
    x = torch.cat([r[key] for r in reps])
    if key in ("ms", "me", "mc"):
        return x, torch.cat([r["m"] for r in reps])
    name = STREAM_KEYS[key]
    return x, {k: torch.cat([r["streams"][name][k] for r in reps]) for k in ("target", "coded", "mean0", "index0")}



def self_bits(rep: dict) -> dict:
    """SELF: every head fitted on one fold of the target and coding the other."""
    out, fold = {}, rep["fold"]
    for key in ("ms", "me", "mc"):
        logits = torch.zeros_like(rep["m"]).cuda()
        for f in (fold, ~fold):
            head = train_mask(rep[key][f], rep["m"][f], key)
            logits[(~f).nonzero()[:, 0].cuda()] = mask_logits(head, rep[key][~f])
        out[key] = mask_bits(logits, rep["m"])
    for key, name in STREAM_KEYS.items():
        stream = rep["streams"][name]
        out[key] = sum(correction_bits(fit_correction(rep[key][f], {k: v[f] for k, v in stream.items()
                                                                     if torch.is_tensor(v)}), rep[key], stream, rows=~f)
                       for f in (fold, ~fold))
        out[key + "_b0"] = correction_bits(lambda x: (torch.zeros(x.shape[0], stream["target"].shape[1], device="cuda"),) * 2,
                                           rep[key], stream)
    return out


def transfer_bits(rep: dict, sources: list[dict], blocks=(None,)) -> dict:
    """Heads fitted on `sources` (pooled), applied to `rep` unchanged and with the refitted calibration."""
    out = {}
    for key in ("ms", "me"):
        x, m = pool(sources, key)
        for block in (blocks if key == "ms" else (None,)):
            head = train_mask(x, m, key, block)
            logits = mask_logits(head, rep[key])
            name = key if block is None else f"{key}_{block}"
            out[name] = mask_bits(logits, rep["m"])
            out[name + "_calibrated"] = mask_bits(logits, rep["m"], slot_bias(logits, rep["m"]))
    for key, name in STREAM_KEYS.items():
        x, stream = pool(sources, key)
        head = fit_correction(x, stream)
        out[key] = correction_bits(head, rep[key], rep["streams"][name])
        out[key + "_calibrated"] = correction_bits(head, rep[key], rep["streams"][name],
                                                   best_shift(head, rep[key], rep["streams"][name]))
    return out


def as_percent(bits: dict, file_bits: float) -> dict:
    return {k: round(100.0 * v / file_bits, 4) for k, v in bits.items()}


# ---------------------------------------------------------------- GS, PS, FE again: heads started at B0 (12-06)

STARTS = {"b0": True, "e034": False}       # zero_bias: started at B0 / E034's start (B0 plus the output bias) again


def corrections_self(rep: dict) -> dict:
    """SELF (2-fold) of GS, PS, FE for both starts, in % of the file, and the steps kept (two folds per head)."""
    out, fold = {}, rep["fold"]
    for start, zero_bias in STARTS.items():
        bits, steps = {}, {}
        for key, name in STREAM_KEYS.items():
            stream, kept = rep["streams"][name], []
            bits[key] = sum(correction_bits(fit_correction(rep[key][f], {k: v[f] for k, v in stream.items()
                                                                         if torch.is_tensor(v)},
                                                           zero_bias=zero_bias, kept=kept), rep[key], stream, rows=~f)
                            for f in (fold, ~fold))
            steps[key] = kept
        out[start], out[start + "_steps"] = as_percent(bits, rep["file_bits"]), steps
    return out


def corrections_moved(rep: dict, sources: list[dict]) -> dict:
    """GS, PS, FE heads fitted on `sources` (pooled) for both starts, applied unchanged and with the refitted
    calibration (as transfer_bits), in % of the file, and the step kept."""
    out = {}
    for start, zero_bias in STARTS.items():
        bits, steps = {}, {}
        for key, name in STREAM_KEYS.items():
            x, stream = pool(sources, key)
            kept = []
            head = fit_correction(x, stream, zero_bias=zero_bias, kept=kept)
            bits[key] = correction_bits(head, rep[key], rep["streams"][name])
            bits[key + "_calibrated"] = correction_bits(head, rep[key], rep["streams"][name],
                                                        best_shift(head, rep[key], rep["streams"][name]))
            steps[key] = kept
        out[start], out[start + "_steps"] = as_percent(bits, rep["file_bits"]), steps
    return out


# ---------------------------------------------------------------- settings

def settings(names) -> list[tuple[str, Path, list[Path]]]:
    """(setting, target run, source runs) for the requested settings, the targets whose runs exist."""
    jobs = []
    for name in names:
        for scene in SCENES:
            for j, lam in enumerate(LAMBDAS):
                for seed in (0, 1):
                    target = o3_run(scene, lam, seed)
                    if name == "S1":
                        sources = [o3_run(scene, lam, 1 - seed)]
                    elif name == "S2":
                        if lam != "0.002" or seed != 0:
                            continue
                        sources = [reseeded_run(scene)]
                    elif name == "S3":
                        sources = [o3_run(s, lam, q) for s in SCENES if s != scene for q in (0, 1)]
                    else:
                        sources = [dl3dv_run(s) for s in DL3DV_SCENES]
                    if all((r / "results.json").exists() for r in (target, *sources)):
                        jobs.append((name, target, sources))
                    if name == "S2" and (reseeded_run(scene) / "results.json").exists():
                        jobs.append(("S2r", reseeded_run(scene), [target]))          # the other direction
    return jobs


def pooled(rep: dict, count: int = POOL_ROWS, seed: int = 0) -> dict:
    """The rows a pool keeps of one run (`count` drawn with a fixed generator)."""
    rows = subsample(rep, count, seed)
    out = {key: rep[key][rows] for key in ("m", "ms", "me", "mc", "gs", "ps", "fe")}
    out["streams"] = {name: {k: v[rows] for k, v in stream.items() if torch.is_tensor(v)}
                      for name, stream in rep["streams"].items()}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="+", default=["S1", "S3"], choices=["S1", "S2", "S3", "S4"])
    parser.add_argument("--only", default="", help="targets whose path contains this text (a check)")
    parser.add_argument("--zero-bias", action="store_true",
                        help="GS, PS, FE only, again, with heads started at B0 and with E034's start (its steps kept "
                             "and a check against the first computation), in outputs/E055/probe_zero_bias/")
    args = parser.parse_args(argv)
    full: dict[Path, dict] = {}
    small: dict[tuple, dict] = {}

    def target_rep(run: Path) -> dict:
        if run not in full:
            full.clear()                                         # one full representation at a time (CPU memory)
            full[run] = representation(run)
        return full[run]

    def source_rep(run: Path, count: int) -> dict:
        key = (run, count)
        if key not in small:
            small[key] = pooled(full[run], count) if run in full else pooled(representation(run), count)
        return small[key]

    for name, target, sources in settings(args.settings):
        if args.only and args.only not in str(target):
            continue
        path = report_path(target, args.zero_bias)
        report = json.loads(path.read_text()) if path.exists() else {"run": str(target.relative_to(OUTPUTS))}
        if args.zero_bias:
            if name in report:
                continue
            t0 = time.time()
            if "self" not in report:
                report["self"] = corrections_self(target_rep(target))
            count = max(POOL_MIN, POOL_ROWS // len(sources))
            source_reps = [source_rep(s, count) for s in sources]
            report[name] = {"sources": [str(s.relative_to(OUTPUTS)) for s in sources],
                            **corrections_moved(target_rep(target), source_reps)}
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(report, indent=1))
            print(f"[transfer] zero bias {name} {target.relative_to(OUTPUTS)}: {time.time() - t0:.0f} s", flush=True)
            continue
        if name in report:
            continue
        t0 = time.time()
        r = target_rep(target)
        if "self" not in report:
            report["ledger_mask"] = round(100.0 * r["ledger_mask_bits"] / r["file_bits"], 4)
            report["self"] = as_percent(self_bits(r), r["file_bits"])
        blocks = (None, "residual", "dict", "dict_frozen") if name == "S4" else (None,)
        count = max(POOL_MIN, POOL_ROWS // len(sources))       # S1, S2: one whole run; S3: 4 x 40k; S4: 12 x 40k
        source_reps = [source_rep(s, count) for s in sources]
        r = target_rep(target)
        report[name] = {"sources": [str(s.relative_to(OUTPUTS)) for s in sources],
                        **as_percent(transfer_bits(r, source_reps, blocks), r["file_bits"])}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1))
        print(f"[transfer] {name} {target.relative_to(OUTPUTS)}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
