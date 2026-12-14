"""E075 (docs/experiments/E075_fcgs_scene_adaptation_room.md): how much room for a per-scene (per-part) adjustment
remains on top of FCGS's probability model as released (F0) and as E069's FM (the shared extra component, lambda 4e-4,
seed 0, 80,000 steps). Descriptive. E069's 20 dev scenes, each scene's first part; per stream two disjoint row sets
A and B (32,768 rows each, or half the stream's rows each when fewer) drawn with the scene's own torch generator
(seeded 75,000 + the scene's index in the dev list), stream by stream in order: the same rows for both bases.
Adjustments, fitted on A (Adam, all of A's rows each step, the gradient accumulated over chunks; from the identity):
  S   per channel: a shift of every component's mean, a factor exp(.) on every component's scale, a bias on each
      component's logit: C x (2 + K) numbers; on F0 and FM;
  T   one vector added to the extra component's first layer's output (width 256): a stand-in for a scene token
      through a learnt projection; FM only;
  C   the whole extra component fitted again on the scene, at learning rates 1e-4 and 1e-3 (an upper bound of a
      per-scene adjustment, not a design); FM only.
Measured: the ideal bits (gsclab.fcgs_entropy.mixture_bits) on A and on B, before and after. The part's whole stream
is estimated as the stream's rows times the base model's mean bits per row on A and B (random rows), for the side
information's share.

    python -m gsclab.capped --gpu-fraction 0.165 --threads 4 --report-peak gsclab.probes.fcgs_scene_adapt \
        outputs/E075 [--scenes 20] [--rows 32768] [--steps 300]
Writes <out>/<base>_<scene 12>.json for every base and scene (skips those present).
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
import yaml
from torch import nn

from ..fcgs_dict import STREAMS, _rows, fcgs_components
from ..fcgs_entropy import Grids, mixture_bits, prepare
from ..fcgs_train import parts_of, scene_id, splits, trained
from ..paths import OUTPUTS, ROOT

E069 = OUTPUTS / "E069" / "lmb0.0004"
CONFIG = ROOT / "configs" / "fcgs" / "e069.yaml"
LAM = 0.0004
SEED = 75
ROWS = 32768
STEPS = 300
CHUNK = 8192
LR_S, LR_T, LR_C = 1e-2, 1e-2, (1e-4, 1e-3)
BASES = ("F0", "FM")


def base_model(name: str):
    """(model, extras) of a base: F0 (FCGS as released) or E069's FM (lambda 4e-4, seed 0, 80,000 steps)."""
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg.update(arm=name, lam=LAM, seed=0, checkpoint=str(E069 / "FM_seed0_80k" / "checkpoint.pt"))
    return trained(cfg)


@torch.no_grad()
def draw(model, p: dict, stream: str, generator: torch.Generator, rows: int) -> tuple[dict, dict, int]:
    """Two disjoint random row sets of a stream (A, B) with their spatial contexts, and the stream's row count."""
    grids = Grids(model, p, stream)
    n = grids.n
    take = min(rows, n // 2)
    perm = torch.randperm(n, generator=generator)
    out = []
    for idx in (perm[:take], perm[take: 2 * take]):
        idx = idx.to(grids.xyz.device)
        out.append(_rows(p, stream, grids, idx, grids.context(idx)))
    del grids
    return out[0], out[1], n


@torch.no_grad()
def fixed_components(model, stream: str, r: dict) -> list[tuple]:
    return [tuple(t.detach() for t in c) for c in fcgs_components(model, stream, r)]


def pieces(r: dict, comps: list, chunk: int = CHUNK):
    """(rows, components) chunk by chunk."""
    n = r["x"].shape[0]
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        yield {k: v[sl] for k, v in r.items()}, [tuple(t[sl] for t in c) for c in comps]


def bits(r: dict, comps: list, extra: nn.Module | None = None, s: dict | None = None) -> torch.Tensor:
    """Ideal bits of rows r under FCGS's components (fixed), the extra component (if any) and adjustment S (if any)."""
    comps = list(comps)
    if extra is not None:
        comps.append(extra(r))
    means, scales, logits = ([c[i] for c in comps] for i in range(3))
    if s is not None:
        means = [m + s["b"] for m in means]
        scales = [sc * torch.exp(s["a"]) for sc in scales]
        logits = [lg + s["l"][k] for k, lg in enumerate(logits)]
    return mixture_bits(r["x"], means, scales, logits, r["q"]).sum()


def total_bits(r: dict, comps: list, extra=None, s=None) -> float:
    with torch.no_grad():
        return sum(bits(rr, cc, extra, s).item() for rr, cc in pieces(r, comps))


def fit(r: dict, comps: list, params: list, steps: int, lr: float, extra=None, s=None) -> list[float]:
    """Adam on `params`, the gradient of the mean bits per row of all of r accumulated over chunks; the curve."""
    optimiser = torch.optim.Adam(params, lr=lr)
    n = r["x"].shape[0]
    curve = []
    for step in range(steps):
        optimiser.zero_grad(set_to_none=True)
        total = 0.0
        for rr, cc in pieces(r, comps):
            loss = bits(rr, cc, extra, s) / n
            loss.backward()
            total += loss.item()
        optimiser.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total, 5))
    return curve


class Shifted(nn.Module):
    """A layer whose output gets one learnt vector added (adjustment T)."""

    def __init__(self, layer: nn.Linear):
        super().__init__()
        self.layer = layer
        self.shift = nn.Parameter(torch.zeros(layer.out_features, device=layer.weight.device))

    def forward(self, q):
        return self.layer(q) + self.shift


def frozen_copy(extra: nn.Module) -> nn.Module:
    out = copy.deepcopy(extra)
    for prm in out.parameters():
        prm.requires_grad_(False)
    return out


def adjust_stream(r_a: dict, r_b: dict, comps_a: list, comps_b: list, extra: nn.Module | None, steps: int) -> dict:
    """The base and each adjustment's bits on A and B (and the numbers each adjustment sends)."""
    channels = r_a["x"].shape[1]
    k = len(comps_a) + (extra is not None)
    out = {"base": {"A": total_bits(r_a, comps_a, extra), "B": total_bits(r_b, comps_b, extra), "params": 0}}
    dev = r_a["x"].device
    s = {"a": torch.zeros(channels, device=dev, requires_grad=True),
         "b": torch.zeros(channels, device=dev, requires_grad=True),
         "l": torch.zeros(k, channels, device=dev, requires_grad=True)}
    curve = fit(r_a, comps_a, list(s.values()), steps, LR_S, extra, s)
    s = {key: v.detach() for key, v in s.items()}
    out["S"] = {"A": total_bits(r_a, comps_a, extra, s), "B": total_bits(r_b, comps_b, extra, s),
                "params": channels * (2 + k), "curve": curve}
    if extra is None:
        return out
    shifted = frozen_copy(extra)
    shifted.inp = Shifted(shifted.inp)
    curve = fit(r_a, comps_a, [shifted.inp.shift], steps, LR_T, shifted)
    out["T"] = {"A": total_bits(r_a, comps_a, shifted), "B": total_bits(r_b, comps_b, shifted),
                "params": shifted.inp.shift.numel(), "curve": curve}
    for lr in LR_C:
        refit = copy.deepcopy(extra)
        trainable = [prm for prm in refit.parameters()]
        for prm in trainable:
            prm.requires_grad_(True)
        if getattr(refit.read, "table", None) is not None and not refit.read.table.requires_grad:
            trainable = [prm for prm in trainable if prm is not refit.read.table]
        curve = fit(r_a, comps_a, trainable, steps, lr, refit)
        refit.eval()
        for prm in refit.parameters():
            prm.requires_grad_(False)
        out[f"C{lr:g}"] = {"A": total_bits(r_a, comps_a, refit), "B": total_bits(r_b, comps_b, refit),
                           "params": sum(prm.numel() for prm in trainable), "curve": curve}
        del refit
    return out


def scene_report(base: str, model, extras: dict, ply: Path, generator: torch.Generator, rows: int, steps: int) -> dict:
    t0 = time.time()
    xyz, fea, _ = parts_of(ply, device="cpu")
    first = slice(0, 1_000_000)
    p = prepare(model, xyz[first].cuda(), fea[first].cuda())
    drawn = {s: draw(model, p, s, generator, rows) for s in STREAMS}
    gaussians = p["n"]
    del p
    torch.cuda.empty_cache()
    report = {"base": base, "scene": scene_id(ply), "gaussians": gaussians, "streams": {}}
    for s in STREAMS:
        r_a, r_b, n = drawn[s]
        comps_a, comps_b = fixed_components(model, s, r_a), fixed_components(model, s, r_b)
        extra = frozen_copy(extras[s]) if s in extras else None
        out = adjust_stream(r_a, r_b, comps_a, comps_b, extra, steps)
        rows_a, rows_b = r_a["x"].shape[0], r_b["x"].shape[0]
        out["rows"] = {"A": rows_a, "B": rows_b, "part": n}
        out["part_bits_estimate"] = n * (out["base"]["A"] + out["base"]["B"]) / (rows_a + rows_b)
        report["streams"][s] = out
        del comps_a, comps_b, extra
        torch.cuda.empty_cache()
    report["seconds"] = round(time.time() - t0, 1)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--bases", nargs="+", default=list(BASES))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    scenes = splits()["dev"][: args.scenes]
    for base in args.bases:
        model, extras = base_model(base)
        for index, ply in enumerate(scenes):
            path = args.out / f"{base}_{scene_id(ply)[:12]}.json"
            if path.exists():
                continue
            generator = torch.Generator().manual_seed(SEED * 1000 + index)   # the same rows for every base
            report = scene_report(base, model, extras, ply, generator, args.rows, args.steps)
            path.write_text(json.dumps(report, indent=1))
            print(f"[E075] {base} {scene_id(ply)[:12]}: {report['seconds']} s", flush=True)
        del model, extras
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
