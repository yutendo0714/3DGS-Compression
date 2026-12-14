"""E076 (docs/experiments/E076_fcgs_shape_room.md): how many bits a monotone correction of the predicted
distribution's shape, learnt across scenes, saves on other scenes -- on FCGS as released (F0) and on E069's FM
(lambda 4e-4, seed 0, 80,000 steps). Descriptive; the room of hypothesis H-C (a shared dictionary of distribution
shapes) before anything is trained.

Per stream, 16,384 random rows of each of E069's 20 dev scenes' first part (the scene's own generator, seeded
76,000 + its dev index; the same rows for both bases). For every symbol, the base mixture's CDF at the ends of its
bin, u_lo = F(x - q/2) and u_hi = F(x + q/2), in float64; the base bits -log2(max(u_hi - u_lo, 1e-9)). A correction
G (monotone, G(0) = 0, G(1) = 1) is piecewise linear in u on the knots 0, sigmoid(t) for 33 t evenly in [-10, 10],
and 1 (34 intervals; softmax weights, the identity at the start); the corrected mass is G(u_hi) - G(u_lo). Cells
(all shared across scenes):
  R0  stream x channel
  R1  stream x channel x spread bin (the mixture's standard deviation over q; edges 0.25 .. 16, 8 bins)
  R2  R1 x the heaviest component (the mixture weight's argmax: spatial, hyperprior[, channel][, extra])
Cells with fewer than 2,000 symbols on the fitting side stay the identity. Two folds of scenes (the dev list's first
and second ten): fitted on one fold's rows (Adam, lr 0.05, 300 steps, all rows each step), measured on the other.

    python -m gsclab.capped --gpu-fraction 0.124 --threads 4 --report-peak gsclab.probes.fcgs_shape_room \\
        outputs/E076 [--scenes 20] [--rows 16384] [--steps 300]
Writes <out>/cache/<base>_<scene 12>.pt (the symbols' ends; skipped when present) and <out>/<base>.json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..fcgs_dict import STREAMS, _rows
from ..fcgs_entropy import Grids, mixture_bits, prepare
from ..fcgs_train import parts_of, scene_id, splits
from .fcgs_scene_adapt import base_model, fixed_components

ROWS = 16384
SEED = 76
STEPS = 300
LR = 0.05
N_MIN = 2000
SPREAD_EDGES = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
BINS = len(SPREAD_EDGES) + 1
FAMILIES = ("R0", "R1", "R2")
BASES = ("F0", "FM")
FLOOR = 1e-9
CHUNK = 1 << 22


def knots(device=None) -> torch.Tensor:
    """0 < sigmoid(t_1) < ... < sigmoid(t_33) < 1, t evenly in [-10, 10] (float64): 35 knots, 34 intervals."""
    inner = torch.sigmoid(torch.linspace(-10.0, 10.0, 33, dtype=torch.float64))
    return torch.cat([torch.zeros(1, dtype=torch.float64), inner, torch.ones(1, dtype=torch.float64)]).to(device)


@torch.no_grad()
def symbol_ends(comps: list, x: torch.Tensor, q: torch.Tensor, rows: int = 2048) -> dict:
    """Per symbol: the mixture CDF at the bin's ends (float64), the spread bin and the heaviest component; on the
    CPU, computed `rows` rows at a time."""
    edges = torch.tensor(SPREAD_EDGES, dtype=torch.float64, device=x.device)
    out = {"u_lo": [], "u_hi": [], "bin": [], "heaviest": []}
    for i in range(0, x.shape[0], rows):
        sl = slice(i, i + rows)
        means = torch.stack([c[0][sl] for c in comps], -1).double()
        scales = torch.stack([c[1][sl] for c in comps], -1).double().clamp_min(1e-9)
        w = torch.softmax(torch.stack([c[2][sl] for c in comps], -1).double(), -1)
        xx, qq = x[sl].double().unsqueeze(-1), q[sl].double().unsqueeze(-1)
        out["u_lo"].append((w * torch.special.ndtr((xx - 0.5 * qq - means) / scales)).sum(-1).cpu())
        out["u_hi"].append((w * torch.special.ndtr((xx + 0.5 * qq - means) / scales)).sum(-1).cpu())
        m = (w * means).sum(-1)
        var = ((w * (scales ** 2 + means ** 2)).sum(-1) - m ** 2).clamp_min(0)
        out["bin"].append(torch.bucketize(var.sqrt() / q[sl].double(), edges).to(torch.uint8).cpu())
        out["heaviest"].append(w.argmax(-1).to(torch.uint8).cpu())
    return {k: torch.cat(v) for k, v in out.items()}


def base_bits(u_lo: torch.Tensor, u_hi: torch.Tensor) -> torch.Tensor:
    return -torch.log2(torch.clamp(u_hi - u_lo, min=FLOOR))


@torch.no_grad()
def scene_ends(model, extras: dict, ply: Path, generator: torch.Generator, rows: int) -> dict:
    """Per stream: the drawn symbols' ends (CPU), the part's row count, and FCGS's own (float32) bits of the rows."""
    xyz, fea, _ = parts_of(ply, device="cpu")
    first = slice(0, 1_000_000)
    p = prepare(model, xyz[first].cuda(), fea[first].cuda())
    out = {"gaussians": p["n"], "streams": {}}
    for s in STREAMS:
        grids = Grids(model, p, s)
        n = grids.n
        idx = torch.randperm(n, generator=generator)[: min(rows, n)].to(grids.xyz.device)
        r = _rows(p, s, grids, idx, grids.context(idx))
        del grids
        comps = fixed_components(model, s, r)
        if s in extras:
            comps.append(tuple(t.detach() for t in extras[s](r)))
        means, scales, logits = ([c[i] for c in comps] for i in range(3))
        fcgs = mixture_bits(r["x"], means, scales, logits, r["q"]).double().sum().item()
        ends = symbol_ends(comps, r["x"], r["q"])
        out["streams"][s] = {"part_rows": n, "fcgs_bits": fcgs, "components": len(comps), **ends}
        del r, comps, ends
        torch.cuda.empty_cache()
    del p
    torch.cuda.empty_cache()
    return out


def cells(family: str, bins: torch.Tensor, heaviest: torch.Tensor, components: int) -> tuple[torch.Tensor, int]:
    """Each symbol's cell index (int64, same shape as bins: [rows, channels]) and the number of cells."""
    channels = bins.shape[-1]
    ch = torch.arange(channels, device=bins.device).expand_as(bins)
    if family == "R0":
        return ch, channels
    if family == "R1":
        return ch * BINS + bins.long(), channels * BINS
    if family == "R2":
        return (ch * BINS + bins.long()) * components + heaviest.long(), channels * BINS * components
    raise ValueError(family)


class Correction:
    """A monotone piecewise-linear G on [0, 1] per cell (softmax weights of the intervals; the identity at the
    start)."""

    def __init__(self, n_cells: int, device=None):
        self.knots = knots(device)
        self.widths = self.knots[1:] - self.knots[:-1]
        self.theta = self.widths.log().expand(n_cells, -1).clone().requires_grad_(True)
        self.fitted = torch.zeros(n_cells, dtype=torch.bool, device=device)

    def place(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The interval of u (uint8) and u's place in it (float64); computed once per symbol (the knots are fixed)."""
        j = (torch.searchsorted(self.knots, u.contiguous(), right=True) - 1).clamp(0, self.widths.numel() - 1)
        return j.to(torch.uint8), (u - self.knots[j]) / self.widths[j]

    def mass(self, chunk: tuple) -> torch.Tensor:
        cell, j_lo, f_lo, j_hi, f_hi = chunk
        p = torch.softmax(self.theta, -1)
        before = (torch.cumsum(p, -1) - p).reshape(-1)
        p = p.reshape(-1)
        width = self.widths.numel()
        lo = cell.long() * width + j_lo.long()
        hi = cell.long() * width + j_hi.long()
        return before[hi] + p[hi] * f_hi - before[lo] - p[lo] * f_lo

    def reset_unfitted(self):
        with torch.no_grad():
            self.theta[~self.fitted] = self.widths.log()


def chunks_of(stream_data: list[dict], family: str, device,
              split_wide: bool = False) -> tuple[list[tuple], int, dict]:
    """The symbols of a list of scenes' stream data as chunks on `device`: (cell int32, interval and place of
    u_lo, interval and place of u_hi); the number of cells; and, with `split_wide`, the symbols whose bin spans
    every interval (u_lo in the first, u_hi in the last: near-certain symbols, 94 % of fea's) kept out of the chunks
    and summed per cell instead: {"count", "lo": the sum of their places of u_lo, "hi": the sum of 1 - their places
    of u_hi}."""
    g = Correction(1, device)
    last = g.widths.numel() - 1
    out, n_cells, wide = [], None, None
    for d in stream_data:
        c, n_cells = cells(family, d["bin"], d["heaviest"], d["components"])
        if wide is None:
            wide = {k: torch.zeros(n_cells, dtype=torch.float64, device=device) for k in ("count", "lo", "hi")}
        lo, hi, c = d["u_lo"].reshape(-1), d["u_hi"].reshape(-1), c.reshape(-1)
        for i in range(0, lo.numel(), CHUNK):
            sl = slice(i, i + CHUNK)
            cell = c[sl].to(device, torch.int32)
            j_lo, f_lo = g.place(lo[sl].to(device))
            j_hi, f_hi = g.place(hi[sl].to(device))
            if split_wide:
                w = (j_lo == 0) & (j_hi == last)
                wide["count"] += torch.bincount(cell[w].long(), minlength=n_cells).double()
                wide["lo"] += torch.bincount(cell[w].long(), weights=f_lo[w], minlength=n_cells)
                wide["hi"] += torch.bincount(cell[w].long(), weights=1.0 - f_hi[w], minlength=n_cells)
                keep = ~w
                cell, j_lo, f_lo, j_hi, f_hi = cell[keep], j_lo[keep], f_lo[keep], j_hi[keep], f_hi[keep]
            if cell.numel():
                out.append((cell, j_lo, f_lo, j_hi, f_hi))
    return out, n_cells, wide


def corrected_bits(g: Correction, chunks: list[tuple]) -> float:
    with torch.no_grad():
        return sum(-torch.log2(torch.clamp(g.mass(ch), min=FLOOR)).sum().item() for ch in chunks)


@torch.no_grad()
def gradient(g: Correction, chunks: list[tuple], wide: dict) -> tuple[torch.Tensor, float]:
    """The gradient of the summed bits (in nats) with respect to the weights' logits, and the summed bits (log2):
    by hand (scatter sums instead of autograd: about three times faster). The wide symbols' bits enter to first
    order: -ln(1 - x) = x for x = p_first * place_lo + p_last * (1 - place_hi) <= p_first + p_last (their error is
    of order x^2; only the fit uses it, the measurement counts every symbol exactly)."""
    p = torch.softmax(g.theta, -1)
    before = torch.cumsum(p, -1) - p
    n_cells, width = p.shape
    pf, bf = p.reshape(-1), before.reshape(-1)
    g_p = torch.zeros_like(pf)
    g_b = torch.zeros_like(pf)
    total = 0.0
    for cell, j_lo, f_lo, j_hi, f_hi in chunks:
        lo = cell.long() * width + j_lo.long()
        hi = cell.long() * width + j_hi.long()
        m = bf[hi] + pf[hi] * f_hi - bf[lo] - pf[lo] * f_lo
        clamped = torch.clamp(m, min=FLOOR)
        total += -torch.log2(clamped).sum().item()
        w = torch.where(m > FLOOR, -1.0 / clamped, torch.zeros_like(m))
        g_b += torch.bincount(hi, weights=w, minlength=pf.numel()) - torch.bincount(lo, weights=w, minlength=pf.numel())
        g_p += (torch.bincount(hi, weights=w * f_hi, minlength=pf.numel())
                - torch.bincount(lo, weights=w * f_lo, minlength=pf.numel()))
    g_p, g_b = g_p.view(n_cells, width), g_b.view(n_cells, width)
    if wide is not None:
        g_p[:, 0] += wide["lo"]
        g_p[:, -1] += wide["hi"]
        total += float((p[:, 0] * wide["lo"] + p[:, -1] * wide["hi"]).sum()) / math.log(2)
    g_p = g_p + torch.flip(torch.cumsum(torch.flip(g_b, [1]), 1), [1]) - g_b     # before[k] = sum of p[j], j < k
    return p * (g_p - (p * g_p).sum(-1, keepdim=True)), total


def fit(chunks: list[tuple], n_cells: int, wide: dict | None = None, steps: int = STEPS,
        lr: float = LR) -> tuple[Correction, list[float]]:
    """Adam on the intervals' weights, on the mean bits of all symbols (the gradient summed over chunks). Cells with
    fewer than N_MIN symbols stay the identity."""
    device = chunks[0][0].device if chunks else wide["count"].device
    g = Correction(n_cells, device)
    counts = sum(torch.bincount(ch[0].long(), minlength=n_cells) for ch in chunks) + \
        (wide["count"].long() if wide is not None else 0)
    g.fitted = counts >= N_MIN
    n = int(counts.sum())
    g.theta.requires_grad_(False)
    optimiser = torch.optim.Adam([g.theta], lr=lr)
    curve = []
    for step in range(steps):
        grad, total = gradient(g, chunks, wide)
        g.theta.grad = grad / (n * math.log(2))
        optimiser.step()
        if step % 50 == 0 or step == steps - 1:
            curve.append(round(total / n, 6))
    g.reset_unfitted()
    return g, curve


def scene_bits(g: Correction, d: dict, family: str, device) -> float:
    chunks, _, _ = chunks_of([d], family, device)
    return corrected_bits(g, chunks)


def deviation(g: Correction) -> float:
    """The mean over fitted cells of the KL divergence (bits) of the corrected PIT density from the uniform one."""
    with torch.no_grad():
        p = torch.softmax(g.theta[g.fitted], -1)
        if p.numel() == 0:
            return 0.0
        return float((p * torch.log2(p / g.widths)).sum(-1).mean())


def run_base(base: str, cached: list[dict], scenes: list[str], steps: int, device) -> dict:
    """Both folds' fits for every family and stream; each scene's bits under the fold that did not see it."""
    half = len(scenes) // 2
    folds = [list(range(half)), list(range(half, len(scenes)))]
    report = {"base": base, "scenes": {}, "fits": {}}
    for i, sid in enumerate(scenes):
        report["scenes"][sid] = {"gaussians": cached[i]["gaussians"], "fold": int(i >= half), "streams": {}}
        for s in STREAMS:
            d = cached[i]["streams"][s]
            report["scenes"][sid]["streams"][s] = {
                "rows": int(d["u_lo"].shape[0]), "channels": int(d["u_lo"].shape[1]), "part_rows": d["part_rows"],
                "fcgs_bits": d["fcgs_bits"], "base_bits": float(base_bits(d["u_lo"], d["u_hi"]).sum()),
                "spread_share": torch.bincount(d["bin"].reshape(-1).long(), minlength=BINS).div(d["bin"].numel()).tolist(),
                "heaviest_share": torch.bincount(d["heaviest"].reshape(-1).long(),
                                                 minlength=d["components"]).div(d["heaviest"].numel()).tolist()}
    for s in STREAMS:
        for family in FAMILIES:
            for k, fold in enumerate(folds):
                other = folds[1 - k]
                t0 = time.time()
                chunks, n_cells, wide = chunks_of([cached[i]["streams"][s] for i in fold], family, device,
                                                  split_wide=True)
                g, curve = fit(chunks, n_cells, wide, steps)
                del chunks, wide
                torch.cuda.empty_cache()
                report["fits"][f"{s}/{family}/fold{k}"] = {
                    "cells": n_cells, "fitted_cells": int(g.fitted.sum()), "curve": curve,
                    "deviation_bits": deviation(g), "seconds": round(time.time() - t0, 1)}
                for i in fold:
                    report["scenes"][scenes[i]]["streams"][s].setdefault("in_sample", {})[family] = \
                        scene_bits(g, cached[i]["streams"][s], family, device)
                for i in other:
                    report["scenes"][scenes[i]]["streams"][s].setdefault("held_out", {})[family] = \
                        scene_bits(g, cached[i]["streams"][s], family, device)
                del g
                torch.cuda.empty_cache()
                print(f"[E076] {base} {s} {family} fold {k}: {report['fits'][f'{s}/{family}/fold{k}']['seconds']} s",
                      flush=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenes", type=int, default=20)
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--bases", nargs="+", default=list(BASES))
    args = parser.parse_args(argv)
    cache = args.out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    plys = splits()["dev"][: args.scenes]
    scenes = [scene_id(ply)[:12] for ply in plys]
    for base in args.bases:
        if (args.out / f"{base}.json").exists():
            continue
        model, extras = base_model(base)
        for index, ply in enumerate(plys):
            path = cache / f"{base}_{scenes[index]}.pt"
            if path.exists():
                continue
            t0 = time.time()
            generator = torch.Generator().manual_seed(SEED * 1000 + index)   # the same rows for every base
            torch.save(scene_ends(model, extras, ply, generator, args.rows), path)
            print(f"[E076] {base} {scenes[index]}: {time.time() - t0:.1f} s", flush=True)
        del model, extras
        torch.cuda.empty_cache()
        cached = [torch.load(cache / f"{base}_{sid}.pt", weights_only=False) for sid in scenes]
        report = run_base(base, cached, scenes, args.steps, "cuda")
        (args.out / f"{base}.json").write_text(json.dumps(report, indent=1))
        del cached
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
