"""Probe (E025): the Lagrangian oracle of per-anchor quantisation steps on a trained float run.

E024's oracle took the high-rate optimum l = (ln w - m)/2, which the measurement contradicted (on room O3,
lambda = 0.0006: predicted 13-17%, measured 0.4-1.1%): most coded elements sit where the step does not change the
bits linearly (symbols near 0) and the error is not step^2/12 (the dead zone). This oracle uses neither
approximation. With gsclab.probes.step_oracle's loading, sensitivities and coding (nothing retrained):

- for every unit u (an anchor's coded elements of one stream; with `slot` granularity, an offset slot's three
  coordinates) and every step factor l on the grid {-2, -1.75, ..., 2}:
  R_u(l) = the exact bits of its elements under the trained entropy model (steps 1/(s e^l), scale index + l/Delta),
  D_u(l) = sum_j H_jj (x_hat_j(l) - x_j)^2, the Gauss-Newton diagonal of the training views times the actual
  reconstruction error (rounding and the dead zone included), x the trained value;
  the units' bits are independent (COSA's priors read only the decoded context and position scaling);
- for a multiplier mu, every unit takes argmin_l D_u(l) + mu R_u(l) (l = 0 everywhere is one of the choices);
  mu is solved so that the three streams' bits equal the trained point's;
- the test PSNR of the requantised attributes, and the equal-PSNR saving of the whole file through the slope of the
  same model's uniform curve (all three steps scaled by e^{+-0.1}), as in E024.

The modelled change of the training views' squared error is reported beside the measured PSNR (a check of the
quadratic model). The oracle uses sensitivities the decoder does not have and sends nothing for them. It also
picks, per unit, among 17 actual rounding patterns, a luck no decoder-side predictor can exploit; the descriptive
`anchor_expected` variant takes the error of a nonzero symbol at its expectation step^2/12 (a zero symbol's error is
the residual itself) to show how much of the gain is that luck.

    python -m gsclab.probes.step_lagrangian outputs/E013/mipnerf360/room/orbit_lmb0.002_rotsteps_seed0 ...
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..paths import OUTPUTS, ROOT
from .step_oracle import (STREAMS, attributes, coded_elements, element_bits, load_cameras, load_model, per_element,
                          requantised, sensitivities, stream_bits, test_psnr)

EXP = "E025"
GRID = tuple(0.25 * k for k in range(-8, 9))        # step factors e^l, l in [-2, 2]
VARIANTS = (("anchor", "anchor", False),            # (name, granularity, expected error); "anchor" decides
            ("slot", "slot", False),                # slot: offsets per Gaussian (anchor, slot); the others per anchor
            ("anchor_expected", "anchor", True))
SLOPE_BETA = 0.1


def units(stream: str, e, granularity: str, n_offsets: int):
    """(unit index of every coded element, number of units)."""
    n = int(e["anchor"].max()) + 1 if e["anchor"].numel() else 0
    if granularity == "slot" and stream == "offset":
        return e["flat"] // 3, n * n_offsets         # flat = (anchor * slots + slot) * 3 + coordinate
    return e["anchor"], n


def tables(elements, h, granularity: str, n_offsets: int, expected: bool = False) -> dict:
    """{stream: (unit index per element, bits (U, G), modelled distortion (U, G))}, float64. With `expected`, a
    nonzero symbol's squared error is step^2/12 instead of its actual rounding error."""
    out = {}
    for stream, e in elements.items():
        unit, count = units(stream, e, granularity, n_offsets)
        weight = h[stream][e["flat"]]
        bits = torch.zeros(count, len(GRID), dtype=torch.float64, device=weight.device)
        distortion = torch.zeros_like(bits)
        for g, ell in enumerate(GRID):
            log_step = torch.full_like(e["x"], ell)
            bits[:, g].index_add_(0, unit, element_bits(e, log_step).double())
            squared = (requantised(e, log_step) - e["x"]).double().square()
            if expected:
                residual = (e["x"] - e["mean"]).double()
                step = 1.0 / (float(e["scale"]) * math.exp(ell))
                squared = torch.where((residual / step).round() == 0, residual.square(),
                                      torch.full_like(residual, step * step / 12.0))
            distortion[:, g].index_add_(0, unit, weight * squared)
        out[stream] = (unit, bits, distortion)
    return out


def choose(table: dict, mu: float) -> dict:
    """{stream: grid index per unit} minimising D + mu R."""
    return {stream: (distortion + mu * bits).argmin(1) for stream, (_, bits, distortion) in table.items()}


def chosen_sum(table: dict, choice: dict, which: int) -> float:
    return float(sum(t[which].gather(1, choice[s][:, None]).sum() for s, t in table.items()))


def solve_mu(table: dict, target_bits: float, iterations: int = 60) -> float:
    """The multiplier whose choices spend the target bits (bits fall as mu rises); bisection in log(mu)."""
    low, high = -40.0, 40.0
    for _ in range(iterations):
        middle = 0.5 * (low + high)
        if chosen_sum(table, choose(table, math.exp(middle)), 1) > target_bits:
            low = middle
        else:
            high = middle
    return math.exp(high)                            # the side that does not exceed the target


def element_log_steps(elements, table: dict, choice: dict) -> dict:
    grid = torch.tensor(GRID, device=next(iter(choice.values())).device)
    return {s: grid[choice[s]][table[s][0]].float() for s in elements}


def probe(run: Path) -> dict:
    start = time.time()
    cfg, model = load_model(run)
    train_cameras, test_cameras, extent = load_cameras(cfg)
    model.distance_scale = extent
    elements, log_position_scaling = coded_elements(model)
    ledger = json.loads((run / "ledger.json").read_text())
    reported_psnr = next(iter(json.loads((run / "results.json").read_text()).values()))["PSNR"]
    zero = per_element(elements, None, 0.0)
    bits0 = stream_bits(elements, zero)
    total0 = sum(bits0.values())
    psnr0 = test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, zero))
    report = {"run": str(run.relative_to(ROOT)), "total_bytes": ledger["total"], "anchors": int(model.anchor.shape[0]),
              "validation": {"psnr": psnr0, "reported_psnr": reported_psnr,
                             "streams": {s: {"model_bytes": bits0[s] / 8, "actual_bytes": ledger[s]} for s in STREAMS}}}

    def whole_file_log(bits):
        return math.log(ledger["total"] + (bits - total0) / 8.0)

    points = []
    for beta in (-SLOPE_BETA, SLOPE_BETA):
        log_steps = per_element(elements, None, beta)
        points.append((whole_file_log(sum(stream_bits(elements, log_steps).values())),
                       test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, log_steps))))
    slope = (points[1][1] - points[0][1]) / (points[1][0] - points[0][0])
    report["uniform_slope_db_per_ln_size"] = slope

    h = sensitivities(model, attributes(model, elements, log_position_scaling, zero), train_cameras)
    report["oracles"] = []
    for name, granularity, expected in VARIANTS:
        table = tables(elements, h, granularity, cfg.model.n_offsets, expected)
        uniform = {s: torch.full((t[1].shape[0],), GRID.index(0.0), device=t[1].device) for s, t in table.items()}
        mu = solve_mu(table, total0)
        choice = choose(table, mu)
        log_steps = element_log_steps(elements, table, choice)
        bits = stream_bits(elements, log_steps)
        psnr = test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, log_steps))
        gain = psnr - psnr0
        shares = {s: {f"{GRID[g]:+.2f}": float((choice[s] == g).double().mean()) for g in range(len(GRID))
                      if float((choice[s] == g).double().mean()) >= 0.005} for s in STREAMS}
        report["oracles"].append({
            "granularity": name, "mu": mu, "bytes_change": (sum(bits.values()) - total0) / 8.0,
            "stream_bytes_change": {s: (bits[s] - bits0[s]) / 8.0 for s in STREAMS},
            "modelled_sse_change_per_view": chosen_sum(table, choice, 2) - chosen_sum(table, uniform, 2),
            "d_psnr": gain, "equal_psnr_saving": 1.0 - math.exp(-gain / slope), "choice_shares": shares})
        del table
    report["seconds"] = time.time() - start
    return report


def print_report(report: dict):
    v = report["validation"]
    print(report["run"], f"({report['anchors']:,} anchors, {report['total_bytes']:,} B)")
    print(f"  PSNR at the trained steps: {v['psnr']:.3f} (results.json {v['reported_psnr']:.3f}); "
          + ", ".join(f"{s} {100 * (r['model_bytes'] / r['actual_bytes'] - 1):+.2f}%" for s, r in v["streams"].items()))
    print(f"  uniform slope: {report['uniform_slope_db_per_ln_size']:.3f} dB per ln(size)")
    for o in report["oracles"]:
        print(f"  Lagrangian oracle ({o['granularity']}): dPSNR {o['d_psnr']:+.4f} dB at {o['bytes_change']:+,.0f} B -> "
              f"equal-PSNR saving {100 * o['equal_psnr_saving']:.2f}% (modelled training-view SSE change per view "
              f"{o['modelled_sse_change_per_view']:+.4g})")
        for s, shares in o["choice_shares"].items():
            print(f"    {s:17s} " + "  ".join(f"{k}: {100 * v:.1f}%" for k, v in shares.items()))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for run in args.runs:
        run = (run if run.is_absolute() else ROOT / run).resolve()
        report = probe(run)
        print_report(report)
        out = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "step_lagrangian.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
