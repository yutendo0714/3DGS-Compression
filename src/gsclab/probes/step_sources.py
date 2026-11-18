"""Probe (E026): where the oracle gain of per-anchor steps comes from, and how much of it a decoder could realise.

E025's Lagrangian oracle (S_L = +5.33% on room O3) mixes several things: the luck of picking among actual
rounding patterns (about half: +2.68% without it), the residuals only the encoder knows, sensitivities the
decoder does not have, and a re-balancing of the three streams' global steps (it moved ~3% of the file from
offsets and Gaussian scaling to the features at lambda = 0.002). Every variant here keeps the trained model
(gsclab.probes.step_oracle's loading, sensitivities and coding), spends the trained point's bits of the three
streams, and is measured by the test PSNR; savings are equal-PSNR savings of the whole file through the slope of
the same model's uniform curve (all three steps scaled by e^{+-0.1}), as in E024 / E025:

- stream: one step factor per stream (three numbers that the codec already transmits as its global coding
  scales, so no side cost and no spatial allocation), chosen by the Lagrangian on fine per-stream curves
  (l in [-1, 1] by 0.02) of exact bits and Gauss-Newton-weighted actual error, then a common shift that spends
  exactly the trained bits; the control;
- w(alpha): on top of the stream optimum, l_ik = l_k + clip(alpha (ln w_ik - m_k) / 2, +-2) + beta with the true
  per-anchor sensitivity (E024's rule, alpha = 0.25 and 0.5, anchors no training view sees at -2): the ceiling of a
  perfect decoder-side predictor of w with this rule;
- pred(alpha): the same with ln w predicted by cross-fitted ridge regression (two random halves of the anchors)
  from what the decoder has before these streams: the fused anchor context that COSA's priors read (24 ch), the
  decoded log position scaling, the number of active offsets, and their squares;
- region(B, alpha): the same with the stream's block means of ln w over B^3 voxels of the anchor grid
  (B = 8, 16, 32), sent as codes quantised to 0.25 in l; the side cost (empirical entropy of the codes times the
  number of blocks, per stream) is charged to the saving.

    python -m gsclab.probes.step_sources outputs/E013/mipnerf360/room/orbit_lmb0.002_rotsteps_seed0 ...
    python -m gsclab.probes.step_sources --blocks 64 128 256 <runs>   # other block sizes (written beside, descriptive)

Bits are the exact discretised Gaussian (step_oracle.element_bits), as E026 ran. `--rate coder` counts them with
the rANS coder's own tables and escapes instead (gsclab.probes.coder_rate; E029), which differ from the Gaussian
only in the far tails.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from ..paths import OUTPUTS, ROOT
from .coder_rate import coder_element_bits
from .step_oracle import (STREAMS, attributes, coded_elements, element_bits, load_cameras, load_model, requantised,
                          sensitivities, test_psnr)

EXP = "E026"
FINE = tuple(0.02 * k for k in range(-50, 51))
ALPHAS = (0.25, 0.5)
BLOCKS = (8, 16, 32)
CODE_STEP = 0.25
RANGE = 2.0
SLOPE_BETA = 0.1
RIDGE = 1e-2
RATES = {"gaussian": element_bits,        # the exact discretised Gaussian (E026)
         "coder": coder_element_bits}     # the rANS coder's own tables and escapes (E029)


def stream_bits(elements, log_steps, rate=element_bits) -> dict:
    return {stream: float(rate(e, log_steps[stream]).double().sum()) for stream, e in elements.items()}


# ---------------------------------------------------------------- the stream-level control

def stream_curves(elements, h, rate=element_bits) -> dict:
    """{stream: (bits (G,), modelled distortion (G,))} for one step factor per stream on FINE."""
    out = {}
    for stream, e in elements.items():
        weight = h[stream][e["flat"]]
        bits, distortion = [], []
        for ell in FINE:
            log_step = torch.full_like(e["x"], ell)
            bits.append(float(rate(e, log_step).double().sum()))
            distortion.append(float((weight * (requantised(e, log_step) - e["x"]).double().square()).sum()))
        out[stream] = (torch.tensor(bits, dtype=torch.float64), torch.tensor(distortion, dtype=torch.float64))
    return out


def stream_levels(curves: dict, target_bits: float) -> dict:
    """{stream: l_k} minimising the modelled distortion at no more than the target bits (Lagrangian on FINE)."""
    def pick(mu):
        return {s: int((d + mu * b).argmin()) for s, (b, d) in curves.items()}

    def spent(choice):
        return sum(float(curves[s][0][g]) for s, g in choice.items())

    low, high = -40.0, 40.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        if spent(pick(math.exp(middle))) > target_bits:
            low = middle
        else:
            high = middle
    return {s: FINE[g] for s, g in pick(math.exp(high)).items()}


# ---------------------------------------------------------------- per-anchor allocations on top of it

def anchor_values(e, values, n):
    """Per-anchor mean of per-element `values` over the stream's coded elements, and the element counts."""
    total = torch.zeros(n, dtype=torch.float64, device=values.device).index_add_(0, e["anchor"], values.double())
    count = torch.zeros(n, dtype=torch.float64, device=values.device).index_add_(0, e["anchor"], torch.ones_like(values, dtype=torch.float64))
    return total / count.clamp_min(1.0), count


def centred(log_w, count, seen):
    m = (count[seen] * log_w[seen]).sum() / count[seen].sum()
    return log_w - m


def allocation(half_log_w, seen, alpha):
    """clip(alpha * (ln w - m)/2, +-R); unseen anchors at -R (half_log_w is (ln w - m)/2)."""
    ell = (alpha * half_log_w).clamp(-RANGE, RANGE)
    return torch.where(seen, ell, torch.full_like(ell, -RANGE))


def spend(elements, levels: dict, per_anchor: dict | None, target_bits: float, rate=element_bits):
    """(per-element log steps, beta) with l = l_k + per-anchor term + beta spending exactly the target bits."""
    def steps(beta):
        out = {}
        for s, e in elements.items():
            base = torch.full_like(e["x"], levels[s] + beta)
            out[s] = base if per_anchor is None else base + per_anchor[s][e["anchor"]].float()
        return out

    low, high = -2.0, 2.0
    for _ in range(40):
        middle = 0.5 * (low + high)
        if sum(stream_bits(elements, steps(middle), rate).values()) > target_bits:
            high = middle
        else:
            low = middle
    return steps(low), low


# ---------------------------------------------------------------- decoder-side predictors of ln w

@torch.no_grad()
def decoder_features(model, log_position_scaling):
    context, _, _ = model.construct_anchor_context()
    active = (model.offset_mask() > 0.5).sum(1, keepdim=True).float()
    x = torch.cat([context.float(), log_position_scaling.float().reshape(context.shape[0], -1), active], 1)
    x = (x - x.mean(0)) / x.std(0).clamp_min(1e-6)
    return torch.cat([x, x.square(), torch.ones_like(x[:, :1])], 1).double()


def cross_fitted(x, y, fit_mask, seed=0):
    """Out-of-fold ridge predictions of y for every row (two random halves), and the out-of-fold R^2 on fit_mask."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    fold = (torch.rand(x.shape[0], generator=generator) < 0.5).to(x.device)
    prediction = torch.zeros_like(y)
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    for f in (True, False):
        train = fit_mask & (fold == f)
        a = x[train]
        coef = torch.linalg.solve(a.T @ a + RIDGE * a.shape[0] * eye, a.T @ y[train])
        prediction[fold != f] = x[fold != f] @ coef
    residual = (y - prediction)[fit_mask]
    r2 = 1.0 - float(residual.square().mean() / (y[fit_mask] - y[fit_mask].mean()).square().mean())
    return prediction, r2


def blocks_of(model, size: int):
    """Block index of every anchor on the anchor grid (B^3 voxels) and the number of blocks."""
    coords = model.anchor_coords.long()
    key = torch.div(coords - coords.min(0).values, size, rounding_mode="floor")
    _, index = torch.unique(key, dim=0, return_inverse=True)
    return index, int(index.max()) + 1


def region_codes(half_log_w, count, seen, index, blocks, alpha):
    """Per-anchor l from its block's code, and the side bits of sending the codes (empirical entropy)."""
    weight = (count * seen).double()
    total = torch.zeros(blocks, dtype=torch.float64, device=weight.device).index_add_(0, index, weight * half_log_w.where(seen, torch.zeros_like(half_log_w)))
    mass = torch.zeros(blocks, dtype=torch.float64, device=weight.device).index_add_(0, index, weight)
    used = mass > 0
    block_ell = (alpha * total / mass.clamp_min(1e-12)).clamp(-RANGE, RANGE)
    codes = torch.where(used, (block_ell / CODE_STEP).round(), torch.zeros_like(block_ell))
    values, counts = torch.unique(codes[used], return_counts=True)
    p = counts.double() / counts.sum()
    side_bits = float(-(p * p.log2()).sum()) * int(used.sum())
    return (CODE_STEP * codes)[index], side_bits


# ---------------------------------------------------------------- per run

def probe(run: Path, blocks=BLOCKS, rate: str = "gaussian") -> dict:
    """The report of one run; `rate` is the bit model of every form (RATES)."""
    start = time.time()
    rate_name, rate = rate, RATES[rate]
    cfg, model = load_model(run)
    train_cameras, test_cameras, extent = load_cameras(cfg)
    model.distance_scale = extent
    elements, log_position_scaling = coded_elements(model)
    ledger = json.loads((run / "ledger.json").read_text())
    reported_psnr = next(iter(json.loads((run / "results.json").read_text()).values()))["PSNR"]
    zero = {s: torch.zeros_like(e["x"]) for s, e in elements.items()}
    bits0 = stream_bits(elements, zero, rate)
    total0 = sum(bits0.values())
    psnr = lambda steps: test_psnr(model, test_cameras, attributes(model, elements, log_position_scaling, steps))
    psnr0 = psnr(zero)
    report = {"run": str(run.relative_to(ROOT)), "total_bytes": ledger["total"], "anchors": int(model.anchor.shape[0]),
              "rate_model": rate_name, "validation": {"psnr": psnr0, "reported_psnr": reported_psnr,
                             "streams": {s: {"model_bytes": bits0[s] / 8, "actual_bytes": ledger[s]} for s in STREAMS}}}
    points = []
    for beta in (-SLOPE_BETA, SLOPE_BETA):
        steps = {s: torch.full_like(e["x"], beta) for s, e in elements.items()}
        points.append((math.log(ledger["total"] + (sum(stream_bits(elements, steps, rate).values()) - total0) / 8.0),
                       psnr(steps)))
    slope = (points[1][1] - points[0][1]) / (points[1][0] - points[0][0])
    report["uniform_slope_db_per_ln_size"] = slope

    h = sensitivities(model, attributes(model, elements, log_position_scaling, zero), train_cameras)
    n = model.anchor.shape[0]
    variants = []

    def measure(name, steps, side_bits=0.0, **extra):
        bits = stream_bits(elements, steps, rate)
        gain = psnr(steps) - psnr0
        saving = 1.0 - math.exp(-gain / slope)
        variants.append({"name": name, "d_psnr": gain, "equal_psnr_saving": saving,
                         "side_bytes": side_bits / 8.0, "net_saving": saving - side_bits / 8.0 / ledger["total"],
                         "bytes_change": (sum(bits.values()) - total0) / 8.0,
                         "stream_bytes_change": {s: (bits[s] - bits0[s]) / 8.0 for s in STREAMS}, **extra})

    levels = stream_levels(stream_curves(elements, h, rate), total0)
    steps, beta = spend(elements, levels, None, total0, rate)
    measure("stream", steps, levels=levels, beta=beta)

    features = decoder_features(model, log_position_scaling)
    half, seen, count, r2 = {}, {}, {}, {}
    predicted = {}
    for s, e in elements.items():
        w, count[s] = anchor_values(e, h[s][e["flat"]], n)
        seen[s] = (count[s] > 0) & (w > 0)
        log_w = torch.where(seen[s], w.clamp_min(1e-300).log(), torch.zeros_like(w))
        half[s] = 0.5 * centred(log_w, count[s], seen[s])
        prediction, r2[s] = cross_fitted(features, log_w, seen[s])
        predicted[s] = 0.5 * centred(prediction, count[s], seen[s])
    report["prediction_r2"] = r2
    coded = {s: count[s] > 0 for s in STREAMS}
    for alpha in ALPHAS:
        steps, beta = spend(elements, levels, {s: allocation(half[s], seen[s], alpha) for s in STREAMS}, total0, rate)
        measure(f"w({alpha:g})", steps, beta=beta)
        steps, beta = spend(elements, levels, {s: allocation(predicted[s], coded[s], alpha) for s in STREAMS}, total0,
                            rate)
        measure(f"pred({alpha:g})", steps, beta=beta)
    for size in blocks:
        index, count_blocks = blocks_of(model, size)
        for alpha in ALPHAS:
            per_anchor, side = {}, 0.0
            for s in STREAMS:
                per_anchor[s], side_bits = region_codes(half[s], count[s], seen[s], index, count_blocks, alpha)
                side += side_bits
            steps, beta = spend(elements, levels, per_anchor, total0, rate)
            measure(f"region({size},{alpha:g})", steps, side_bits=side, beta=beta, blocks=count_blocks)
    report["variants"] = variants
    report["seconds"] = time.time() - start
    return report


def print_report(report: dict):
    v = report["validation"]
    print(report["run"], f"({report['anchors']:,} anchors, {report['total_bytes']:,} B)")
    print(f"  PSNR at the trained steps: {v['psnr']:.3f} (results.json {v['reported_psnr']:.3f}); "
          + ", ".join(f"{s} {100 * (r['model_bytes'] / r['actual_bytes'] - 1):+.2f}%" for s, r in v["streams"].items()))
    print(f"  uniform slope {report['uniform_slope_db_per_ln_size']:.3f} dB per ln(size); ridge R2 of ln w: "
          + ", ".join(f"{s} {r:.2f}" for s, r in report["prediction_r2"].items()))
    for x in report["variants"]:
        extra = f", side {x['side_bytes']:,.0f} B -> net {100 * x['net_saving']:.2f}%" if x["side_bytes"] else ""
        levels = (" levels " + " ".join(f"{s[:4]} {l:+.2f}" for s, l in x["levels"].items())) if "levels" in x else ""
        print(f"  {x['name']:16s} dPSNR {x['d_psnr']:+.4f} dB at {x['bytes_change']:+,.0f} B -> saving "
              f"{100 * x['equal_psnr_saving']:.2f}%{extra}{levels}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--blocks", type=int, nargs="+", default=list(BLOCKS))
    parser.add_argument("--rate", choices=sorted(RATES), default="gaussian", help="bit model (E026: gaussian)")
    args = parser.parse_args(argv)
    blocks = tuple(args.blocks)
    name = ("step_sources" + ("" if blocks == BLOCKS else f"_blocks{'-'.join(map(str, blocks))}")
            + ("" if args.rate == "gaussian" else f"_{args.rate}") + ".json")
    for run in args.runs:
        run = (run if run.is_absolute() else ROOT / run).resolve()
        report = probe(run, blocks, args.rate)
        print_report(report)
        out = OUTPUTS / EXP / run.relative_to(OUTPUTS) / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
