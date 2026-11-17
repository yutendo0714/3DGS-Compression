"""Probe (E028): E027's channel-group AR prior fitted to the bits it is judged by.

E027 fitted its corrections to the soft bits at the unrounded residual. Most feature symbols are near 0, where the
bin around the unrounded residual is not the bin that is coded, and its scale-only variant came out worse than no
correction on the held-out half (room O3, lambda = 0.0006: -4.4 KB). Here every variant is fitted to the hard bits
of the symbols it will code, otherwise as in E027 (gsclab.probes.orbit_ar: same loading, channel order, groups,
inputs, held-out halves, eval rounding and fp16 weight charge):

- scale only: the trained symbols k = round(r) are fixed, so the objective -log2 p(k | sigma e^{delta}) is exact up
  to the rounding of the shifted scale index (kept continuous while fitting);
- mean and scale: k' = round(r - delta mu) in the forward pass with a straight-through gradient, -log2 p(k' | ...);
- sizes: linear, mlp16 and mlp32 (one hidden layer, GELU), each for mean and scale and for the scale only.

    python -m gsclab.probes.orbit_ar_hard outputs/E013/mipnerf360/room/orbit_lmb0.002_rotsteps_seed0 ...
"""
import argparse
import json
import time
from pathlib import Path

import torch

from ..paths import OUTPUTS, ROOT
from .orbit_ar import GROUPS, LOG2, STEPS, Correction, bits, feature_arrays, standardise
from .step_oracle import coded_elements, index_step, load_model

EXP = "E028"
VARIANTS = tuple((f"{size}{'' if mean else '_scale'}", hidden, mean)
                 for size, hidden in (("linear", None), ("mlp16", 16), ("mlp32", 32)) for mean in (True, False))


def hard_bits(residual, index, delta_mu, delta_log_sigma):
    """-log2 p of the coded symbol: straight-through rounding of the shifted residual, continuous scale index."""
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    value = residual if delta_mu is None else residual - delta_mu
    symbol = value + (value.round() - value).detach()
    return -gaussian_log_prob(symbol, indexed_gaussian_scale(index + delta_log_sigma / index_step())) / LOG2


def fit_group(inputs, residual, index, train, hidden, with_mean, steps=STEPS, seed=0):
    """A correction fitted to the hard bits: (model, per-element eval bits on all anchors)."""
    torch.manual_seed(seed)
    width = residual.shape[1]
    model = Correction(inputs.shape[1], 2 * width if with_mean else width, hidden).to(inputs.device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2 if hidden is None else 3e-3)
    x, r, i = inputs[train], residual[train], index[train]
    for _ in range(steps):
        out = model(x)
        mu, log_sigma = (out[:, :width], out[:, width:]) if with_mean else (None, out)
        loss = hard_bits(r, i, mu, log_sigma).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    with torch.no_grad():
        out = model(inputs)
        mu, log_sigma = (out[:, :width], out[:, width:]) if with_mean else (None, out)
        return model, bits(residual, index, mu, log_sigma, hard=True)


def probe(run: Path) -> dict:
    start = time.time()
    _, model = load_model(run)
    elements, _ = coded_elements(model)
    with torch.no_grad():
        context = model.construct_anchor_context()[0].float()
    residual, index, decoded = feature_arrays(model, elements)
    ledger = json.loads((run / "ledger.json").read_text())
    with torch.no_grad():
        base = bits(residual, index)
    order = base.sum(0).argsort(descending=True)
    width = residual.shape[1] // GROUPS
    groups = [order[g * width:(g + 1) * width] for g in range(GROUPS)]
    n = residual.shape[0]
    generator = torch.Generator(device="cpu").manual_seed(0)
    train = (torch.rand(n, generator=generator) < 0.5).to(residual.device)
    test = ~train
    report = {"run": str(run.relative_to(ROOT)), "total_bytes": ledger["total"], "anchors": n,
              "feat": {"model_bytes": float(base.double().sum()) / 8, "actual_bytes": ledger["feat"]},
              "group_bytes": [float(base[:, g].double().sum()) / 8 for g in groups], "variants": []}
    for name, hidden, with_mean in VARIANTS:
        saved_bits, train_bits, weights, per_group = 0.0, 0.0, 0, []
        for k in range(1, GROUPS):
            earlier = torch.cat([groups[j] for j in range(k)])
            inputs = standardise(torch.cat([context, decoded[:, earlier]], 1), train)
            fitted, new = fit_group(inputs, residual[:, groups[k]], index[:, groups[k]], train, hidden, with_mean)
            old = base[:, groups[k]]
            saved = float((old[test] - new[test]).double().sum()) * n / int(test.sum())
            train_bits += float((old[train] - new[train]).double().sum()) * n / int(train.sum())
            saved_bits += saved
            weights += sum(p.numel() for p in fitted.parameters())
            per_group.append(saved / 8)
        net = saved_bits / 8 - 2 * weights
        report["variants"].append({"name": name, "saved_bytes": saved_bits / 8, "train_saved_bytes": train_bits / 8,
                                   "weight_bytes": 2 * weights, "net_bytes": net, "net_saving": net / ledger["total"],
                                   "feat_saving": saved_bits / 8 / report["feat"]["model_bytes"],
                                   "group_saved_bytes": per_group})
    report["seconds"] = time.time() - start
    return report


def print_report(report: dict):
    f = report["feat"]
    print(report["run"], f"({report['anchors']:,} anchors, {report['total_bytes']:,} B)")
    print(f"  feature stream: model {f['model_bytes']:,.0f} B, actual {f['actual_bytes']:,} B "
          f"({100 * (f['model_bytes'] / f['actual_bytes'] - 1):+.2f}%)")
    for v in report["variants"]:
        print(f"  {v['name']:14s} saved {v['saved_bytes']:>9,.0f} B held out ({v['train_saved_bytes']:,.0f} B fitted half), "
              f"{100 * v['feat_saving']:.2f}% of the features, weights {v['weight_bytes']:,} B -> net {100 * v['net_saving']:+.2f}%")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for run in args.runs:
        run = (run if run.is_absolute() else ROOT / run).resolve()
        report = probe(run)
        print_report(report)
        out = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "orbit_ar_hard.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
