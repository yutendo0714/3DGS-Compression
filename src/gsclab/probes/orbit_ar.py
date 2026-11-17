"""Probe (E027): headroom of a channel-group autoregressive prior for the features in Orbit-T's coordinates.

COSA predicts the mean and scale index of every feature channel from the anchor context alone (a factorised
prior); Orbit-T rotates the features and learns per-channel steps so that this prior codes them well, and its
gain is bounded by what the factorised prior cannot capture (docs/proposals/.../ORBIT_GS.md §1). A channel-group
AR prior codes the channels in K = 4 groups of 8 and predicts, for each later group, a correction of the mean and
of the log scale from the anchor context and the decoded values of the earlier groups (decodable: the decoder
reconstructs the groups in order, as COSA already does for the four anchor-latent stages).

On a finished Orbit-T (or official float) run, folded into the official coordinates as its compress() does, with
the fp16 networks the encoder used, nothing else retrained:

- channel order: by the channel's bits under the trained prior, most first; groups of 8;
- for each later group, a small model (zero-initialised) reads [the fused anchor context (24 ch), the decoded
  values of the earlier groups], standardised, and outputs (delta mu, delta ln sigma) in symbol units for the 8
  channels; variants: `linear` and `mlp32` (one hidden layer of 32, GELU) for both, and `mlp32_scale` for the
  scale only (its reconstruction equals the trained one; a mean correction moves the reconstruction by less than
  a step);
- each model is fitted on a random half of the anchors to the trained symbols' soft bits (the discretised
  Gaussian at the unrounded residual), full batch, Adam; it is evaluated on the other half with COSA's eval
  rounding (symbols and scale index), and the saving is scaled to all anchors;
- the net saving charges the models' weights at fp16, as COSA charges its networks.

    python -m gsclab.probes.orbit_ar outputs/E013/mipnerf360/room/orbit_lmb0.002_rotsteps_seed0 ...
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from ..paths import OUTPUTS, ROOT
from .step_oracle import coded_elements, index_step, load_model

EXP = "E027"
GROUPS = 4
VARIANTS = (("linear", None, True), ("mlp32", 32, True), ("mlp32_scale", 32, False))   # (name, hidden, mean)
STEPS = 2000
LOG2 = math.log(2.0)


def feature_arrays(model, elements):
    """(residual in symbol units, scale index, decoded symbols), each (N, C), for the feature stream."""
    e = elements["feat"]
    n, c = model.anchor.shape[0], model.cfg.anchor_feat_channels
    assert e["flat"].numel() == n * c and torch.equal(e["flat"], torch.arange(n * c, device=e["flat"].device)), \
        "every anchor's features must be coded (hard offset mask)"
    residual = ((e["x"] - e["mean"]) * e["scale"]).reshape(n, c)
    return residual, e["index"].reshape(n, c), residual.round()


def bits(residual, index, delta_mu=None, delta_log_sigma=None, hard=True):
    """-log2 p per element; hard: COSA's eval rounding of the symbol and the shifted scale index."""
    from scaffold_codec.entropy import gaussian_log_prob, indexed_gaussian_scale

    value = residual if delta_mu is None else residual - delta_mu
    shift = 0.0 if delta_log_sigma is None else delta_log_sigma / index_step()
    if hard:
        return -gaussian_log_prob(value.round(), indexed_gaussian_scale((index + shift).round())) / LOG2
    return -gaussian_log_prob(value, indexed_gaussian_scale(index + shift)) / LOG2


class Correction(nn.Module):
    def __init__(self, inputs: int, outputs: int, hidden: int | None):
        super().__init__()
        self.net = nn.Linear(inputs, outputs) if hidden is None else nn.Sequential(
            nn.Linear(inputs, hidden), nn.GELU(), nn.Linear(hidden, outputs))
        last = self.net if hidden is None else self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x):
        return self.net(x)


def standardise(x, train):
    mean, std = x[train].mean(0), x[train].std(0).clamp_min(1e-6)
    return (x - mean) / std


def fit_group(inputs, residual, index, train, hidden, with_mean, steps=STEPS, seed=0):
    """A fitted correction for one group: (model, per-element hard bits on all anchors)."""
    torch.manual_seed(seed)
    width = residual.shape[1]
    model = Correction(inputs.shape[1], 2 * width if with_mean else width, hidden).to(inputs.device)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-2 if hidden is None else 3e-3)
    x, r, i = inputs[train], residual[train], index[train]
    for _ in range(steps):
        out = model(x)
        mu, log_sigma = (out[:, :width], out[:, width:]) if with_mean else (None, out)
        loss = bits(r, i, mu, log_sigma, hard=False).mean()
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
        saved_bits, weights, per_group = 0.0, 0, []
        for k in range(1, GROUPS):
            earlier = torch.cat([groups[j] for j in range(k)])
            inputs = standardise(torch.cat([context, decoded[:, earlier]], 1), train)
            fitted, new = fit_group(inputs, residual[:, groups[k]], index[:, groups[k]], train, hidden, with_mean)
            old = base[:, groups[k]]
            saved = float((old[test] - new[test]).double().sum()) * n / int(test.sum())
            saved_bits += saved
            weights += sum(p.numel() for p in fitted.parameters())
            per_group.append(saved / 8)
        net = saved_bits / 8 - 2 * weights
        report["variants"].append({"name": name, "saved_bytes": saved_bits / 8, "weight_bytes": 2 * weights,
                                   "net_bytes": net, "net_saving": net / ledger["total"],
                                   "feat_saving": saved_bits / 8 / report["feat"]["model_bytes"],
                                   "group_saved_bytes": per_group})
    report["seconds"] = time.time() - start
    return report


def print_report(report: dict):
    f = report["feat"]
    print(report["run"], f"({report['anchors']:,} anchors, {report['total_bytes']:,} B)")
    print(f"  feature stream: model {f['model_bytes']:,.0f} B, actual {f['actual_bytes']:,} B "
          f"({100 * (f['model_bytes'] / f['actual_bytes'] - 1):+.2f}%); groups " +
          " / ".join(f"{b:,.0f}" for b in report["group_bytes"]) + " B")
    for v in report["variants"]:
        print(f"  {v['name']:12s} saved {v['saved_bytes']:>9,.0f} B ({100 * v['feat_saving']:.2f}% of the features), "
              f"weights {v['weight_bytes']:,} B -> net {100 * v['net_saving']:+.2f}% of the file; per group " +
              " / ".join(f"{b:,.0f}" for b in v["group_saved_bytes"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for run in args.runs:
        run = (run if run.is_absolute() else ROOT / run).resolve()
        report = probe(run)
        print_report(report)
        out = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "orbit_ar.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
