"""Probe (E050): how far a frozen shared prior (E041's PD, E045's P) is from the trained attributes it codes, and how
much of that a per-channel calibration recovers next to a context head (docs/experiments/E050_prior_calibration.md).

On a finished run (as its compress() codes: the gauge folded, the sent networks in fp16, the shared parts as the
pretraining's file holds them; nothing retrained), every coded element keeps its value and its coding step, and
only the prior (mean, scale index) is corrected, as in gsclab.probes.context_headroom (E034), whose extraction,
B0 check, cross-fitting with early stopping and coder cost this probe uses:

    K1   per element column (a feature channel, an offset coordinate, ...): a constant added to the scale index
    K2   K1 + a constant added to the mean
    K3   K2 + terms proportional to B0's own mean and scale index (each standardised per column): an affine
         recalibration of B0's two outputs per column
    V0   E034's V0: a head reading the stream's COSA inputs (features: the fused context c), hidden 64 x 2

K1-K3 read nothing per anchor but B0's outputs (K3); V0 reads the context. Network bytes are not charged.
A scale-index step of 1 is a factor of 1.064 on the scale (COSA's table: 0.1 to 256 in 128 levels).

    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.prior_calibration --runs <run> ...
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from ..paths import OUTPUTS, ROOT
from . import context_headroom as ch

EXP = "E050"
FORMS = ("K1", "K2", "K3", "V0")
# Adam moves a parameter by about the learning rate per step, about 2 in all over E034's 2,000-step OneCycle
# schedule at 2e-3. The corrections can need ten or more scale-index steps (a factor of 1.9 on the scale) or
# several symbols on the mean, so each is 8 times a parameter that moves at that rate (up to about 16 units).
INDEX_SCALE = 8.0
MEAN_SCALE = 8.0


class Calibration(nn.Module):
    """K1-K3: (mean correction, scale-index correction) per column, both zero at the start. The input is the
    standardised [B0 mean, B0 scale index] of the columns (read by K3 only)."""

    def __init__(self, columns: int, form: str):
        super().__init__()
        assert form in ("K1", "K2", "K3"), form
        self.form = form
        self.index_shift = nn.Parameter(torch.zeros(columns))
        self.mean_shift = nn.Parameter(torch.zeros(columns), requires_grad=form != "K1")
        self.gains = nn.Parameter(torch.zeros(2, columns), requires_grad=form == "K3")

    def forward(self, x):
        n = x.shape[0]
        d_mean = (MEAN_SCALE * self.mean_shift).expand(n, -1)
        d_index = (INDEX_SCALE * self.index_shift).expand(n, -1)
        if self.form == "K3":
            mean_x, index_x = x.chunk(2, 1)
            d_mean = d_mean + MEAN_SCALE * self.gains[0] * mean_x
            d_index = d_index + INDEX_SCALE * self.gains[1] * index_x
        return d_mean, d_index

    def values(self) -> dict:
        """The fitted corrections in their own units (mean: symbols; index: scale-index steps)."""
        return {"mean_shift": (MEAN_SCALE * self.mean_shift).tolist(), "index_shift": (INDEX_SCALE * self.index_shift).tolist(),
                "mean_gain": (MEAN_SCALE * self.gains[0]).tolist(), "index_gain": (INDEX_SCALE * self.gains[1]).tolist()}


def report_path(run: Path) -> Path:
    """outputs/E050/<the run's path under outputs>/prior_calibration.json."""
    return OUTPUTS / EXP / run.resolve().relative_to(OUTPUTS) / "prior_calibration.json"


def calibrated(stream: dict, n: int, folds: torch.Tensor, everyone: torch.Tensor, form: str, steps: int):
    """(coder bits, the fitted values averaged over the two folds) of a calibration form, cross-fitted."""
    built = []

    def make(inputs, outputs):
        built.append(Calibration(outputs, form))
        return built[-1]

    x = torch.cat([stream["mean0"], stream["index0"]], 1) if form == "K3" else torch.zeros(n, 1, device=folds.device)
    bits = ch.cross_fitted(x, stream, everyone, folds, steps=steps, make_head=make)
    values = [module.values() for module in built]
    mean = {key: [sum(v) / len(values) for v in zip(*(m[key] for m in values))] for key in values[0]}
    return bits, mean


def probe(run: Path, steps: int = ch.STEPS, forms=FORMS, streams=None) -> dict:
    """{stream: {form: coder bits}} and the calibrations' fitted values for one run; a collapsed latent channel
    (B0 < 1,000 bits) is not refitted (E034's rule)."""
    start = time.time()
    data = ch.extract(run)
    check = ch.b0_check(run, data)
    n = data["xyz"].shape[0]
    folds = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(data["xyz"].device) % 2
    everyone = torch.ones(n, dtype=torch.bool, device=folds.device)
    file_bits = 8 * len((run / "scene.bin").read_bytes())
    report = {"run": str(run.resolve().relative_to(ROOT)), "anchors": n, "file_bits": file_bits, "b0": check,
              "steps": steps, "streams": {}, "values": {}}
    for name, stream in data["streams"].items():
        if streams and name not in streams:
            continue
        row = {"B0": check[name]["bits"]}
        if row["B0"] < ch.COLLAPSED:
            report["streams"][name] = row
            continue
        for form in forms:
            if form == "V0":
                base = torch.cat(ch.base_inputs(data, name), 1)
                row["V0"] = ch.cross_fitted(base, stream, everyone, folds, steps=steps)
            else:
                row[form], report["values"].setdefault(name, {})[form] = calibrated(stream, n, folds, everyone, form, steps)
        report["streams"][name] = row
        print(f"  {name}: " + "  ".join(f"{k} {v / 8e3:.1f} KB" for k, v in row.items()), flush=True)
    report["seconds"] = time.time() - start
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=ch.STEPS)
    parser.add_argument("--forms", nargs="*", default=None)
    parser.add_argument("--streams", nargs="*", default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="one report for all the runs (a check); default: one per run, finished runs skipped")
    args = parser.parse_args(argv)
    reports = []
    for run in (Path(r).resolve() for r in args.runs):
        out = args.out or report_path(run)
        if args.out is None and out.exists():
            continue
        print(f"[{time.strftime('%H:%M:%S', time.gmtime())}] {run.relative_to(ROOT)}", flush=True)
        report = probe(run, steps=args.steps, forms=tuple(args.forms) if args.forms else FORMS, streams=args.streams)
        reports.append(report)
        print(f"  done in {report['seconds']:.0f} s", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"exp": EXP, "runs": reports} if args.out else {"exp": EXP, **report}
        out.write_text(json.dumps(payload, indent=1))
    print("tables: python -m gsclab.analysis.prior_calibration")


if __name__ == "__main__":
    main()
