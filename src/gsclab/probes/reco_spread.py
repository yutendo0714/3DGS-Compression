"""Probe (2026-11-17, E022 descriptive): how far ReCo-S spreads its per-anchor step factors.

For a finished ReCo-S run (gsclab.models.cosa_reco_steps), the factors g = exp(R·tanh(r/R)) the encoder
used (recomputed on the GPU from final.pt with the networks rounded to fp16, as in decode_check), per
adapted stream: the standard deviation of ln g, its 5 / 50 / 95 percentiles, the share of anchors whose
step is more than ~10% away from the stream's median step (|ln g − median| > 0.1) and the share near the
clamp (|ln g| > 0.9 R). g > 1 is a finer step. The level of ln g trades off against the stream's global
coding scale, so only the spread is a statement about spatial allocation.

    python -m gsclab.probes.reco_spread outputs/E022/mipnerf360/room/reco_steps_lmb0.002_rotsteps_og_seed0 ...
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from ..analysis.decode_check import reco_log_steps


def spread(run: Path) -> dict:
    """{stream: summary of ln g} for one run."""
    bound = float(yaml.safe_load((run / "config.yaml").read_text())["model"].get("reco_step_range", 2.0))
    out = {}
    for stream, log_g in reco_log_steps(run).items():
        log_g = np.asarray(log_g, dtype=np.float64)
        p5, p50, p95 = np.percentile(log_g, (5, 50, 95))
        out[stream] = {"anchors": len(log_g), "std": float(log_g.std()), "p5": float(p5), "p50": float(p50), "p95": float(p95),
                       "moved": float((np.abs(log_g - p50) > 0.1).mean()), "clamped": float((np.abs(log_g) > 0.9 * bound).mean())}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for run in args.runs:
        print(run)
        for stream, s in spread(run).items():
            print(f"  {stream:17s} ln g: std {s['std']:.3f}, 5/50/95% {s['p5']:+.3f} / {s['p50']:+.3f} / {s['p95']:+.3f}, "
                  f"|ln g − median| > 0.1: {100 * s['moved']:.1f}%, near the clamp: {100 * s['clamped']:.2f}% ({s['anchors']:,} anchors)")


if __name__ == "__main__":
    main()
