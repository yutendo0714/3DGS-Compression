"""Probe (E029): E026's per-anchor step headroom on the Orbit-T runs of the held-out scenes (E023).

The same measurement as gsclab.probes.step_sources (E026): loading, sensitivities, coding, the stream / w(alpha) /
pred(alpha) / region(B, alpha) forms and the equal-PSNR conversion. Two things differ:

- the region block sizes: all six, B = 8, 16, 32, 64, 128, 256, are candidates of G_region (E026 fixed 8, 16 and
  32 and measured the larger ones afterwards as a description; on room the larger blocks did better);
- the bits: the rANS coder's own tables and escapes (gsclab.probes.coder_rate) instead of the exact Gaussian. The
  first run (counter, lambda 0.002) failed the reproduction check with the Gaussian (offset stream +1.75 %: 355
  offsets beyond 6 sigma, which the Gaussian charges 266 bits each and the coder 19); the coder's cost reproduces
  every stream within 0.02 % on counter and room. Fixed on 2026-11-18, before any other run; the rules did not
  change.

Reports are written to outputs/E029/<run relative to outputs>/step_sources.json. Rules:
docs/experiments/E029_reco_heldout.md.

    python -m gsclab.capped --gpu-fraction 0.11 --threads 2 gsclab.probes.step_sources_heldout \
        outputs/E023/mipnerf360/counter/orbit_lmb0.002_rotsteps_seed0
"""
import argparse
import json
from pathlib import Path

from ..paths import OUTPUTS, ROOT
from .step_sources import print_report, probe

EXP = "E029"
BLOCKS = (8, 16, 32, 64, 128, 256)
RATE = "coder"
NAME = "step_sources.json"


def output_path(run: Path) -> Path:
    return OUTPUTS / EXP / run.relative_to(OUTPUTS) / NAME


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)
    for run in args.runs:
        run = (run if run.is_absolute() else ROOT / run).resolve()
        report = probe(run, BLOCKS, RATE)
        print_report(report)
        out = output_path(run)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))
        print(f"  wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
