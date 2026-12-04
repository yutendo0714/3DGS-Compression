"""E053 (docs/experiments/E053_anneal_all_arms.md): continue a finished run with E052's A stage, as the run's own
training module: gsclab.models.warmstart with warm.module=<the source's module>, 2,500 more iterations, every learning
rate annealed to 1/100 (warm.anneal=0.01), Adam's state kept (warm.optimizer=keep), the source's seed, no
intermediate evaluation (warm.eval_interval=0).

The job is rebuilt from the source run's launch.json (module, config, overrides, tags, job type, codec flags) as
gsclab.reseed does, and started through gsclab.launch under --exp and --output. Only data.model_path changes (gsclab.launch
sets it to the output) and the warm.* settings are added; the run's name gains the suffix `_anneal` and its tags gain
`anneal`. Shared, unsent parts stay as the source's module keeps them (frozen, outside the optimiser).

    python -m gsclab.anneal_run outputs/E041/mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed0 --exp E053 \
        --output outputs/E053/mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed0_anneal [--dry-run]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .paths import PYTHON, ROOT

WARM_MODULE = "gsclab.models.warmstart"
ITERATIONS = 2500
ANNEAL = 0.01
SUFFIX = "_anneal"


def command(source: Path, exp: str, output: Path, iterations: int = ITERATIONS, anneal: float = ANNEAL,
            eval_interval: int = 0, extra: tuple = (), module: str | None = None, suffix: str = SUFFIX) -> list[str]:
    """The gsclab.launch command that continues `source` with the A stage, under `exp` and `output`; `extra`
    overrides go last (the trial uses them, e.g. data.resolution=4). `module` trains the A stage as another module
    than the source's (E058: gsclab.models.cosa_orbit_qnet on O3 runs; it must load the source's state as it is),
    and `suffix` names the run."""
    if not (source / "results.json").exists() or not (source / "checkpoints" / "final.pt").exists():
        raise ValueError(f"{source}: not finished (needs results.json and checkpoints/final.pt)")
    launch = json.loads((source / "launch.json").read_text())
    if launch["module"] == WARM_MODULE:
        raise ValueError(f"{source}: already a continuation ({WARM_MODULE})")
    overrides = [o for o in launch["overrides"] if not o.startswith("data.model_path=")]
    if any(o.startswith("warm.") for o in overrides):
        raise ValueError(f"{source}: its overrides already carry warm.* settings")
    warm = [f"warm.module={module or launch['module']}", f"warm.source={source}", f"warm.iterations={iterations}",
            "warm.optimizer=keep", f"warm.anneal={anneal:g}", f"warm.eval_interval={eval_interval}"]
    flags = (["--float-codec"] if launch.get("float_codec") else []) + (["--no-ledger"] if launch.get("no_ledger") else [])
    return [str(PYTHON), "-m", "gsclab.launch", "--exp", exp, "--name", launch["name"] + suffix,
            "--module", WARM_MODULE, "--config", launch["config"], "--output", str(output),
            "--job-type", launch.get("job_type", "train"), "--tags", ",".join([*launch.get("tags", []), "anneal"]),
            *flags, "--", *warm, *overrides, *extra]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the finished run to continue")
    parser.add_argument("--exp", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    parser.add_argument("--anneal", type=float, default=ANNEAL)
    parser.add_argument("--extra", nargs="*", default=[], help="overrides added last (trials; E058's model.network_bits)")
    parser.add_argument("--module", help="train the A stage as this module (default: the source's)")
    parser.add_argument("--suffix", default=SUFFIX, help=f"the run name's suffix (default {SUFFIX})")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    source = args.source if args.source.is_absolute() else ROOT / args.source
    output = args.output if args.output.is_absolute() else ROOT / args.output
    cmd = command(source.resolve(), args.exp, output.resolve(), args.iterations, args.anneal, extra=tuple(args.extra),
                  module=args.module, suffix=args.suffix)
    print("[gsclab.anneal_run] " + " ".join(cmd), flush=True)
    return 0 if args.dry_run else subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
