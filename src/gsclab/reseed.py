"""Run a finished run again with another seed and nothing else changed (E043: seed 1 of each development arm).

The job is rebuilt from the source run's launch.json (module, config, overrides, tags, job type, container) and
started through gsclab.launch under --exp and --output. Only train.seed changes (and data.model_path, which
gsclab.launch sets to the output); the run's name has its seed tag replaced and its tags gain the new seed's.

    python -m gsclab.reseed outputs/E041/mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed0 --seed 1 \
        --exp E043 --output outputs/E043/mipnerf360/counter/shared_prior_lmb0.002_ol_d128_pd6_seed1
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from .paths import PYTHON, ROOT


def command(source: Path, seed: int, exp: str, output: Path) -> list[str]:
    """The gsclab.launch command of `source`'s job with train.seed=`seed`, under `exp` and `output`."""
    if not (source / "results.json").exists():
        raise ValueError(f"{source}: not finished (no results.json)")
    launch = json.loads((source / "launch.json").read_text())
    overrides = [o for o in launch["overrides"] if not o.startswith("data.model_path=")]
    seeds = [o for o in overrides if o.startswith("train.seed=")]
    if len(seeds) != 1:
        raise ValueError(f"{source}: expected one train.seed override, found {seeds}")
    old = seeds[0].split("=", 1)[1]
    if not launch["name"].endswith(f"_seed{old}"):
        raise ValueError(f"{source}: the run name {launch['name']} does not end in its seed tag _seed{old}")
    name = launch["name"][: -len(f"_seed{old}")] + f"_seed{seed}"
    overrides = [f"train.seed={seed}" if o.startswith("train.seed=") else o for o in overrides]
    flags = (["--float-codec"] if launch.get("float_codec") else []) + (["--no-ledger"] if launch.get("no_ledger") else [])
    return [str(PYTHON), "-m", "gsclab.launch", "--exp", exp, "--name", name, "--module", launch["module"],
            "--config", launch["config"], "--output", str(output), "--job-type", launch.get("job_type", "train"),
            "--tags", ",".join([*launch.get("tags", []), f"seed{seed}"]), *flags, "--", *overrides]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="the finished run to repeat")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    cmd = command(args.source.resolve(), args.seed, args.exp, args.output.resolve())
    print("[gsclab.reseed] " + " ".join(cmd), flush=True)
    return 0 if args.dry_run else subprocess.run(cmd, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
