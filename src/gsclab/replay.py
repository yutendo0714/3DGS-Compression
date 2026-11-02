"""Re-log a finished job from its run directory into the current W&B project.

For jobs that were tracked in the wrong place: replays `metrics.jsonl`, then records the
same summary, files artifact and registry line as `gsclab.launch` (the registry line of
that output directory is replaced, not duplicated).

    python -m gsclab.replay --output outputs/scaffold15k/deep_blending/playroom \
        --tags scaffold15k,deep_blending,playroom --job-type scaffold --no-ledger

With `--resummarize`, the job's own W&B run is resumed instead and only the summary,
files artifact and registry line are redone (e.g. after "finished-summary-failed").
"""
import argparse
import json
import sys
from pathlib import Path

from .launch import WANDB_PROJECT, MetricsTailer, finish_run, start_run
from .paths import REGISTRY, ROOT


def registry_record(output: Path) -> dict | None:
    if not REGISTRY.exists():
        return None
    relative = str(output.relative_to(ROOT))
    records = [json.loads(line) for line in REGISTRY.read_text().splitlines()]
    matches = [record for record in records if record.get("output") == relative]
    return matches[-1] if matches else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tags", help="comma separated; default: from launch.json")
    parser.add_argument("--job-type", help="default: from launch.json")
    parser.add_argument("--float-codec", action="store_true")
    parser.add_argument("--no-ledger", action="store_true")
    parser.add_argument("--resummarize", action="store_true",
                        help="redo only the summary of the job's own W&B run")
    args = parser.parse_args(argv)

    output = Path(args.output)
    output = (output if output.is_absolute() else ROOT / output).resolve()
    launch = json.loads((output / "launch.json").read_text())
    if args.resummarize:
        import wandb
        record = registry_record(output)
        run = wandb.init(project=WANDB_PROJECT, id=launch["wandb"]["id"], resume="must", dir=str(ROOT))
        finish_run(run, output, launch, record["returncode"], record["wall_seconds"])
        print(f"[gsclab.replay] resummarized {launch['exp']}/{launch['name']} -> {run.url}")
        return 0
    launch["replayed_from"] = launch.pop("wandb", None)
    if args.tags:
        launch["tags"] = [tag for tag in args.tags.split(",") if tag]
    if args.job_type:
        launch["job_type"] = args.job_type
    launch["float_codec"] = launch.get("float_codec", False) or args.float_codec
    launch["no_ledger"] = launch.get("no_ledger", False) or args.no_ledger

    record = registry_record(output)
    returncode = record["returncode"] if record else int(not (output / "results.json").exists())
    elapsed = record["wall_seconds"] if record else 0.0

    run = start_run(launch)
    MetricsTailer(output / "metrics.jsonl", run).poll()
    finish_run(run, output, launch, returncode, elapsed)
    (output / "launch.json").write_text(json.dumps(launch, indent=2))
    print(f"[gsclab.replay] {launch['exp']}/{launch['name']} -> {launch['wandb']['url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
