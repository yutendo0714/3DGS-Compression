"""Probe (E070, docs/experiments/E070_aligned_transfer.md): does a render MLP shared across scenes align the
coordinates, so that E055's heads of the entropy model transfer between representations? E055 found that they do not
even between two Scaffold-GS stages of the same scene learnt with different seeds (its reading (i)). Here E055's
probe (gsclab.probes.transfer: the same inputs, heads, bits and calibration) runs on two families of lambda-0.002
runs that share their codec type (COSA's float codec):
  U  the official render MLPs, learnt per scene: O0 (official float COSA) from the official Scaffold-GS 15K
     (E023: stage seed 0) and from E055's stage learnt again with train.seed=1 (new in E070);
  S  E035's shared set S128 (frozen, not sent) with the scene's FiLM (sent): SBF (gsclab.models.cosa_shared_film)
     from A-S128F (E042: stage seed 0, the codec E042's stage B) and from A-S128F learnt again with train.seed=1
     (new in E070).
Settings, each target a lambda-0.002 run of its family (3 scenes x 2 stage seeds):
  S2U, S2S  the same scene from the other stage seed (one source run);
  S3U, S3S  the two other scenes (both stage seeds: four source runs; E055's mask-head forms too, descriptive);
  S1S       the same stage, the other codec seed (SBF codec seed 1 on A-S128F seed 0; runs only if G70 fails).
Reports in outputs/E070/probe/, one JSON per target, in E055's format.

    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer_aligned --settings S2U S2S S3U S3S
"""
import argparse
import json
import time
from pathlib import Path

from ..paths import OUTPUTS
from .transfer import POOL_MIN, POOL_ROWS, as_percent, pooled, representation, self_bits, transfer_bits

EXP = "E070"
SCENES = ("counter", "kitchen", "bonsai")
SETTINGS = ("S2U", "S2S", "S3U", "S3S", "S1S")
FORMS = (None, "residual", "dict", "dict_frozen")      # E055's mask-head forms (MLP, MLP block, DCAE block, frozen table)


def run_path(family: str, scene: str, stage_seed: int, codec_seed: int = 0) -> Path:
    """The lambda-0.002 run of `family` (U: O0, S: SBF) on `scene` from the stage learnt with `stage_seed`."""
    if family == "U":
        if stage_seed == 0:
            return OUTPUTS / "E023" / "mipnerf360" / scene / f"float_lmb0.002_seed{codec_seed}"
        return OUTPUTS / EXP / "mipnerf360" / scene / f"float_lmb0.002_sg1_seed{codec_seed}"
    if stage_seed == 0 and codec_seed == 0:
        return OUTPUTS / "E042" / "mipnerf360" / scene / "shared_film_lmb0.002_s128f_seed0"
    return OUTPUTS / EXP / "mipnerf360" / scene / (f"shared_film_lmb0.002_s128f{'_sg1' if stage_seed else ''}"
                                                   f"_seed{codec_seed}")


def report_path(run: Path) -> Path:
    return OUTPUTS / EXP / "probe" / (run.relative_to(OUTPUTS).as_posix().replace("/", "__") + ".json")


def settings(names) -> list[tuple[str, Path, list[Path]]]:
    """(setting, target, sources) for the requested settings, the targets whose runs (and sources) exist."""
    jobs = []
    for name in names:
        family = name[-1]
        for scene in SCENES:
            for sg in (0, 1):
                if name == "S1S":
                    if sg == 1:
                        continue
                    pair = [run_path("S", scene, 0, 0), run_path("S", scene, 0, 1)]
                    candidates = [(pair[0], [pair[1]]), (pair[1], [pair[0]])]
                elif name.startswith("S2"):
                    candidates = [(run_path(family, scene, sg), [run_path(family, scene, 1 - sg)])]
                else:
                    candidates = [(run_path(family, scene, sg),
                                   [run_path(family, s, q) for s in SCENES if s != scene for q in (0, 1)])]
                for target, sources in candidates:
                    if all((r / "results.json").exists() for r in (target, *sources)):
                        jobs.append((name, target, sources))
    return jobs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="+", default=["S2U", "S2S", "S3U", "S3S"], choices=SETTINGS)
    parser.add_argument("--only", default="", help="targets whose path contains this text (a check)")
    args = parser.parse_args(argv)
    full: dict[Path, dict] = {}
    small: dict[tuple, dict] = {}

    def target_rep(run: Path) -> dict:
        if run not in full:
            full.clear()                                         # one full representation at a time (CPU memory)
            full[run] = representation(run)
        return full[run]

    def source_rep(run: Path, count: int) -> dict:
        key = (run, count)
        if key not in small:
            small[key] = pooled(full[run], count) if run in full else pooled(representation(run), count)
        return small[key]

    for name, target, sources in settings(args.settings):
        if args.only and args.only not in str(target):
            continue
        path = report_path(target)
        report = json.loads(path.read_text()) if path.exists() else {"run": str(target.relative_to(OUTPUTS))}
        if name in report:
            continue
        t0 = time.time()
        r = target_rep(target)
        if "self" not in report:
            report["ledger_mask"] = round(100.0 * r["ledger_mask_bits"] / r["file_bits"], 4)
            report["self"] = as_percent(self_bits(r), r["file_bits"])
        blocks = FORMS if name.startswith("S3") else (None,)
        count = max(POOL_MIN, POOL_ROWS // len(sources))       # S1S, S2: one whole run; S3: 4 x 40k
        source_reps = [source_rep(s, count) for s in sources]
        r = target_rep(target)
        report[name] = {"sources": [str(s.relative_to(OUTPUTS)) for s in sources],
                        **as_percent(transfer_bits(r, source_reps, blocks), r["file_bits"])}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1))
        print(f"[transfer_aligned] {name} {target.relative_to(OUTPUTS)}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
