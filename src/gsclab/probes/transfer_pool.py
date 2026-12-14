"""Probe (E073, docs/experiments/E073_pool_aligned_transfer.md): in the space E035's shared render set aligns (S128,
frozen, with the scene's FiLM), does a head learnt on many scenes move to other scenes? E070 found that the mask head
moves between two Scaffold-GS stages of one scene (S2S: rho 0.97) but keeps only 0.23 of SELF's saving when learnt
on the two other development scenes (S3S). Here E055's probe (gsclab.probes.transfer: the same inputs, heads, bits
and calibration) runs on E070's six SBF targets with new sources: SBF (gsclab.models.cosa_shared_film, lambda 0.002,
codec seed 0) from A-S128F on E055's twelve DL3DV scenes (E073's runs).
Settings (every one on E070's six S targets; SELF and the ledger's mask are copied from E070's reports, so rho has
S3S's denominator):
  S4S              the twelve scenes, 40,000 anchors each (E055's S4): every head, MS in its four forms (the verdict);
  S4Sin, S4Sout    the six scenes E035 learnt S128 on (E041's six) / the six it did not (E046's first six), 40,000 each;
  N4a-c, N8a-c, N12  the scene-count curve at 160,000 rows in all (E070's S3S): three draws of 4 and of 8 scenes
                   (numpy default_rng(73)) and all twelve; each source gives the first rows of its 40,000.
The settings other than S4S report MS (MLP only) alone. Reports in outputs/E073/probe/, one JSON per target.

    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer_pool
    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.transfer_pool --trial <SBF run> --only counter
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..paths import OUTPUTS
from . import transfer as tr
from .transfer_aligned import FORMS, SCENES, run_path
from .transfer_aligned import report_path as e070_report

EXP = "E073"
DL3DV_SCENES = tr.DL3DV_SCENES           # E055's S4 order: E041's six, then E046's first six
INSIDE = DL3DV_SCENES[:6]                # E041's six: the first six of E035's eight, which S128 was learnt on
OUTSIDE = DL3DV_SCENES[6:]
PER_SOURCE = tr.POOL_MIN                 # 40,000 anchors per source (E055's S4)
CURVE_ROWS = tr.POOL_ROWS                # 160,000 rows in all for the curve (E070's S3S)
DRAWS, DRAW_SEED = 3, 73
JUDGED = "S4S"
TRIAL_SETTINGS = ("S4S", "N4a")          # the trial runs one setting of each kind


def source_run(scene: str) -> Path:
    """E073's SBF run on a DL3DV scene (its name's first 16 characters)."""
    return OUTPUTS / EXP / "dl3dv" / scene / "shared_film_lmb0.002_s128f_seed0"


def curve() -> dict[str, tuple[str, ...]]:
    """The curve's draws, in order: N4a-c and N8a-c from default_rng(73), then N12 (all twelve)."""
    rng = np.random.default_rng(DRAW_SEED)
    out = {}
    for k in (4, 8):
        for i in range(DRAWS):
            pick = sorted(int(j) for j in rng.choice(len(DL3DV_SCENES), size=k, replace=False))
            out[f"N{k}{'abc'[i]}"] = tuple(DL3DV_SCENES[j] for j in pick)
    out["N12"] = DL3DV_SCENES
    return out


def pools() -> dict[str, tuple[tuple[str, ...], int]]:
    """setting -> (its source scenes, rows per source)."""
    out = {"S4S": (DL3DV_SCENES, PER_SOURCE), "S4Sin": (INSIDE, PER_SOURCE), "S4Sout": (OUTSIDE, PER_SOURCE)}
    out.update({name: (scenes, CURVE_ROWS // len(scenes)) for name, scenes in curve().items()})
    return out


SETTINGS = tuple(pools())


def targets() -> list[Path]:
    """E070's six S targets: SBF lambda 0.002 codec seed 0 from the stage learnt with seed 0 (E042) and 1 (E070)."""
    return [run_path("S", scene, sg) for scene in SCENES for sg in (0, 1)]


def report_path(run: Path, folder: str = "probe") -> Path:
    return OUTPUTS / EXP / folder / (run.relative_to(OUTPUTS).as_posix().replace("/", "__") + ".json")


def settings(names, trial: Path | None = None) -> list[tuple[str, Path, list[Path], int]]:
    """(setting, target, sources, rows per source) for the targets whose run, E070 report and sources exist; with
    `trial`, that run is every setting's only source."""
    table, jobs = pools(), []
    for name in names:
        scenes, rows = table[name]
        sources = [trial] if trial else [source_run(s) for s in scenes]
        for target in targets():
            if e070_report(target).exists() and all((r / "results.json").exists() for r in (target, *sources)):
                jobs.append((name, target, sources, rows))
    return jobs


def first_rows(rep: dict, count: int) -> dict:
    """The first `count` rows of a pooled run: its rows come in a fixed random order, so these are a uniform draw."""
    out = {key: rep[key][:count] for key in ("m", "ms", "me", "mc", "gs", "ps", "fe")}
    out["streams"] = {name: {k: v[:count] for k, v in stream.items()} for name, stream in rep["streams"].items()}
    return out


def moved_mask(rep: dict, sources: list[dict]) -> dict:
    """MS (MLP only) fitted on the pooled sources, applied unchanged and with the per-slot bias refitted on `rep`."""
    x, m = tr.pool(sources, "ms")
    head = tr.train_mask(x, m, "ms")
    logits = tr.mask_logits(head, rep["ms"])
    return {"ms": tr.mask_bits(logits, rep["m"]),
            "ms_calibrated": tr.mask_bits(logits, rep["m"], tr.slot_bias(logits, rep["m"]))}


def new_report(target: Path) -> dict:
    """A target's report, started from E070's: the run, the ledger's mask and SELF (the same computation)."""
    e070 = json.loads(e070_report(target).read_text())
    return {"run": e070["run"], "ledger_mask": e070["ledger_mask"], "self": e070["self"], "self_from": "E070"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    parser.add_argument("--only", default="", help="targets whose path contains this text (a check)")
    parser.add_argument("--trial", default="", help="the queue's trial: this SBF run is every setting's only source "
                                                    "(S4S and N4a); reports in outputs/E073/_trial/probe/")
    args = parser.parse_args(argv)
    trial = Path(args.trial).resolve() if args.trial else None
    names = [s for s in args.settings if s in TRIAL_SETTINGS] if trial else args.settings
    folder = "_trial/probe" if trial else "probe"
    full: dict[Path, dict] = {}
    pooled: dict[Path, dict] = {}

    def target_rep(run: Path) -> dict:
        if run not in full:
            full.clear()                                         # one full representation at a time (CPU memory)
            full[run] = tr.representation(run)
        return full[run]

    def source_rep(run: Path, rows: int) -> dict:
        if run not in pooled:
            pooled[run] = tr.pooled(tr.representation(run), PER_SOURCE)
        return first_rows(pooled[run], rows)

    jobs = sorted(settings(names, trial), key=lambda job: str(job[1]))   # by target (stable): each target's
    for name, target, sources, rows in jobs:                              # representation is computed once
        if args.only and args.only not in str(target):
            continue
        path = report_path(target, folder)
        report = json.loads(path.read_text()) if path.exists() else new_report(target)
        if name in report:
            continue
        t0 = time.time()
        source_reps = [source_rep(s, rows) for s in sources]
        r = target_rep(target)
        if r["file_bits"] / 8 != (target / "scene.bin").stat().st_size:
            raise SystemExit(f"{target}: the ledger's total is not len(scene.bin)")
        bits = tr.transfer_bits(r, source_reps, FORMS) if name == JUDGED else moved_mask(r, source_reps)
        report[name] = {"sources": [str(s.relative_to(OUTPUTS)) if s.is_relative_to(OUTPUTS) else str(s)
                                    for s in sources],
                        "rows_per_source": rows, **tr.as_percent(bits, r["file_bits"])}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1))
        print(f"[transfer_pool] {name} {target.relative_to(OUTPUTS)}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
