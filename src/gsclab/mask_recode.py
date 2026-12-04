"""E056 (docs/experiments/E056_mask_head.md): a finished O3 run's scene.bin transcoded to the features-first mask
coder (gsclab.models.features_first_mask), no training. Per run:

  - transcode: COSA's container decoded once (COSA's decoder), the mask coded again with every form of
    gsclab.maskcoder, the fewest bytes kept; every other stream kept byte for byte (checked);
  - decode check: the new container decoded by the new decoder (fresh instance) against COSA's decoder on the old
    one: anchors, features, offsets, mask, position and Gaussian scaling identical (torch.equal), so the rendering
    and every image metric are the old run's;
  - ledger: gsclab.bitstream.ledger of the new container, its components summing to len(scene.bin);
  - outputs/E056/<the run's path>/: scene.bin, mask_recode.json; a W&B analysis run (group E056) and the line in
    docs/experiments/runs.jsonl.

    python -m gsclab.capped --gpu-fraction 0.10 --threads 4 gsclab.mask_recode outputs/E023/mipnerf360/counter/...
"""
import argparse
import json
import time
from pathlib import Path

import torch

from . import maskcoder as mc
from .paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E056"
SOURCE_MODULES = ("gsclab.models.cosa_orbit",)


def output_dir(run: Path) -> Path:
    """outputs/E056/<the run's path under outputs/> (e.g. outputs/E056/E023/mipnerf360/counter/orbit_...)."""
    return OUTPUTS / EXP / run.resolve().relative_to(OUTPUTS.resolve())


def source_module(run: Path) -> str:
    launch = json.loads((run / "launch.json").read_text())
    module = launch.get("module", "")
    if module == "gsclab.models.warmstart":                            # an A stage (gsclab.anneal_run) of O3
        from .models.warmstart import target_module
        module = target_module(launch.get("overrides", []))
    return module


@torch.no_grad()
def recode(run: Path, forms=mc.FORMS) -> dict:
    ensure_cosa_importable()
    from scaffold_codec.model import CompressedGaussianModel as FloatModel
    from .bitstream import components, ledger
    from .models import cosa_orbit_ffmask as arm
    from .models.features_first_mask import decoded_state, split, transcode

    module = source_module(run)
    assert module in SOURCE_MODULES, f"{run}: {module!r} (O3 runs only)"
    cfg = arm.load_config(str(run / "config.yaml"))
    official = (run / "scene.bin").read_bytes()
    t0 = time.perf_counter()
    new, report = transcode(arm.CompressedGaussianModel, cfg.model, official, "cuda", forms)
    report["transcode_seconds"] = round(time.perf_counter() - t0, 1)

    reference = arm.CompressedGaussianModel(cfg.model).cuda()
    FloatModel.decompress(reference, official)
    expected = decoded_state(reference)
    old_parts = split(reference, official, ours=False)
    del reference
    decoder = arm.CompressedGaussianModel(cfg.model).cuda()
    t0 = time.perf_counter()
    decoder.decompress(new)
    report["decode_seconds"] = round(time.perf_counter() - t0, 1)
    got = decoded_state(decoder)
    new_parts = split(decoder, new, ours=True)
    report["decode_check"] = {name: bool(torch.equal(expected[name], got[name])) for name in expected}
    mask_index = old_parts["mask_index"]
    report["other_streams_identical"] = old_parts["head"] == new_parts["head"] and all(
        a == b for i, (a, b) in enumerate(zip(old_parts["streams"], new_parts["streams"])) if i != mask_index)
    parts = ledger(new, decoder)
    report["ledger"] = {**components(parts), "total": parts["total"]}
    assert parts["total"] == len(new)
    report["source_ledger"] = json.loads((run / "ledger.json").read_text())
    del decoder
    torch.cuda.empty_cache()
    return report, new


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--force", action="store_true", help="redo runs that already have a report")
    args = parser.parse_args(argv)
    for run in args.runs:
        run = run.resolve()
        out = output_dir(run)
        if (out / "mask_recode.json").exists() and not args.force:
            print(f"[mask_recode] {out.relative_to(ROOT)}: done before", flush=True)
            continue
        t0 = time.time()
        report, new = recode(run)
        relative = run.relative_to(ROOT.resolve())
        report.update(source_run=str(relative), seconds=round(time.time() - t0, 1))
        ok = all(report["decode_check"].values()) and report["other_streams_identical"]
        out.mkdir(parents=True, exist_ok=True)
        (out / "scene.bin").write_bytes(new)
        if not args.no_wandb:
            import wandb
            from .launch import WANDB_PROJECT, git_revision, upsert_registry
            name = "/".join(out.relative_to(OUTPUTS).parts)
            wb = wandb.init(project=WANDB_PROJECT, group=EXP, job_type="analysis", name=name, dir=str(ROOT),
                            tags=["mask-recode", *out.relative_to(OUTPUTS).parts[1:3]],
                            config={"source_run": str(relative), "forms": [mc.FORM_NAMES[f] for f in mc.FORMS]})
            wb.summary.update({"bytes/total": report["bytes"], "bytes/official_total": report["official_bytes"],
                               "bytes/change_percent": 100.0 * (report["bytes"] / report["official_bytes"] - 1),
                               "mask/form": report["form"], "mask/official_bytes": report["official_mask_bytes"],
                               "decode_check/ok": ok, "anchors": report["anchors"],
                               **{f"bytes/{k}": v for k, v in report["ledger"].items()},
                               **{f"mask/{form}/{k}": v for form, d in report["forms"].items() for k, v in d.items()
                                  if v is not None}})
            report["wandb"] = {"id": wb.id, "url": wb.url}
            (out / "mask_recode.json").write_text(json.dumps(report, indent=1))
            artifact = wandb.Artifact(f"mask-recode-{wb.id}", type="analysis")
            artifact.add_file(str(out / "mask_recode.json"), name="mask_recode.json")
            wb.log_artifact(artifact)
            upsert_registry({"exp": EXP, "name": name, "status": "finished" if ok else "failed-check",
                             "output": str(out.relative_to(ROOT)), "wandb": wb.url, "wandb_id": wb.id,
                             "source_run": str(relative), "project_commit": git_revision(ROOT)["commit"],
                             "wall_seconds": report["seconds"]})
            wb.finish()
        else:
            (out / "mask_recode.json").write_text(json.dumps(report, indent=1))
        change = 100.0 * (report["bytes"] / report["official_bytes"] - 1)
        print(f"[mask_recode] {out.relative_to(ROOT)}: {report['official_bytes']:,} -> {report['bytes']:,} B "
              f"({change:+.3f}%), form {report['form']}, check {'OK' if ok else 'FAILED'} "
              f"{report['decode_check']} streams {report['other_streams_identical']}, {report['seconds']:.0f} s",
              flush=True)


if __name__ == "__main__":
    main()
