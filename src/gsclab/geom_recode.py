"""E057 (docs/experiments/E057_geom_context.md): a finished O3 run's scene.bin with its anchor coordinates coded again
by the context-coded octree (gsclab.geomcoder, gsclab.models.context_octree), no training. Per run:

  - transcode: COSA's container decoded once (COSA's decoder); the geometry stream replaced by the smaller of COSA's
    octree and the context-coded one (a form byte first); every other part kept byte for byte (checked);
  - decode check: the new container decoded by a fresh gsclab.models.cosa_orbit_side.GeometryOnly against COSA's
    decoder on the old one: anchors, features, offsets, mask, position and Gaussian scaling identical (torch.equal);
  - ledger: gsclab.bitstream.ledger of the new container, its components summing to len(scene.bin);
  - descriptive: the same geometry stream in E056's container (outputs/E056/<run>/scene.bin, the features-first mask
    coder), decoded by gsclab.models.cosa_orbit_side.CompressedGaussianModel and checked the same way;
  - outputs/E057/<the run's path under outputs/>/: scene.bin, scene_with_mask.bin, geom_recode.json; a W&B analysis
    run (group E057) and the line in docs/experiments/runs.jsonl.

    python -m gsclab.capped --gpu-fraction 0.08 --threads 4 gsclab.geom_recode outputs/E023/mipnerf360/counter/...
"""
import argparse
import json
import time
from pathlib import Path

import torch

from .mask_recode import SOURCE_MODULES, source_module
from .paths import OUTPUTS, ROOT, ensure_cosa_importable

EXP = "E057"


def output_dir(run: Path) -> Path:
    return OUTPUTS / EXP / run.resolve().relative_to(OUTPUTS.resolve())


@torch.no_grad()
def recode(run: Path) -> tuple[dict, bytes, bytes | None]:
    ensure_cosa_importable()
    from .bitstream import components, ledger
    from .models import cosa_orbit, cosa_orbit_side
    from .models.context_octree import transcode_geometry
    from .models.features_first_mask import FloatModel, decoded_state, join, split

    module = source_module(run)
    assert module in SOURCE_MODULES, f"{run}: {module!r} (O3 runs only)"
    cfg = cosa_orbit.load_config(str(run / "config.yaml"))
    official = (run / "scene.bin").read_bytes()
    reference = cosa_orbit.CompressedGaussianModel(cfg.model).cuda()
    FloatModel.decompress(reference, official)
    expected = decoded_state(reference)
    parts = split(reference, official, ours=False)
    t0 = time.perf_counter()
    stream, report = transcode_geometry(reference.anchor_coords, cfg.model.octree_base_node_threshold,
                                        parts["streams"][0], "cuda")
    report["encode_seconds"] = round(time.perf_counter() - t0, 1)
    del reference
    new = join({**parts, "streams": [stream, *parts["streams"][1:]]}, ours=False)

    def check(model_class, data: bytes, ours: bool) -> dict:
        decoder = model_class(cfg.model).cuda()
        t = time.perf_counter()
        decoder.decompress(data)
        seconds = round(time.perf_counter() - t, 1)
        got = decoded_state(decoder)
        counted = ledger(data, decoder)
        new_parts = split(decoder, data, ours=ours)
        del decoder
        return {"decode_seconds": seconds, "decode_check": {k: bool(torch.equal(expected[k], got[k])) for k in expected},
                "ledger": {**components(counted), "total": counted["total"]}, "parts": new_parts}

    alone = check(cosa_orbit_side.GeometryOnly, new, ours=False)
    report.update(official_total=len(official), bytes=len(new), decode_seconds=alone["decode_seconds"],
                  decode_check=alone["decode_check"], ledger=alone["ledger"],
                  other_parts_identical=alone["parts"]["head"] == parts["head"] and alone["parts"]["side"] == parts["side"]
                  and alone["parts"]["streams"][1:] == parts["streams"][1:])
    assert report["ledger"]["total"] == len(new)
    combined = None
    e056 = OUTPUTS / "E056" / run.resolve().relative_to(OUTPUTS.resolve()) / "scene.bin"
    if e056.exists():
        masked = e056.read_bytes()
        probe = cosa_orbit_side.CompressedGaussianModel(cfg.model)
        mparts = split(probe, masked, ours=True)
        del probe
        combined = join({**mparts, "streams": [stream, *mparts["streams"][1:]]}, ours=True)
        both = check(cosa_orbit_side.CompressedGaussianModel, combined, ours=True)
        report["with_mask"] = {"e056_bytes": len(masked), "bytes": len(combined), "decode_check": both["decode_check"],
                               "decode_seconds": both["decode_seconds"], "ledger": both["ledger"]}
    torch.cuda.empty_cache()
    return report, new, combined


def ok(report: dict) -> bool:
    return all(report["decode_check"].values()) and report["other_parts_identical"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--force", action="store_true", help="redo runs that already have a report")
    args = parser.parse_args(argv)
    for run in args.runs:
        run = run.resolve()
        out = output_dir(run)
        if (out / "geom_recode.json").exists() and not args.force:
            print(f"[geom_recode] {out.relative_to(ROOT)}: done before", flush=True)
            continue
        t0 = time.time()
        report, new, combined = recode(run)
        relative = run.relative_to(ROOT.resolve())
        report.update(source_run=str(relative), seconds=round(time.time() - t0, 1))
        good = ok(report) and ("with_mask" not in report or all(report["with_mask"]["decode_check"].values()))
        out.mkdir(parents=True, exist_ok=True)
        (out / "scene.bin").write_bytes(new)
        if combined is not None:
            (out / "scene_with_mask.bin").write_bytes(combined)
        change = 100.0 * (report["bytes"] / report["official_total"] - 1)
        if not args.no_wandb:
            import wandb
            from .launch import WANDB_PROJECT, git_revision, upsert_registry
            name = "/".join(out.relative_to(OUTPUTS).parts)
            wb = wandb.init(project=WANDB_PROJECT, group=EXP, job_type="analysis", name=name, dir=str(ROOT),
                            tags=["geom-recode", *out.relative_to(OUTPUTS).parts[1:3]],
                            config={"source_run": str(relative), "weights": report["weight_bytes"] // 2})
            summary = {"bytes/total": report["bytes"], "bytes/official_total": report["official_total"],
                       "bytes/change_percent": change, "geom/form": report["form"],
                       "geom/official_bytes": report["official_bytes"], "geom/context_bytes": report["context_bytes"],
                       "decode_check/ok": good, **{f"bytes/{k}": v for k, v in report["ledger"].items()}}
            if "with_mask" in report:
                summary.update({"with_mask/bytes": report["with_mask"]["bytes"],
                                "with_mask/change_percent": 100.0 * (report["with_mask"]["bytes"] /
                                                                     report["official_total"] - 1)})
            wb.summary.update(summary)
            report["wandb"] = {"id": wb.id, "url": wb.url}
            (out / "geom_recode.json").write_text(json.dumps(report, indent=1))
            artifact = wandb.Artifact(f"geom-recode-{wb.id}", type="analysis")
            artifact.add_file(str(out / "geom_recode.json"), name="geom_recode.json")
            wb.log_artifact(artifact)
            upsert_registry({"exp": EXP, "name": name, "status": "finished" if good else "failed-check",
                             "output": str(out.relative_to(ROOT)), "wandb": wb.url, "wandb_id": wb.id,
                             "source_run": str(relative), "project_commit": git_revision(ROOT)["commit"],
                             "wall_seconds": report["seconds"]})
            wb.finish()
        else:
            (out / "geom_recode.json").write_text(json.dumps(report, indent=1))
        both = ""
        if "with_mask" in report:
            both = f", with E056's mask {100.0 * (report['with_mask']['bytes'] / report['official_total'] - 1):+.3f}%"
        print(f"[geom_recode] {out.relative_to(ROOT)}: {report['official_total']:,} -> {report['bytes']:,} B "
              f"({change:+.3f}%; geometry {report['official_bytes']:,} -> {report['context_bytes'] + 1:,} B){both}, "
              f"check {'OK' if good else 'FAILED'}, {report['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
