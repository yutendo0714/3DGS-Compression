"""E007 (Set-R): how much the offsets of one anchor tell about each other.

COSA codes every active offset from the context alone. Here each active offset's
standardised residual is predicted from the offsets of the same anchor decoded before it
(slot order): their values, standardised residuals and mask bits, plus its own slot index
and the anchor's position scaling. Fit on half of the anchors, scored on the other half
(scaled to all anchors), fp16 predictor weights charged, as E002's cross-attribute probe
(docs/experiments/E007_set_offset_geometry.md).

    python -m gsclab.probes.set_offsets --run outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
"""
import argparse
import json
import time
from pathlib import Path

import torch

from ..bitstream import ensure_cosa_importable, ledger
from ..paths import OUTPUTS, ROOT
from . import pilot0


def intra_anchor_inputs(mask, values, z, position):
    """Decoder-side inputs of every active slot (rows in the offset stream's order)."""
    n, slots = mask.shape
    anchor = torch.arange(n, device=mask.device)[:, None].expand_as(mask)[mask]
    slot = torch.arange(slots, device=mask.device)[None, :].expand_as(mask)[mask]
    earlier = mask[anchor] & (torch.arange(slots, device=mask.device)[None, :] < slot[:, None])
    z_full = torch.zeros(n, slots, 3, device=mask.device)
    z_full[mask] = z
    keep = earlier[:, :, None].float()
    inputs = torch.cat(((values[anchor] * keep).reshape(len(anchor), -1), (z_full[anchor] * keep).reshape(len(anchor), -1),
                        earlier.float(), torch.nn.functional.one_hot(slot, slots).float(), position[anchor]), 1)
    return inputs, anchor, earlier.any(1)


def report_for(encoder, decoded, result, streams, parts):
    from scaffold_codec.entropy import indexed_gaussian_scale

    n = int(decoded.anchor.shape[0])
    mask = decoded.hard_offset_mask.bool()
    residual = pilot0.attribute_residual(encoder, result, "offset", mask).reshape(-1, 3).float()
    symbols = streams["offset"]["symbols"].cuda().float().reshape(residual.shape)
    levels = streams["offset"]["levels"].cuda().reshape(residual.shape)
    assert torch.equal(residual.round(), symbols)
    sigma = indexed_gaussian_scale(levels.float())
    z = symbols / sigma
    values = decoded.offset.detach() * mask[:, :, None]
    inputs, anchor, has_earlier = intra_anchor_inputs(mask, values, z, decoded.log_position_scaling.detach().reshape(n, -1))
    generator = torch.Generator(device="cuda").manual_seed(0)
    order = torch.randperm(n, generator=generator, device="cuda")
    fit = torch.zeros(n, dtype=torch.bool, device="cuda")
    fit[order[: n // 2]] = True
    score = ~fit
    bits = pilot0.model_bits(symbols, levels)
    base = float(bits[score[anchor]].sum())
    scale_up = len(anchor) / int(score[anchor].sum())
    report = {"anchors": n, "active_slots": len(anchor), "fraction_with_earlier_slot": float(has_earlier.float().mean()),
              "offset_stream_share_of_total": parts["offset"] / parts["total"]}
    for kind in ("linear", "mlp"):
        new, predictor_bits, r2 = pilot0.conditional_bits(z, residual, sigma, anchor, inputs, fit, score, kind)
        saving = (base - new) * scale_up - predictor_bits
        report[kind] = {"r2_per_coordinate_mean": r2, "stream_bits_reduction_pct": 100 * (1 - new / base),
                        "net_saving_pct_of_total": 100 * saving / (8 * parts["total"])}
    return report


def main(argv=None):
    ensure_cosa_importable()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="finished COSA-GS int run directory")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    run_dir = Path(args.run)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    relative = run_dir.relative_to(OUTPUTS)
    out_dir = OUTPUTS / "E007" / Path(*relative.parts[1:])
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    cfg, bitstream, encoder, decoded, result, streams = pilot0.load_run(run_dir)
    report = {"run": str(relative), **report_for(encoder, decoded, result, streams, ledger(bitstream, decoded))}
    report["seconds"] = time.time() - start
    path = out_dir / "set_offsets.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"[set_offsets] wrote {path}")

    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, flatten, git_revision, upsert_registry

        run = wandb.init(project=WANDB_PROJECT, group="E007", job_type="analysis",
                         name=f"E007/{'/'.join(relative.parts[1:])}",
                         tags=["set-offsets", *relative.parts[1:3]], dir=str(ROOT), config={"source_run": str(relative)})
        for key, value in flatten("", {k: v for k, v in report.items() if k != "run"}).items():
            run.summary[key] = value
        artifact = wandb.Artifact(f"set-offsets-{run.id}", type="analysis")
        artifact.add_file(str(path), name="set_offsets.json")
        run.log_artifact(artifact)
        upsert_registry({"exp": "E007", "name": "/".join(relative.parts[1:]), "status": "finished",
                         "output": str(path.relative_to(ROOT)), "wandb": run.url, "wandb_id": run.id,
                         "source_run": str(relative), "project_commit": git_revision(ROOT)["commit"],
                         "wall_seconds": round(report["seconds"], 1)})
        run.finish()


if __name__ == "__main__":
    main()
