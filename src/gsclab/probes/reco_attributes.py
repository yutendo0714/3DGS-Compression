"""E008 (ReCo-R): shared structure in the latent, offset and Gaussian-scaling streams.

For each stream: a prototype mean-shift oracle (k-means on the residuals, the shifted
residual coded with COSA's own scale index; indices per element or per 8³/16³ block,
fp16 dictionary and empirical index entropy charged, as E002's ReCo-A), and for the latent
a two-pass spatial context (odd Morton anchors predicted from their k nearest even
anchors; fit on half of the odd anchors, scored on the other half, shrink taken on the fit
half, fp16 weights charged). See docs/experiments/E008_reco_attributes.md.

    python -m gsclab.probes.reco_attributes --run outputs/E003/deep_blending/playroom/int_lmb0.004_qat5k
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from ..bitstream import ensure_cosa_importable, ledger
from ..paths import OUTPUTS, ROOT
from . import pilot0

CLUSTERS = (16, 64, 256)
BLOCKS = (8, 16)
NEIGHBOURS = (1, 4, 8)


def stream_residuals(encoder, decoded, result, streams):
    """{stream: (continuous residual in steps, scale index, owning anchor)} with round(residual) = symbols."""
    n = int(decoded.anchor.shape[0])
    anchors = torch.arange(n, device="cuda")
    mask = decoded.hard_offset_mask.bool()
    channels = encoder.cfg.anchor_latent_channels
    symbols = torch.stack([streams[f"anchor_latent_{i}"]["symbols"].reshape(-1) for i in range(channels)], 1).cuda().float()
    levels = torch.stack([streams[f"anchor_latent_{i}"]["levels"].reshape(-1) for i in range(channels)], 1).cuda()
    step = pilot0.coding_step(encoder, "anchor_latent")
    latent = symbols + (encoder.anchor_latents.detach() - decoded.anchor_latents.detach()).float() / step
    off = latent.round() != symbols   # fixed-point reconstruction can move a value across a .5 boundary
    assert off.float().mean() < 1e-5, float(off.float().mean())
    out = {"anchor_latent": (torch.where(off, symbols, latent), levels, anchors)}
    offset = pilot0.attribute_residual(encoder, result, "offset", mask).reshape(-1, 3).float()
    out["offset"] = (offset, streams["offset"]["levels"].cuda().reshape(-1, 3),
                     anchors[:, None].expand_as(mask)[mask])
    scaling = pilot0.attribute_residual(encoder, result, "gaussian_scaling").float()
    out["gaussian_scaling"] = (scaling, streams["gaussian_scaling"]["levels"].cuda().reshape(scaling.shape), anchors)
    for name, (residual, _, _) in out.items():
        expected = streams[name]["symbols"].cuda().float().reshape(residual.shape) if name != "anchor_latent" else symbols
        assert torch.equal(residual.round(), expected), name
    return out


def prototype_oracle(residual, levels, owner, coords, total_bits):
    base = float(pilot0.model_bits(residual.round(), levels).sum())
    items, width = residual.shape
    report = {"base_bits": base}
    for clusters in CLUSTERS:
        centroids, assign = pilot0.kmeans(residual, clusters)
        dictionary = clusters * width * 16
        shifted = float(pilot0.model_bits((residual - centroids[assign]).round(), levels).sum())
        entry = {"per_element": base - shifted - pilot0.entropy_bits(assign) * items - dictionary}
        cost = torch.stack([pilot0.model_bits((residual - c).round(), levels).sum(1) for c in centroids], 1)
        for size in BLOCKS:
            _, block = torch.unique(coords[owner] // size, dim=0, return_inverse=True)
            block_cost = torch.zeros(int(block.max()) + 1, clusters, device="cuda").index_add_(0, block, cost)
            choice = block_cost.argmin(1)
            entry[f"block{size}"] = (base - float(block_cost.gather(1, choice[:, None]).sum())
                                     - pilot0.entropy_bits(choice) * len(choice) - dictionary)
        report[str(clusters)] = {k: 100 * v / total_bits for k, v in entry.items()}
    return report


def latent_spatial(residual, levels, decoded, total_bits):
    from scipy.spatial import cKDTree
    from scaffold_codec.entropy import indexed_gaussian_scale

    n = len(residual)
    sigma = indexed_gaussian_scale(levels.float())
    z = residual.round() / sigma
    latent = decoded.anchor_latents.detach().float()
    coords = decoded.anchor_coords.cpu().numpy().astype(np.float64)
    index = torch.arange(n, device="cuda")
    even, odd = index[index % 2 == 0], index[index % 2 == 1]
    order = odd[torch.randperm(len(odd), generator=torch.Generator(device="cuda").manual_seed(0), device="cuda")]
    fit = torch.zeros(n, dtype=torch.bool, device="cuda")
    score = torch.zeros(n, dtype=torch.bool, device="cuda")
    fit[order[: len(order) // 2]] = True
    score[order[len(order) // 2:]] = True
    tree = cKDTree(coords[even.cpu().numpy()])
    base = float(pilot0.model_bits(residual[odd].round(), levels[odd])[score[odd]].sum())
    report = {}
    for k in NEIGHBOURS:
        _, neighbours = tree.query(coords[odd.cpu().numpy()], k=k)
        neighbours = even[torch.as_tensor(neighbours, device="cuda").reshape(len(odd), k)]
        inputs = torch.cat((z[neighbours].mean(1), latent[neighbours].mean(1)), 1)
        new, predictor_bits, r2 = pilot0.conditional_bits(z[odd], residual[odd], sigma[odd], odd, inputs, fit, score, "linear")
        saving = (base - new) * (len(odd) / int(score.sum())) - predictor_bits
        report[f"k{k}"] = {"r2_per_channel_mean": r2, "odd_latent_bits_reduction_pct": 100 * (1 - new / base),
                           "net_saving_pct_of_total": 100 * saving / total_bits}
    return report


def report_for(encoder, decoded, result, streams, parts):
    total_bits = 8 * parts["total"]
    coords = decoded.anchor_coords.long()
    out = {}
    for name, (residual, levels, owner) in stream_residuals(encoder, decoded, result, streams).items():
        entry = {"share_of_total": 100 * parts[name] / parts["total"],
                 "prototype": prototype_oracle(residual, levels, owner, coords, total_bits)}
        if name == "anchor_latent":
            entry["spatial"] = latent_spatial(residual, levels, decoded, total_bits)
        best = max([v for m in entry["prototype"] if m != "base_bits" for v in entry["prototype"][m].values()]
                   + [v["net_saving_pct_of_total"] for v in entry.get("spatial", {}).values()])
        entry["best_net_saving_pct_of_total"] = best
        out[name] = entry
    return out


def main(argv=None):
    ensure_cosa_importable()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="finished COSA-GS int run directory")
    parser.add_argument("--no-wandb", action="store_true")
    args = parser.parse_args(argv)
    run_dir = Path(args.run)
    run_dir = (run_dir if run_dir.is_absolute() else ROOT / run_dir).resolve()
    relative = run_dir.relative_to(OUTPUTS)
    out_dir = OUTPUTS / "E008" / Path(*relative.parts[1:])
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    cfg, bitstream, encoder, decoded, result, streams = pilot0.load_run(run_dir)
    report = {"run": str(relative), "streams": report_for(encoder, decoded, result, streams, ledger(bitstream, decoded))}
    report["seconds"] = time.time() - start
    path = out_dir / "reco_attributes.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v["best_net_saving_pct_of_total"] for k, v in report["streams"].items()}, indent=2))
    print(f"[reco_attributes] wrote {path}")

    if not args.no_wandb:
        import wandb
        from ..launch import WANDB_PROJECT, flatten, git_revision, upsert_registry

        run = wandb.init(project=WANDB_PROJECT, group="E008", job_type="analysis",
                         name=f"E008/{'/'.join(relative.parts[1:])}",
                         tags=["reco-attributes", *relative.parts[1:3]], dir=str(ROOT), config={"source_run": str(relative)})
        for key, value in flatten("", report["streams"]).items():
            run.summary[key] = value
        artifact = wandb.Artifact(f"reco-attributes-{run.id}", type="analysis")
        artifact.add_file(str(path), name="reco_attributes.json")
        run.log_artifact(artifact)
        upsert_registry({"exp": "E008", "name": "/".join(relative.parts[1:]), "status": "finished",
                         "output": str(path.relative_to(ROOT)), "wandb": run.url, "wandb_id": run.id,
                         "source_run": str(relative), "project_commit": git_revision(ROOT)["commit"],
                         "wall_seconds": round(report["seconds"], 1)})
        run.finish()


if __name__ == "__main__":
    main()
