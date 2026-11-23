"""How a trained codec uses its dictionary (E033's OD, E037's OSD): which entries the attention reads, how peaked it
is, and how large the dictionary's contribution to the context is (the descriptive part of those notes).

For each run (final.pt in eval mode, the trained state; nothing changes), over all anchors:
- usage: the mean attention weight of every entry (sorted, and by entry for runs that share one dictionary), the
  share of the mass in the top 1 / 4 / 16 entries, and the effective number of entries exp(H(mean attention));
- peakedness: the mean over anchors of exp(H(attention of the anchor)) (1 = one entry per anchor);
- contribution: the RMS of the dictionary's term divided by the RMS of the context it is added to.
E033 (dictionary on the fused context c), E037 (slice 0's query [c] of the slice heads) and the decoded-geometry
block of gsclab.models.cosa_orbit_geo (the dictionary on the geometric embedding e) are read the same way.

    python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.dict_usage <run> ...
"""
import argparse
import json
from pathlib import Path

import torch

from ..bitstream import model_and_config_loader
from ..paths import ensure_cosa_importable


def load(run: Path):
    ensure_cosa_importable()
    model_class, load_config = model_and_config_loader(run, int_codec=False)
    cfg = load_config(str(run / "config.yaml"))
    model = model_class(cfg.model).cuda()
    model.restore_model_state(torch.load(run / "checkpoints" / "final.pt", map_location="cpu", weights_only=False))
    model.eval()
    return model


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * p.clamp_min(1e-12).log()).sum(-1)


@torch.no_grad()
def usage(run: Path) -> dict:
    model = load(run)
    if hasattr(model, "dict_attention") and getattr(model, "dict_active", False):        # E033: c' = c + FFN(A D)
        context = model.construct_anchor_geometry_context()
        fused = model.quantize_anchor_latent(context)[0]           # c' (with the dictionary's term)
        attention = model.dict_last_attention
        plain = fused - model.dict_ffn(attention @ model.dict_table)
        term = fused - plain
    elif getattr(model, "slices_active", False) and model.feat_slice_entropy.entries:      # E037: slice 0's query
        heads = model.feat_slice_entropy
        plain = model.construct_anchor_context()[0]
        attention = torch.softmax(heads.queries[0](plain) @ heads.key(heads.table).T / heads.log_tau.exp(), -1)
        term = heads.ffn(attention @ heads.table)
    elif getattr(model, "geo_active", False) and model.cfg.geo_dict_entries:               # E047: e' = e + FFN(A D)
        model.geo_embedding()
        attention = model.geo_last_attention
        plain = model.geo_encoder((model.geo_refresh() - model.geo_shift) / model.geo_scale)
        term = model.geo_dict_ffn(attention @ model.geo_dict_table)
    else:
        raise ValueError(f"{run}: no dictionary")
    mean = attention.mean(0)
    order = mean.sort(descending=True).values
    rms = lambda t: float(t.square().mean().sqrt())  # noqa: E731
    return {"run": str(run), "entries": int(mean.numel()), "anchors": int(attention.shape[0]),
            "mean_weight_sorted": [round(float(v), 5) for v in order],
            "mean_weight": [round(float(v), 6) for v in mean],          # by entry, to compare runs sharing a dictionary
            "top_share": {k: float(order[:k].sum()) for k in (1, 4, 16)},
            "effective_entries": float(entropy(mean).exp()),
            "per_anchor_effective_entries": float(entropy(attention).exp().mean()),
            "contribution_rms_ratio": rms(term) / max(rms(plain), 1e-12)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for run in args.runs:
        result = usage(run.resolve())
        (run / "dict_usage.json").write_text(json.dumps(result, indent=1))
        print(f"{run}: effective entries {result['effective_entries']:.1f} of {result['entries']}, per anchor "
              f"{result['per_anchor_effective_entries']:.2f}, top-1/4/16 share "
              + " / ".join(f"{v:.2f}" for v in result["top_share"].values())
              + f", contribution {result['contribution_rms_ratio']:.3f} of the context's RMS", flush=True)


if __name__ == "__main__":
    main()
