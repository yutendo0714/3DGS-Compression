"""How much E047's geometric embedding e varies across the anchors, and how wide the margin of its dictionary's
attention is (descriptive; E047's note, 2026-11-27: GD's attention sent every anchor to one entry).

- the normalised descriptors: mean |x| and the mean over dimensions of the standard deviation over anchors;
- e (before the dictionary block): the norm of its mean over anchors against the norm of its per-dimension
  standard deviation (a large mean is a component every anchor shares);
- with a dictionary (GD): the logits' margin between the top two entries, and the share of anchors whose top entry
  is the most common one.

Run from third_party/COSA-GS (as gsclab.probes.dict_usage):
    PYTHONPATH=../../src:. python -m gsclab.capped --gpu-fraction 0.06 --threads 4 gsclab.probes.geo_spread <run> [...]
"""
import sys
from pathlib import Path

import torch

from .dict_usage import load


@torch.no_grad()
def spread(run: Path) -> dict:
    model = load(run)
    normed = (model.geo_refresh() - model.geo_shift) / model.geo_scale          # the descriptors (N, 25)
    plain = model.geo_encoder(normed)                                         # e before the dictionary (N, 32)
    out = {"run": str(run), "anchors": int(normed.shape[0]),
           "descriptor_mean_abs": float(normed.abs().mean()), "descriptor_std": float(normed.std(0).mean()),
           "e_mean_norm": float(plain.mean(0).norm()), "e_std_norm": float(plain.std(0).norm())}
    if getattr(model.cfg, "geo_dict_entries", 0):
        logits = model.geo_dict_query(plain) @ model.geo_dict_key(model.geo_dict_table).T / model.geo_dict_log_tau.exp()
        top2 = logits.topk(2, dim=1).values
        winner = logits.argmax(1)
        common = winner.mode().values
        out.update(margin_mean=float((top2[:, 0] - top2[:, 1]).mean()), margin_min=float((top2[:, 0] - top2[:, 1]).min()),
                   top_entry=int(common), top_entry_share=float((winner == common).float().mean()))
    return out


def main(argv=None):
    for path in (sys.argv[1:] if argv is None else argv):
        r = spread(Path(path))
        line = (f"{r['run']}: {r['anchors']} anchors; descriptors mean |x| {r['descriptor_mean_abs']:.3f}, std {r['descriptor_std']:.3f}; "
                f"e mean norm {r['e_mean_norm']:.2f}, std norm {r['e_std_norm']:.2f}")
        if "margin_mean" in r:
            line += (f"; logit margin top1-top2 mean {r['margin_mean']:.2f} (min {r['margin_min']:.2f}), "
                     f"top entry {r['top_entry']} for {r['top_entry_share']:.4f} of the anchors")
        print(line)


if __name__ == "__main__":
    main()
