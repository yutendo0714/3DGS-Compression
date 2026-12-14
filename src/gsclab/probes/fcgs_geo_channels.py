"""E074's description per channel (docs/experiments/E074_fcgs_geo_context.md, phase 1: "チャネルごとの減り"; not part of
its rule): geo's ideal bits per channel (opacity; scale 1-3; rotation 1-4) on every part of the 20 dev scenes, for
each finished phase-1 arm (its checkpoint; gsclab.fcgs_geo_train.trained), E069's FM (lambda 4e-4, seed 0, 80,000
steps: its geo parts and geo block) and F0 (as released). The training module records only geo's total, and it is
not changed while E074 runs; this reads the checkpoints afterwards. The totals equal the runs' own final dev
evaluation (the same rows, chunks and mixture; checked per arm in the report).
Reports in outputs/E074/explore/channels/<name>.json.

    python -m gsclab.capped --gpu-fraction 0.165 --threads 4 gsclab.probes.fcgs_geo_channels
"""
import argparse
import json
import time
from pathlib import Path

import torch

from ..paths import OUTPUTS

RUNS = OUTPUTS / "E074" / "explore" / "lmb0.0004"
REPORTS = OUTPUTS / "E074" / "explore" / "channels"
E069_FM = OUTPUTS / "E069" / "lmb0.0004" / "FM_seed0_80k" / "checkpoint.pt"
CHANNELS = ("opacity", "scale_1", "scale_2", "scale_3", "rot_1", "rot_2", "rot_3", "rot_4")


@torch.no_grad()
def channel_bits(model, p: dict, extra=None, g=None) -> torch.Tensor:
    """geo's ideal bits per channel [8] of one prepared part (gsclab.fcgs_geo.geo_bits' rows, chunks and mixture)."""
    from ..fcgs_dict import ROW_CHUNK, fcgs_components
    from ..fcgs_entropy import Grids, mixture_bits
    from ..fcgs_geo import geo_rows

    grids = Grids(model, p, "geo")
    total = torch.zeros(8, dtype=torch.float64, device="cuda")
    for gi in range(4):
        lo, hi = grids.cum[gi], grids.cum[gi + 1]
        if hi <= lo:
            continue
        built = grids.build(gi) if gi > 0 else None
        for i in range(lo, hi, ROW_CHUNK):
            rows = torch.arange(i, min(i + ROW_CHUNK, hi), device=grids.xyz.device)
            ctx = (grids.read(built, grids.xyz[rows]) if built is not None
                   else grids.xyz.new_zeros(len(rows), 12 * grids.width))
            r = geo_rows(p, grids, rows, torch.cat([ctx, grids.freq[rows]], -1), g)
            comps = fcgs_components(model, "geo", r)
            if extra is not None:
                comps.append(extra(r))
            means, scales, logits = ([c[i] for c in comps] for i in range(3))
            total += mixture_bits(r["x"], means, scales, logits, r["q"]).double().sum(0)
        del built
    return total


def subjects() -> list[tuple[str, str]]:
    """(name, checkpoint or "") of what is measured: F0, E069's FM, the finished phase-1 arms."""
    from ..fcgs_geo_train import ARMS

    out = [("F0", ""), ("E069_FM", str(E069_FM))]
    for arm in ARMS:
        ckpt = RUNS / f"{arm}_seed0" / "checkpoint.pt"
        if (ckpt.parent / "results.json").exists() and ckpt.exists():
            out.append((arm, str(ckpt)))
    return out


def load(name: str, ckpt: str):
    """(model, extra or None, uses geometry) of a subject."""
    from .. import fcgs_bridge as fb
    from .. import fcgs_train
    from .. import fcgs_geo_train as gt

    if name == "F0":
        return fb.codec(0.0004), None, False
    cfg = dict(torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"], checkpoint=ckpt)
    if name == "E069_FM":
        model, extras = fcgs_train.trained(cfg)
        return model, extras["geo"], False
    model, extra = gt.trained(cfg)
    return model, extra, gt.arm_spec(cfg)[2]


def main(argv=None) -> int:
    from ..fcgs_entropy import prepare
    from ..fcgs_geo_train import part_geometry, part_rows
    from ..fcgs_train import parts_of, scene_id, splits

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    scenes = splits()["dev"]
    for name, ckpt in subjects():
        path = REPORTS / f"{name}.json"
        if path.exists():
            continue
        t0 = time.time()
        model, extra, use_geometry = load(name, ckpt)
        report = {"name": name, "checkpoint": ckpt, "channels": list(CHANNELS), "dev": {}}
        for ply in scenes:
            xyz, fea, count = parts_of(ply, device="cpu")
            bits = torch.zeros(8, dtype=torch.float64, device="cuda")
            for k in range(count):
                rows = part_rows(xyz, k)
                g = part_geometry(xyz[rows], args.threads) if use_geometry else None
                p = prepare(model, xyz[rows].cuda(), fea[rows].cuda())
                bits += channel_bits(model, p, extra, g)
                del p
                torch.cuda.empty_cache()
            report["dev"][scene_id(ply)] = bits.tolist()
        own = RUNS / f"{name}_seed0" / "results.json"
        if own.exists():                                    # the run's own final dev evaluation, the same total
            dev = json.loads(own.read_text())["fcgs_geo"]["dev"]
            ours = sum(sum(v) for v in report["dev"].values())
            theirs = sum(v["geo"]["ideal"] for v in dev.values())
            report["check_relative"] = ours / theirs - 1
        report["seconds"] = round(time.time() - t0)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1))
        print(f"[geo_channels] {name}: {report['seconds']} s", flush=True)
        del model, extra
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
