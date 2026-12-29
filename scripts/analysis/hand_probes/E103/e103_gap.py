"""Why the scene's own last layer does more for the training views than for the test views (exploratory, dev only): what is left of the decoder's error at a test view, at the training views next to it in the
list and at the camera halfway between those two; and where the cameras stand.

    e103_gap.py <checkpoint> <rate> <dev's scene, by size> <kind> <ways as in e103_solver.py: grouping[:views=..][:steps=..][:between=1][:rows=..]>

(Ran with gsclab.fcgs_sent_layer and gsclab.fcgs_restorer as commit cd73237 has them.)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e103_groups import cells, sizes, types
from e103_sent import of_kind
from e103_solver import Solver, between

from gsclab import fcgs_bridge as fb
from gsclab import fcgs_restorer as RS
from gsclab.fcgs_rapid_near import program
from gsclab.fcgs_rate_quality import views_of
from gsclab.fcgs_train import scene_id, splits


def main():
    path, lam, which, kind, ways = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5].split(",")
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    fb.fcgs()
    state, run, model = torch.load(path, map_location="cpu", weights_only=False), program("cuda"), fb.codec(lam)
    net = of_kind(state, kind)
    ply = sorted(splits()["dev"], key=lambda p: p.stat().st_size)[which]
    train, test = RS.training_views(ply), views_of(ply)
    every = sorted(train + test, key=lambda v: v.name)
    is_test, eye = {v.name for v in test}, lambda v: -v.R @ v.T                                                   # noqa: E731
    turn = lambda a, b: float(np.degrees(np.arccos(np.clip((np.trace(a.R.T @ b.R) - 1) / 2, -1, 1))))             # noqa: E731
    apart = [float(np.linalg.norm(eye(a) - eye(b))) for a, b in zip(every, every[1:])]
    nearest = [min(float(np.linalg.norm(eye(v) - eye(u))) for u in train) for v in test]
    print(json.dumps({"scene": scene_id(ply)[:12], "train": len(train), "test": len(test), "names": [v.name for v in every[:10]], "tests at": [k for k, v in enumerate(every) if v.name in is_test][:6],
                      "from one to the next (median, 90 %, most)": [round(float(np.quantile(apart, q)), 4) for q in (0.5, 0.9, 1)],
                      "from a test view to the nearest training view": [round(float(np.quantile(nearest, q)), 4) for q in (0.5, 0.9, 1)],
                      "turned from one to the next (median, 90 %, most)": [round(float(np.quantile([turn(a, b) for a, b in zip(every, every[1:])], q)), 2) for q in (0.5, 0.9, 1)],
                      "extent": round(float(np.linalg.norm(np.ptp(np.stack([eye(v) for v in every]), axis=0))), 3), "sizes": sorted({(v.width, v.height) for v in every}),
                      "angles": [sorted({round(v.fovx, 4) for v in s})[:3] for s in (train, test)]}), flush=True)
    s = RS.Decoded(model, run, state["rates"].index(lam), *fb.read_gaussians_cpu(ply), net.sets)
    lost = RS.decoder_error(s, RS.spread(train, 8)) + RS.FLOOR
    at = [k for k, v in enumerate(every) if v.name in is_test and 0 < k < len(every) - 1][:: max(1, len(test) // 14)]
    sets = {"test": [every[k] for k in at], "before": [every[k - 1] for k in at], "after": [every[k + 1] for k in at], "between": [between([every[k - 1], every[k + 1]])[0] for k in at]}

    @torch.no_grad()
    def errors(colours, geo, views):
        return [(RS.draw(s.pos, geo, v, colours).clamp(0, 1) - RS.draw(s.pos, s.own_geo, v, s.own.float()).clamp(0, 1)).pow(2).mean().item() for v in views]
    plain = {k: errors(s.dec.float(), s.geo, v) for k, v in sets.items()}
    print(json.dumps({"what": "as decoded (x 1e6)", **{k: [round(1e6 * e, 1) for e in v] for k, v in plain.items()}}), flush=True)

    def told(what, colours, geo):
        got = {k: errors(colours, geo, v) for k, v in sets.items()}
        print(json.dumps({"what": what, "left, %": {k: round(100 * sum(got[k]) / sum(plain[k]), 1) for k in sets}, **{k: [round(100 * a / b) for a, b in zip(got[k], plain[k])] for k in sets}}), flush=True)
    told("the true colours", s.own.float(), s.geo)
    for way in ways:
        torch.cuda.empty_cache()
        grouping, *options = way.split(":")
        o, many = dict(x.split("=") for x in options), int("".join(c for c in grouping if c.isdigit()))
        label = {"": lambda: torch.zeros(len(s.pos), dtype=torch.long, device="cuda"), "cells": lambda: cells(s.pos, many), "types": lambda: types(s, net, many),
                 "size": lambda: sizes(s, many)}[grouping.rstrip("0123456789")]()
        layer = Solver(s, net, label, many)
        views = RS.spread(train, int(o["views"])) if int(o.get("views", 0)) else train
        if int(o.get("between", 0)):
            views = [v for pair in zip(train, [*between(train), train[-1]]) for v in pair]
        z = layer.solve(views, int(o.get("steps", 600)), 0.002, lost, true=float(o.get("rows", 0)), by_size=o.get("by") == "size")
        d = layer.corrections(z)
        told(way, s.dec.float() + d[:, :48], s.geo + d[:, 48:])
        told(way + ", the colours' part", s.dec.float() + d[:, :48], s.geo)
        del layer, z, d


if __name__ == "__main__":
    main()
