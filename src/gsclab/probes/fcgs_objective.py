"""E079 (docs/experiments/E079_fcgs_objective_from_weights.md, descriptive): the gradients of each term of FCGS's
objective over the colour transform's parameters (Encoder_fea, Decoder_fea, head_f_dc, head_f_rst) at FCGS's released
weights, on E069's first 64 training scenes, at lambda 1e-4, 4e-4 and 16e-4 (gsclab.fcgs_joint.term_gradients:
mse, 1 - ssim, l1 over 4 training views; lam R / (N x 56) from one part drawn by size and 65,536 sampled fea and
feq rows). Kept per lambda: the Gram matrix of the 64 x 4 per-scene gradient vectors, for the whole transform and per
module (encoder, decoder, heads), from which gsclab.analysis.fcgs_objective fits the terms' weights.

    python -m gsclab.capped --gpu-fraction 0.25 --threads 4 --report-peak gsclab.probes.fcgs_objective \
        --out outputs/E079
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from .. import dl3dv_imgs as di
from .. import fcgs_bridge as fb
from .. import fcgs_joint as fj
from .. import fcgs_render as fr
from ..paths import ROOT

LAMBDAS = (0.0001, 0.0004, 0.0016)
MODULES = {"encoder": ("Encoder_fea",), "decoder": ("Decoder_fea",), "heads": ("head_f_dc", "head_f_rst")}


def scenes(count: int) -> list[tuple[str, str]]:
    """E069's first `count` training scenes (dev excluded), in gsclab.fcgs_train.splits' order."""
    return di.e069_scenes()[di.DEV_COUNT: di.DEV_COUNT + count]


def transform_params(model) -> tuple[list[torch.nn.Parameter], dict[str, slice]]:
    """The transform's parameters (requires_grad on them only) and each module group's slice of the flat vector."""
    for prm in model.parameters():
        prm.requires_grad_(False)
    params, spans, start = [], {}, 0
    for group, names in MODULES.items():
        first = start
        for name in names:
            for prm in getattr(model, name).parameters():
                prm.requires_grad_(True)
                params.append(prm)
                start += prm.numel()
        spans[group] = slice(first, start)
    return params, spans


def ply_of(subset: str, scene: str) -> Path:
    return di.DATA / "3DGS" / subset / scene / "point_cloud" / "iteration_30000" / "point_cloud.ply"


def one_scene(models: dict, subset: str, scene: str, index: int, views: int, rows: int) -> dict:
    xyz, fea = fb.read_gaussians_cpu(ply_of(subset, scene))
    train = fr.views(di.scene_dir(subset, scene), "train")
    out = {"scene": scene, "gaussians": int(xyz.shape[0]), "lambdas": {}}
    for j, (lam, (model, params)) in enumerate(models.items()):
        seed = 79_000 + 100 * index + j
        gen = torch.Generator().manual_seed(seed)
        # each part's fixed steps on the GPU, then kept on the CPU: the passes move what they need (the rate's part
        # whole, the others by chunks), as E080's trainer does for big scenes (2026-12-15: with every part on the GPU,
        # the trial ran out of its 6 GB on a 2.0M-Gaussian scene)
        parts = [fj.to(fj.fixed_part(model, xyz[s * fb.STEP: (s + 1) * fb.STEP].cuda(),
                                     fea[s * fb.STEP: (s + 1) * fb.STEP].cuda()), "cpu")
                 for s in range(math.ceil(xyz.shape[0] / fb.STEP))]
        chosen = [train[int(i)] for i in torch.randperm(len(train), generator=gen)[:views]]
        targets = [fr.image(v) for v in chosen]
        rate_part = fj.part_choice(parts, gen)
        p = parts[rate_part]
        rows_fea = fj.sample_rows(p["x56"].shape[0], rows, gen, "cuda")
        rows_feq = fj.sample_rows(p["n"] - p["x56"].shape[0], rows, gen, "cuda")
        r = fj.term_gradients(model, {}, parts, chosen, targets, lam, rate_part, rows_fea, rows_feq, seed, params)
        out["lambdas"][lam] = {"values": r["values"], "rate_part": rate_part, "parts": len(parts),
                               "views": [v.name for v in chosen], "gradients": r["gradients"]}
        del parts, targets, r
        torch.cuda.empty_cache()
    return out


def grams(vectors: list[dict], spans: dict[str, slice]) -> dict:
    """Gram matrices (float64) of the stacked per-scene term vectors: rows ordered scene-major, terms within."""
    stack = torch.stack([v[t] for v in vectors for t in fj.TERMS]).double()
    out = {"all": (stack @ stack.T).tolist()}
    for group, span in spans.items():
        s = stack[:, span]
        out[group] = (s @ s.T).tolist()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenes", type=int, default=64)
    parser.add_argument("--views", type=int, default=4)
    parser.add_argument("--rows", type=int, default=65536)
    parser.add_argument("--lambdas", type=float, nargs="*", default=list(LAMBDAS))
    parser.add_argument("--only", help="one scene id prefix (the trial); nothing is written")
    parser.add_argument("--largest", action="store_true",
                        help="the trial on the listed scene with the most Gaussians; nothing is written")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "E079")
    args = parser.parse_args(argv)
    models = {}
    for lam in args.lambdas:
        model = fb.codec(lam)
        params, spans = transform_params(model)
        models[lam] = (model, params)
    listed = scenes(args.scenes)
    if args.only:
        listed = [s for s in di.e069_scenes() if s[1].startswith(args.only)]
    if args.largest:
        from ..fcgs_token_train import vertex_count
        listed = [max(listed, key=lambda s: vertex_count(ply_of(*s)))]
    missing = [s for s in listed if not di.complete(*s)]
    assert not missing, f"images not fetched for {len(missing)} scenes, e.g. {missing[0]}"
    vectors = {lam: [] for lam in args.lambdas}
    record = {"scenes": [], "terms": list(fj.TERMS), "views": args.views, "rows": args.rows,
              "parameters": {g: s.stop - s.start for g, s in spans.items()}}
    t0 = time.time()
    for i, (subset, scene) in enumerate(listed):
        r = one_scene(models, subset, scene, i, args.views, args.rows)
        for lam, v in r["lambdas"].items():
            vectors[lam].append(v.pop("gradients"))
        record["scenes"].append(r)
        print(f"[E079] {i + 1}/{len(listed)} {scene[:12]} {r['gaussians']} Gaussians: "
              + "; ".join(f"{lam:g}: {v['values']['bits_per_gaussian']:.2f} b/G, mse {v['values']['mse']:.2e}"
                          for lam, v in r["lambdas"].items()) + f" ({time.time() - t0:.0f} s)", flush=True)
    if args.only or args.largest:
        return 0
    record["grams"] = {f"{lam:g}": grams(vectors[lam], spans) for lam in args.lambdas}
    record["seconds"] = round(time.time() - t0)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "objective.json").write_text(json.dumps(record))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
