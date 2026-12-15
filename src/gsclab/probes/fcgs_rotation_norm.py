"""A descriptive look (no experiment; CPU only) at the bits FCGS spends on the rotation's norm.

FCGS codes 3DGS's raw rotation parameter (`_rotation`, an unnormalised quaternion; the renderer uses only its
direction, `normalize(_rotation)`, and q and -q are the same rotation) with one quantisation step for all four
numbers. Its norm and sign never reach the image, yet they are coded. Per dev scene (E069's 20, a random sample of
rows), with the step of FCGS's released weights at each lambda:

  raw        FCGS's symbols round(q / step): the sum of the four numbers' empirical (marginal) entropies, and the
             angle between the original rotation and the decoded one (mean, 99th percentile);
  canonical  the unit quaternion with w >= 0, coded as (x, y, z) with w = sqrt(1 - x^2 - y^2 - z^2) derived; the step
             (a multiple of FCGS's) chosen from a grid so that the mean angle matches raw's; the three numbers'
             marginal entropies.

The difference is an estimate under a marginal model, not a coded rate: FCGS's context model codes the raw numbers
at about their marginal entropy (E074's channel probe: rotation about 24 bits per Gaussian at lambda 4e-4 for G0),
and would code the canonical numbers with its own context. Written to outputs/analysis/fcgs_rotation_norm.json.

    CUDA_VISIBLE_DEVICES= python -m gsclab.probes.fcgs_rotation_norm --threads 2
"""
import argparse
import json
import math
import time

import torch

from .. import fcgs_bridge as fb
from ..fcgs_train import scene_id, splits
from ..paths import OUTPUTS

BASE_RO = 0.00001                         # FCGS's base step for rotation (model/FCGS_model.py, FCGS.__init__)
LAMBDAS = ("0.0001", "0.0004", "0.0016")
FACTORS = tuple(round(0.5 + 0.05 * k, 2) for k in range(21))      # canonical step / FCGS's step: 0.5 ... 1.5
ROT = slice(52, 56)                       # the 56 attributes: 48 colour, 1 opacity, 3 scale, 4 rotation (w, x, y, z)


def rotation_step(lam: str) -> float:
    sd = torch.load(fb.FCGS_ROOT / "checkpoints" / f"checkpoint_{lam}.pkl", map_location="cpu", weights_only=True)
    ad = sd["ad_ro"]
    return float(((BASE_RO * ad[:, 0:1] + ad[:, 1:2]) * (1 + torch.tanh(ad[:, 2:3]))).flatten()[0])


def entropy(symbols: torch.Tensor) -> float:
    _, counts = torch.unique(symbols, return_counts=True)
    p = counts.double() / counts.sum()
    return float(-(p * p.log2()).sum())


def angle(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The rotation angle between unit quaternions u and v (radians; q and -q are the same rotation)."""
    return 2 * torch.acos((u * v).sum(1).abs().clamp(max=1.0))


def unit(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=1, keepdim=True).clamp(min=1e-12)


def raw_coding(q: torch.Tensor, step: float) -> dict:
    s = torch.round(q / step)
    e = angle(unit(q), unit(s * step))
    return {"bits": sum(entropy(s[:, c]) for c in range(4)), "angle_mean": float(e.mean()),
            "angle_p99": float(e.quantile(0.99))}


def canonical_coding(q: torch.Tensor, step: float) -> dict:
    u = unit(q)
    c = torch.where(u[:, :1] < 0, -u, u)
    s = torch.round(c[:, 1:] / step)
    xyz = s * step
    w = (1 - (xyz ** 2).sum(1)).clamp(min=0).sqrt()
    e = angle(c, unit(torch.cat([w[:, None], xyz], 1)))
    return {"bits": sum(entropy(s[:, k]) for k in range(3)), "angle_mean": float(e.mean()),
            "angle_p99": float(e.quantile(0.99))}


def one_scene(ply, steps: dict, rows: int, seed: int) -> dict:
    _, fea = fb.read_gaussians_cpu(ply)
    q = fea[:, ROT].double()
    take = torch.randperm(q.shape[0], generator=torch.Generator().manual_seed(seed))[:rows]
    q = q[take]
    norm = q.norm(dim=1)
    out = {"gaussians": int(fea.shape[0]), "rows": int(q.shape[0]),
           "norm_quantiles": {str(t): float(norm.quantile(t)) for t in (0.01, 0.1, 0.5, 0.9, 0.99)},
           "w_negative": float((q[:, 0] < 0).double().mean()), "lambdas": {}}
    for lam, step in steps.items():
        raw = raw_coding(q, step)
        grid = {f: canonical_coding(q, step * f) for f in FACTORS}
        best = min(FACTORS, key=lambda f: abs(grid[f]["angle_mean"] - raw["angle_mean"]))
        out["lambdas"][lam] = {"step": step, "raw": raw, "canonical_factor": best, "canonical": grid[best],
                               "saving_bits": raw["bits"] - grid[best]["bits"]}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=400_000)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default=str(OUTPUTS / "analysis" / "fcgs_rotation_norm.json"))
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    steps = {lam: rotation_step(lam) for lam in LAMBDAS}
    record = {"steps": steps, "rows": args.rows, "factors": FACTORS, "scenes": {}}
    t0 = time.time()
    for i, ply in enumerate(splits()["dev"]):
        r = one_scene(ply, steps, args.rows, seed=i)
        record["scenes"][scene_id(ply)] = r
        print(f"[rotation_norm] {i + 1}/20 {scene_id(ply)[:12]}: " + "; ".join(
            f"{lam}: {v['saving_bits']:.2f} b ({v['raw']['bits']:.2f} -> {v['canonical']['bits']:.2f}, x{v['canonical_factor']})"
            for lam, v in r["lambdas"].items()) + f" ({time.time() - t0:.0f} s)", flush=True)
    summary = {}
    for lam in LAMBDAS:
        per = [s["lambdas"][lam] for s in record["scenes"].values()]
        mean = lambda key: sum(key(v) for v in per) / len(per)        # noqa: E731
        sav = [v["saving_bits"] for v in per]
        m = sum(sav) / len(sav)
        se = math.sqrt(sum((x - m) ** 2 for x in sav) / (len(sav) - 1) / len(sav))
        summary[lam] = {"saving_bits_mean": m, "saving_bits_se": se, "raw_bits_mean": mean(lambda v: v["raw"]["bits"]),
                        "canonical_bits_mean": mean(lambda v: v["canonical"]["bits"]),
                        "raw_angle_mean_deg": math.degrees(mean(lambda v: v["raw"]["angle_mean"])),
                        "canonical_angle_mean_deg": math.degrees(mean(lambda v: v["canonical"]["angle_mean"]))}
        print(f"[rotation_norm] lambda {lam}: saving {m:.2f} +- {se:.2f} bits per Gaussian "
              f"(raw {summary[lam]['raw_bits_mean']:.2f}, canonical {summary[lam]['canonical_bits_mean']:.2f}; "
              f"mean angle {summary[lam]['raw_angle_mean_deg']:.3f} / {summary[lam]['canonical_angle_mean_deg']:.3f} deg)")
    record["summary"] = summary
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(record, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
