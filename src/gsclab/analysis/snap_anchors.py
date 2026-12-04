"""E059 (docs/experiments/E059_snapped_anchors.md): snapped anchors (gsclab.snap_recode reports in outputs/E059/) as
the note's results block, with the verdict:
  H59: over O3's 18 development runs, the encoder's choice (the L of 0, 1, 2 with the smallest file) against L = 0
    (the same side coders, nothing snapped), matched size (k: the L = 0 curve of the scene and seed; that curve is
    O3's with the side coders' sizes), noise-aware (mean > 2 SE, the mean stays > 0 without any one point), on all 18
    and on the 9 seed-1 runs; and the PSNR BD-rate of the average curves <= -0.5 %, SSIM's and LPIPS's <= 0; every
    decode check passing.

    python -m gsclab.analysis.snap_anchors
"""
import argparse
import json
import math

import numpy as np

from ..paths import OUTPUTS
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd
from .rd import bd_psnr

NOTE = NOTES / "E059_snapped_anchors.md"
EXP = "E059"
SCENES, LAMBDAS = ts.SCENES, ts.LAMBDAS[ts.DATASET]
THRESHOLD = -0.5


def source(scene: str, lam: str, seed: int):
    return OUTPUTS / ("E023" if seed == 0 else "E039") / ts.DATASET / scene / f"orbit_lmb{lam}_rotsteps_seed{seed}"


def jobs() -> list:
    """seed 1 (unseen) first, then seed 0; inside a seed, lambda 0.002, 0.008, 0.0006 x counter, kitchen, bonsai."""
    return [source(s, lam, seed) for seed in (1, 0) for lam in ("0.002", "0.008", "0.0006") for s in SCENES]


def report_of(run) -> dict | None:
    path = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "snap_recode.json"
    return json.loads(path.read_text()) if path.exists() else None


def point(r: dict, levels) -> dict:
    v = r["variants"][str(levels)]
    return {"bytes": v["bytes"], **{m: v[m] for m in METRICS}}


def curves(seeds=ts.SEEDS):
    """{(scene, seed): (L=0 curve, chosen curve)} in rate order, for the scenes and seeds that are complete."""
    out = {}
    for scene in SCENES:
        for seed in seeds:
            rs = [report_of(source(scene, lam, seed)) for lam in LAMBDAS]
            if all(r is not None for r in rs):
                out[(scene, seed)] = ([point(r, 0) for r in rs], [point(r, r["chosen"]) for r in rs])
    return out


def paired(seeds=ts.SEEDS) -> dict | None:
    c = curves(seeds)
    if len(c) < len(SCENES) * len(seeds):
        return None
    values = []
    for ref, test in c.values():
        values += ts.matched_differences(test, ref)
    return {**ts.summarise(values), "values": values}


def average(which: int, seeds=ts.SEEDS) -> list | None:
    c = curves(seeds)
    if len(c) < len(SCENES) * len(seeds):
        return None
    cs = [pair[which] for pair in c.values()]
    return [{k: float(np.mean([cv[j][k] for cv in cs])) for k in ("bytes", *METRICS)} for j in range(len(LAMBDAS))]


def checks() -> bool:
    rs = [report_of(r) for r in jobs()]
    return all(r is not None and r["all_ok"] for r in rs)


def verdict() -> dict | None:
    p_all, p_one = paired(), paired((1,))
    ref, test = average(0), average(1)
    if p_all is None or p_one is None or ref is None:
        return None
    bd = {m: metric_bd(ref, test, m) for m in METRICS}
    db = bd_psnr([q["bytes"] for q in ref], [q["PSNR"] for q in ref], [q["bytes"] for q in test], [q["PSNR"] for q in test])
    holds = (ts.noise_aware(p_all) and ts.noise_aware(p_one) and bd["PSNR"] is not None and bd["PSNR"] <= THRESHOLD
             and all(bd[m] is not None and bd[m] <= 0 for m in ("SSIM", "LPIPS")) and checks())
    return {"paired": p_all, "paired_seed1": p_one, "bd": bd, "bd_psnr": db, "holds": holds}


def run_rows() -> list[str]:
    lines = ["| シーン | λ | seed | 元のO3（B） | L=0（E056＋E057） | L=1 | L=2 | 選んだL | PSNRの差（選んだL − L=0） | 確認 | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed in ts.SEEDS:
        for scene in SCENES:
            for lam in LAMBDAS:
                r = report_of(source(scene, lam, seed))
                if r is None:
                    continue
                v = r["variants"]
                cell = lambda L: f"{v[L]['bytes']:,}（{100 * (v[L]['bytes'] / v['0']['bytes'] - 1):+.2f}%）" if L != "0" else f"{v[L]['bytes']:,}"  # noqa: E731
                link = f"[run]({r['wandb']['url']})" if "wandb" in r else ""
                lines.append(f"| {scene} | {lam} | {seed} | {r['official_bytes']:,} | {cell('0')} | {cell('1')} | "
                             f"{cell('2')} | {r['chosen']} | {v[str(r['chosen'])]['PSNR'] - v['0']['PSNR']:+.4f} | "
                             f"{'OK' if r['all_ok'] else '失敗'} | {link} |")
    return lines


def block() -> str:
    done = sum(report_of(r) is not None for r in jobs())
    lines = ["### 集計（`python -m gsclab.analysis.snap_anchors` が自動生成）", "", f"runの数：{done}/18", ""]
    lines += run_rows()
    v = verdict()
    if v is None:
        lines += ["", "- H59：18本が揃ってから判定する。"]
    else:
        p, q = v["paired"], v["paired_seed1"]
        bd = "、".join(f"{m} {v['bd'][m]:+.2f}%" for m in METRICS)
        lines += ["", f"- **H59：{'成立' if v['holds'] else '不成立'}**（同じサイズでの差：18点 {p['mean']:+.4f} ± {p['se']:.4f} dB"
                  f"（{p['positive']}/{p['n']}が正、drop-oneの最小 {p['drop_one_min']:+.4f}）、seed 1の9点 {q['mean']:+.4f} ± "
                  f"{q['se']:.4f} dB（drop-oneの最小 {q['drop_one_min']:+.4f}）。平均の曲線のBD-rate：{bd}。BD-PSNR "
                  f"{v['bd_psnr']:+.4f} dB。基準：PSNRのBD-rate ≤ {THRESHOLD}%、SSIM・LPIPS ≤ 0、雑音を見る条件、全runの確認）"]
        rs = [report_of(r) for r in jobs()]
        orig = [100 * (r["variants"][str(r["chosen"])]["bytes"] / r["official_bytes"] - 1) for r in rs]
        lines.append(f"- 記述：元のO3のファイルに対して、3つの符号化（E056・E057・選んだL）を合わせた変化の平均 {np.mean(orig):+.3f}%"
                     f"（画質の差の平均 {np.mean([r['variants'][str(r['chosen'])]['PSNR'] - r['stored']['PSNR'] for r in rs]):+.4f} dB）")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs:
        for run in jobs():
            print(run.relative_to(OUTPUTS.parent))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
