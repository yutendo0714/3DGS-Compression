"""E060 (docs/experiments/E060_reco_posthoc.md): ReCo-P (gsclab.reco_recode reports in outputs/E060/) as the note's
results block, with the verdict:
  H60: over O3's 18 development runs (E059's), ReCo-P against the run's own file (COSA's decode of scene.bin), matched
    size (k: the reference curve of the scene and seed), noise-aware (mean > 2 SE, the mean stays > 0 without any one
    point), on all 18 and on the 9 seed-1 runs; and the PSNR BD-rate of the average curves <= -0.5 %, SSIM's and
    LPIPS's <= 0; every decode check passing.

    python -m gsclab.analysis.reco_posthoc
    python -m gsclab.analysis.reco_posthoc --jobs      # the runs, in the probe's order
"""
import argparse
import json

import numpy as np

from ..paths import OUTPUTS
from . import snap_anchors as e059
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd
from .rd import bd_psnr

NOTE = NOTES / "E060_reco_posthoc.md"
EXP = "E060"
SCENES, LAMBDAS = ts.SCENES, ts.LAMBDAS[ts.DATASET]
THRESHOLD = -0.5
source, jobs = e059.source, e059.jobs                 # the same 18 runs, seed 1 first


def report_of(run) -> dict | None:
    path = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "reco_recode.json"
    return json.loads(path.read_text()) if path.exists() else None


def point(r: dict, which: str) -> dict:
    return {"bytes": r[which]["bytes"], **{m: r[which][m] for m in METRICS}}


def curves(seeds=ts.SEEDS):
    """{(scene, seed): (reference curve, ReCo-P curve)} in rate order, for the scenes and seeds that are complete."""
    out = {}
    for scene in SCENES:
        for seed in seeds:
            rs = [report_of(source(scene, lam, seed)) for lam in LAMBDAS]
            if all(r is not None for r in rs):
                out[(scene, seed)] = ([point(r, "reference") for r in rs], [point(r, "recop") for r in rs])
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
    lines = ["| シーン | λ | seed | 元のO3：PSNR / B | ReCo-P：PSNR / B（サイズの差） | PSNRの差 | 同じビットでの差：head / 理想w(0.5) "
             "| R²（特徴、交差） | ℓの広がり（offset / Gaussのスケール / 特徴） | 確認 | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed in ts.SEEDS:
        for scene in SCENES:
            for lam in LAMBDAS:
                r = report_of(source(scene, lam, seed))
                if r is None:
                    continue
                ref, new, eq, fit = r["reference"], r["recop"], r["equal_bits"], r["fit"]
                link = f"[run]({r['wandb']['url']})" if "wandb" in r else ""
                spreads = " / ".join("%.2f" % fit[s]["std"] for s in ("offset", "gaussian_scaling", "feat"))
                lines.append(
                    f"| {scene} | {lam} | {seed} | {ref['PSNR']:.3f} / {ref['bytes']:,} | {new['PSNR']:.3f} / {new['bytes']:,}"
                    f"（{100 * (new['bytes'] / ref['bytes'] - 1):+.3f}%） | {new['PSNR'] - ref['PSNR']:+.4f} | "
                    f"{eq['psnr_head'] - eq['psnr_zero']:+.4f} / {eq['psnr_oracle'] - eq['psnr_zero']:+.4f} | "
                    f"{fit['feat']['r2_cross_fitted']:.3f} | {spreads} | {'OK' if r['all_ok'] else '失敗'} | {link} |")
    return lines


def block() -> str:
    rs = [r for r in (report_of(j) for j in jobs()) if r is not None]
    lines = ["### 集計（`python -m gsclab.analysis.reco_posthoc` が自動生成）", "", f"runの数：{len(rs)}/18", ""]
    lines += run_rows()
    v = verdict()
    if v is None:
        lines += ["", "- H60：18本が揃ってから判定する。"]
    else:
        p, q = v["paired"], v["paired_seed1"]
        bd = "、".join(f"{m} {v['bd'][m]:+.2f}%" for m in METRICS)
        lines += ["", f"- **H60：{'成立' if v['holds'] else '不成立'}**（同じサイズでの差：18点 {p['mean']:+.4f} ± {p['se']:.4f} dB"
                  f"（{p['positive']}/{p['n']}が正、drop-oneの最小 {p['drop_one_min']:+.4f}）、seed 1の9点 {q['mean']:+.4f} ± "
                  f"{q['se']:.4f} dB（drop-oneの最小 {q['drop_one_min']:+.4f}）。平均の曲線のBD-rate：{bd}。BD-PSNR "
                  f"{v['bd_psnr']:+.4f} dB。基準：PSNRのBD-rate ≤ {THRESHOLD}%、SSIM・LPIPS ≤ 0、雑音を見る条件、全runの確認）"]
    if rs:
        head = [r["equal_bits"]["psnr_head"] - r["equal_bits"]["psnr_zero"] for r in rs]
        oracle = [r["equal_bits"]["psnr_oracle"] - r["equal_bits"]["psnr_zero"] for r in rs]
        gap = [abs((r["recop"]["PSNR"] - r["reference"]["PSNR"]) - h) for r, h in zip(rs, head)]
        lines.append(f"- 記述（{len(rs)}本）：同じビットでのPSNRの差の平均は、headの形 {np.mean(head):+.4f} dB、理想w(0.5) "
                     f"{np.mean(oracle):+.4f} dB。容器の評価との食い違いの最大 {max(gap):.4f} dB。SSIMの差の平均 "
                     f"{np.mean([r['recop']['SSIM'] - r['reference']['SSIM'] for r in rs]):+.5f}、LPIPSの差の平均 "
                     f"{np.mean([r['recop']['LPIPS'] - r['reference']['LPIPS'] for r in rs]):+.5f}。R²（交差）の平均："
                     + "、".join(f"{s} {np.mean([r['fit'][s]['r2_cross_fitted'] for r in rs]):.3f}"
                                for s in ("offset", "gaussian_scaling", "feat")))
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
