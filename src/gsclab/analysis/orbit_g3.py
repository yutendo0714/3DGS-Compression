"""E013 tables (Orbit-T G3): O0 / O1 / O3 on drjohnson, room and garden, two seeds.

Per scene: seed-mean three-point curves, their BD-rates (PSNR, SSIM, LPIPS; PCHIP, common
interval) for O3 vs O0, O1 vs O0 and O3 vs O1, and the seed bootstrap of E012; then the
pre-registered rules H13 / H13-Q of docs/experiments/E013_orbit_g3.md.

    python -m gsclab.analysis.orbit_g3
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E013_orbit_g3.md"
SCENES = {("deep_blending", "drjohnson"): ("0.001", "0.004", "0.016"),
          ("mipnerf360", "room"): ("0.0006", "0.002", "0.008"),
          ("mipnerf360", "garden"): ("0.0006", "0.002", "0.008")}
ARMS = {"O0": ("float", ""), "O1": ("orbit", "_steps"), "O3": ("orbit", "_rotsteps")}
SEEDS = (0, 1)
COMPARISONS = (("O3", "O0"), ("O1", "O0"), ("O3", "O1"))
H13_PCT, H13_WORSE, H13Q_PCT, DRAWS = -5.0, 2.0, -2.0, 2000


def run_dir(dataset: str, scene: str, arm: str, lam: str, seed: int):
    variant, suffix = ARMS[arm]
    return OUTPUTS / "E013" / dataset / scene / f"{variant}_lmb{lam}{suffix}_seed{seed}"


def cells(dataset: str, scene: str) -> dict:
    return {(arm, lam): [point(run_dir(dataset, scene, arm, lam, s)) for s in SEEDS]
            for arm in ARMS for lam in SCENES[(dataset, scene)]}


def mean_curve(data: dict, arm: str, lambdas, pick=None) -> list[dict]:
    curve = []
    for j, lam in enumerate(lambdas):
        runs = data[(arm, lam)]
        chosen = [runs[i] for i in (pick[j] if pick is not None else range(len(runs)))]
        curve.append({k: float(np.mean([r[k] for r in chosen])) for k in ("bytes", *METRICS)})
    return curve


def bootstrap(data: dict, test: str, ref: str, lambdas, rng) -> dict:
    draws = {m: [] for m in METRICS}
    for _ in range(DRAWS):
        picks = {arm: [rng.integers(0, len(SEEDS), len(SEEDS)) for _ in lambdas] for arm in (test, ref)}
        r, t = mean_curve(data, ref, lambdas, picks[ref]), mean_curve(data, test, lambdas, picks[test])
        for m in METRICS:
            v = metric_bd(r, t, m)
            if v is not None:
                draws[m].append(v)
    return {m: (np.percentile(v, (5, 95)) if v else (np.nan, np.nan)) for m, v in draws.items()}


def table() -> str:
    fmt = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}%"
    lines = ["### 集計（`python -m gsclab.analysis.orbit_g3` が自動生成）", ""]
    results, complete = {}, True
    for (dataset, scene), lambdas in SCENES.items():
        data = cells(dataset, scene)
        lines += [f"**{dataset}/{scene}**", "",
                  "| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for lam in lambdas:
            for arm in ARMS:
                runs = [r for r in data[(arm, lam)] if r]
                if not runs:
                    lines.append(f"| {lam} | {arm} | 0/{len(SEEDS)} |  |  |  |  |  |  |")
                    continue
                ledgers = [json.loads((r["dir"] / "ledger.json").read_text()) for r in runs]
                share = lambda k: np.mean([100 * l[k] / l["total"] for l in ledgers])
                lines.append(f"| {lam} | {arm} | {len(runs)}/{len(SEEDS)} | {np.mean([r['PSNR'] for r in runs]):.3f} "
                             f"| {np.mean([r['SSIM'] for r in runs]):.4f} | {np.mean([r['LPIPS'] for r in runs]):.4f} "
                             f"| {np.mean([r['bytes'] for r in runs]):,.0f} | {share('anchor_latent'):.2f} | {share('feat'):.2f} |")
        done = all(all(r is not None for r in runs) for runs in data.values())
        complete &= done
        lines += [""]
        if not done:
            lines += ["（このシーンの18 runが揃ってからBD-rateを出す）", ""]
            continue
        rng = np.random.default_rng(0)
        lines += ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
        for test, ref in COMPARISONS:
            bd = {m: metric_bd(mean_curve(data, ref, lambdas), mean_curve(data, test, lambdas), m) for m in METRICS}
            q = bootstrap(data, test, ref, lambdas, rng)
            results[(scene, test, ref)] = bd
            lines.append(f"| {test} vs {ref} | " + " | ".join(f"{fmt(bd[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |")
        lines.append("")
    if not complete:
        return "\n".join(lines + ["- 判定：3シーンの54 runが揃ってから（事前規則）", ""]) + "\n"
    scenes = [scene for _, scene in SCENES]
    value = lambda scene, test, ref, m: results[(scene, test, ref)][m]
    o3 = [value(s, "O3", "O0", "PSNR") for s in scenes]
    defined = lambda vs: all(v is not None for v in vs)
    h13 = (defined(o3) and sum(v <= H13_PCT for v in o3) >= 2 and all(v <= H13_WORSE for v in o3)
           and all(defined([value(s, "O3", "O0", m) for s in scenes]) and np.mean([value(s, "O3", "O0", m) for s in scenes]) <= 0
                   for m in ("SSIM", "LPIPS")))
    q = [value(s, "O3", "O1", "PSNR") for s in scenes]
    h13q = defined(q) and np.mean(q) <= H13Q_PCT and sum(v <= 0 for v in q) >= 2
    lines += [f"- H13（O3 vs O0：PSNR BD ≤ −5%のシーンが2つ以上、+2%超なし、SSIM・LPIPSの3シーン平均 ≤ 0）：{'成立' if h13 else '不成立'}"
              f"（PSNR：" + "、".join(f"{s} {fmt(v)}" for s, v in zip(scenes, o3)) + "）",
              f"- H13-Q（O3 vs O1：PSNR BDの3シーン平均 ≤ −2%、0以下が2シーン以上）：{'成立' if h13q else '不成立'}"
              f"（" + "、".join(f"{s} {fmt(v)}" for s, v in zip(scenes, q)) + "）",
              "- 判定：" + ("**Orbit-T（回転を含む）は一般性あり → Phase 2（int版、F2の土台）へ**" if h13 and h13q else
                           "**利得は一般的だが、回転そのものの寄与は示せない**" if h13 else
                           "**playroomに限った改善**（scene-specific）"), ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
