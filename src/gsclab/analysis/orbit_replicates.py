"""E012 tables (Orbit-T replicates): official float (O0) vs rotation + steps (O3), three seeds.

Seed-mean curves, their BD-rates (PSNR, SSIM, LPIPS) and a bootstrap over seeds (resample
the three seeds of every (arm, λ) cell with replacement, 2000 draws, numpy seed 0), with
the pre-registered rules of docs/experiments/E012_orbit_training_replicates.md.

    python -m gsclab.analysis.orbit_replicates
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_training import LAMBDAS, METRICS, SCENE, metric_bd, point
from .orbit_training import run_dir as e011_dir

NOTE = NOTES / "E012_orbit_training_replicates.md"
SEEDS = (0, 1, 2)
H12_PCT, DRAWS = -5.0, 2000
STREAMS = ("anchor_latent", "feat", "offset", "gaussian_scaling", "position_scaling", "geom")


def run_dir(arm: str, lam: str, seed: int):
    if seed == 0:
        return e011_dir(arm, lam)
    if arm == "O0" and lam == "0.004" and seed == 1:
        return OUTPUTS / "E011" / SCENE[0] / SCENE[1] / "float_lmb0.004_seed1"
    name = f"float_lmb{lam}_seed{seed}" if arm == "O0" else f"orbit_lmb{lam}_rotsteps_seed{seed}"
    return OUTPUTS / "E012" / SCENE[0] / SCENE[1] / name


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, seed)) for seed in SEEDS] for arm in ("O0", "O3") for lam in LAMBDAS}


def mean_curve(data: dict, arm: str, pick=None) -> list[dict]:
    """Seed-mean point per λ (`pick` = per-λ seed indices for a bootstrap draw)."""
    curve = []
    for j, lam in enumerate(LAMBDAS):
        runs = data[(arm, lam)]
        chosen = [runs[i] for i in (pick[j] if pick is not None else range(len(runs)))]
        curve.append({k: float(np.mean([r[k] for r in chosen])) for k in ("bytes", *METRICS)})
    return curve


def table() -> str:
    data = cells()
    lines = ["### 集計（`python -m gsclab.analysis.orbit_replicates` が自動生成）", "",
             "| λ | 系 | 完了seed | PSNR 平均 ± SD | SSIM 平均 | LPIPS 平均 | 全体 B 平均 ± SD | latent % | 特徴 % |",
             "|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        for arm in ("O0", "O3"):
            runs = [r for r in data[(arm, lam)] if r]
            if not runs:
                lines.append(f"| {lam} | {arm} | 0/3 |  |  |  |  |  |  |")
                continue
            ledgers = [json.loads((r["dir"] / "ledger.json").read_text()) for r in runs]
            share = lambda k: np.mean([100 * l[k] / l["total"] for l in ledgers])
            psnr, size = [r["PSNR"] for r in runs], [r["bytes"] for r in runs]
            lines.append(f"| {lam} | {arm} | {len(runs)}/3 | {np.mean(psnr):.3f} ± {np.std(psnr, ddof=1) if len(runs) > 1 else 0:.3f} "
                         f"| {np.mean([r['SSIM'] for r in runs]):.4f} | {np.mean([r['LPIPS'] for r in runs]):.4f} "
                         f"| {np.mean(size):,.0f} ± {np.std(size, ddof=1) if len(runs) > 1 else 0:,.0f} "
                         f"| {share('anchor_latent'):.2f} | {share('feat'):.2f} |")
    complete = all(all(r is not None for r in runs) for runs in data.values())
    if not complete:
        return "\n".join(lines + ["", "- 判定：18点（2系×3λ×3 seed）が揃ってから（事前規則）", ""]) + "\n"
    bd = {m: metric_bd(mean_curve(data, "O0"), mean_curve(data, "O3"), m) for m in METRICS}
    rng = np.random.default_rng(0)
    draws = {m: [] for m in METRICS}
    for _ in range(DRAWS):
        picks = {arm: [rng.integers(0, len(SEEDS), len(SEEDS)) for _ in LAMBDAS] for arm in ("O0", "O3")}
        ref, test = mean_curve(data, "O0", picks["O0"]), mean_curve(data, "O3", picks["O3"])
        for m in METRICS:
            v = metric_bd(ref, test, m)
            if v is not None:
                draws[m].append(v)
    q = {m: np.percentile(draws[m], (5, 95)) if draws[m] else (np.nan, np.nan) for m in METRICS}
    lines += ["", "| 指標 | BD-rate（平均の曲線、O3 vs O0） | ブートストラップ 5〜95% | 計算できた回数 |", "|---|---|---|---|"]
    fmt = lambda v: "—" if v is None or np.isnan(v) else f"{v:+.2f}%"
    for m in METRICS:
        lines.append(f"| {m} | {fmt(bd[m])} | {fmt(q[m][0])} 〜 {fmt(q[m][1])} | {len(draws[m])}/{DRAWS} |")
    ok = lambda v, bar: v is not None and not np.isnan(v) and v <= bar   # an undefined BD-rate never passes
    h12 = ok(bd["PSNR"], H12_PCT) and ok(q["PSNR"][1], -1e-12) and ok(bd["SSIM"], 0) and ok(bd["LPIPS"], 0)
    perc = ok(q["SSIM"][1], -1e-12) and ok(q["LPIPS"][1], -1e-12)
    lines += ["",
              f"- H12（平均曲線のPSNR BD-rate ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：{'成立' if h12 else '不成立'}",
              f"- H12-perc（SSIM・LPIPSのBD-rateの95パーセンタイルがともに < 0）：{'成立' if perc else '不成立'}",
              "- 判定：" + ("**Orbit-TをG3へ**（3シーン×3レート、O1も複数seed、int版への移植の設計）" if h12 else
                           "**知覚系の指標だけの改善**と記録" if perc else "**Orbit-T（全anchor共通のゲージの学習）はno-go**"), ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
