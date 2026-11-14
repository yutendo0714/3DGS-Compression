"""E020 tables (Orbit-T's learned rotation vs a fixed KLT basis, SHTC-style) on mipnerf360/room.

Arms: O0 / O1 / O3 from E013 (two seeds) and OK = the KLT of the Scaffold-GS features at load + learned channel
steps (E020, two seeds). H20 (the learned rotation beats the fixed KLT) is O3 vs OK, decided as soon as OK's six
runs exist; OK vs O1 (which also picks the outcome when H20 fails) and OK vs O0 are reported with their own
bootstrap stream. Rules: docs/experiments/E020_orbit_klt.md.

    python -m gsclab.analysis.orbit_klt
"""
import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_g3 import SEEDS, bootstrap, mean_curve, run_dir as e013_dir
from .orbit_reco import LIVE_CHANNEL_BYTES, ledger, live_channels
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E020_orbit_klt.md"
SCENE = ("mipnerf360", "room")
LAMBDAS = ("0.0006", "0.002", "0.008")
ARMS = ("O0", "O1", "O3", "OK")
H20_PCT = -2.0


def run_dir(arm: str, lam: str, seed: int):
    if arm == "OK":
        return OUTPUTS / "E020" / SCENE[0] / SCENE[1] / f"orbit_klt_lmb{lam}_kltsteps_seed{seed}"
    return e013_dir(*SCENE, arm, lam, seed)


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS] for arm in ARMS for lam in LAMBDAS}


def fmt(value) -> str:
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:+.2f}%"


def comparison(data, test, ref, rng) -> tuple[dict, str]:
    bd = {m: metric_bd(mean_curve(data, ref, LAMBDAS), mean_curve(data, test, LAMBDAS), m) for m in METRICS}
    q = bootstrap(data, test, ref, LAMBDAS, rng)
    return bd, f"| {test} vs {ref} | " + " | ".join(f"{fmt(bd[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |"


def table() -> str:
    data = cells()
    lines = ["### 集計（`python -m gsclab.analysis.orbit_klt` が自動生成）", "",
             "| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % | 生きたlatentのチャネル（seedごと） |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        for arm in ARMS:
            runs = [r for r in data[(arm, lam)] if r]
            if not runs:
                lines.append(f"| {lam} | {arm} | 0/{len(SEEDS)} |  |  |  |  |  |  |  |")
                continue
            share = lambda k: np.mean([100 * ledger(r)[k] / ledger(r)["total"] for r in runs])
            lines.append(f"| {lam} | {arm} | {len(runs)}/{len(SEEDS)} | {np.mean([r['PSNR'] for r in runs]):.3f} "
                         f"| {np.mean([r['SSIM'] for r in runs]):.4f} | {np.mean([r['LPIPS'] for r in runs]):.4f} "
                         f"| {np.mean([r['bytes'] for r in runs]):,.0f} | {share('anchor_latent'):.2f} | {share('feat'):.2f} "
                         f"| {[live_channels(r) for r in runs]} |")
    lines += ["", f"（生きたlatentのチャネル：streamが{LIVE_CHANNEL_BYTES:,} B以上）", ""]
    if not all(r is not None for arm in ARMS for lam in LAMBDAS for r in data[(arm, lam)]):
        return "\n".join(lines + ["- H20：OKの6 runが揃ってから（事前規則）", ""]) + "\n"
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    bd, row = comparison(data, "O3", "OK", np.random.default_rng(0))
    defined = all(bd[m] is not None for m in METRICS)
    h20 = defined and bd["PSNR"] <= H20_PCT and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0
    rng = np.random.default_rng(1)
    klt_vs_steps, klt_row = comparison(data, "OK", "O1", rng)
    _, official_row = comparison(data, "OK", "O0", rng)
    klt_helps = klt_vs_steps["PSNR"] is not None and klt_vs_steps["PSNR"] <= H20_PCT
    lines += header + [row, "",
                       f"- H20（O3 vs OK：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0）：{'成立' if h20 else '不成立'}",
                       "- 判定：" + ("**学習する回転は、固定したKLTより良い**（SHTCとの線引きに使える）" if h20 else
                                    "**得の主な部分は、エネルギーが集まる座標でのステップの割り当て。学習する回転はKLTより良くない**" if klt_helps else
                                    "**KLTはステップだけより良くもなく、学習する回転との差も示せない**"), "",
                       "記述（OK vs O1は、H20不成立のときの分岐にも使う。ブートストラップの乱数はseed 1）：", ""] + header + [klt_row, official_row, ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
