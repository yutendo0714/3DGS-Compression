"""E019 tables (Orbit Phase 2: Orbit-T on the integer codec with F2) on playroom and room.

Arms, two seeds each: F2 = the integer codec with `latent_context_rounding` (E004's runs where the note says so,
E019's otherwise) and OI = Orbit-T on top of it (E019). The official integer codec (E001, seed 0 only) is
descriptive. H19 (Orbit-T's gain survives on the integer codec): OI vs F2 on both scenes, each with PSNR BD-rate
<= -5%, its seed-bootstrap 95th percentile < 0, and SSIM and LPIPS BD-rates <= 0; decided once both scenes'
24 runs exist. Rules: docs/experiments/E019_orbit_int.md.

    python -m gsclab.analysis.orbit_int
"""
import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_g3 import SEEDS, bootstrap, mean_curve
from .orbit_reco import LIVE_CHANNEL_BYTES, ledger, live_channels
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E019_orbit_int.md"
SCENES = {("deep_blending", "playroom"): ("0.001", "0.004", "0.016"),
          ("mipnerf360", "room"): ("0.0006", "0.002", "0.008")}
ARMS = ("F2", "OI")
E004_F2 = {("playroom", "0.001", 0), ("playroom", "0.004", 0), ("playroom", "0.016", 0), ("playroom", "0.004", 1)}
H19_PCT = -5.0


def run_dir(dataset: str, scene: str, arm: str, lam: str, seed: int):
    if arm == "OI":
        return OUTPUTS / "E019" / dataset / scene / f"orbit_int_lmb{lam}_rotsteps_round_seed{seed}"
    exp = "E004" if (scene, lam, seed) in E004_F2 else "E019"
    return OUTPUTS / exp / dataset / scene / f"xint_lmb{lam}_round_seed{seed}"


def official_int(dataset: str, scene: str, lam: str):
    return point(OUTPUTS / "E001" / dataset / scene / f"int_lmb{lam}")


def cells(dataset: str, scene: str) -> dict:
    return {(arm, lam): [point(run_dir(dataset, scene, arm, lam, s)) for s in SEEDS]
            for arm in ARMS for lam in SCENES[(dataset, scene)]}


def fmt(value) -> str:
    return "—" if value is None or (isinstance(value, float) and np.isnan(value)) else f"{value:+.2f}%"


def row(lam, arm, runs, expected) -> str:
    runs = [r for r in runs if r]
    if not runs:
        return f"| {lam} | {arm} | 0/{expected} |  |  |  |  |  |  |  |"
    share = lambda k: np.mean([100 * ledger(r)[k] / ledger(r)["total"] for r in runs])
    return (f"| {lam} | {arm} | {len(runs)}/{expected} | {np.mean([r['PSNR'] for r in runs]):.3f} "
            f"| {np.mean([r['SSIM'] for r in runs]):.4f} | {np.mean([r['LPIPS'] for r in runs]):.4f} "
            f"| {np.mean([r['bytes'] for r in runs]):,.0f} | {share('anchor_latent'):.2f} | {share('feat'):.2f} "
            f"| {[live_channels(r) for r in runs]} |")


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.orbit_int` が自動生成）", ""]
    verdicts, complete = {}, True
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    for (dataset, scene), lambdas in SCENES.items():
        data = cells(dataset, scene)
        official = {lam: official_int(dataset, scene, lam) for lam in lambdas}
        lines += [f"**{dataset}/{scene}**", "",
                  "| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | latent % | 特徴 % | 生きたlatentのチャネル（seedごと） |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for lam in lambdas:
            for arm in ARMS:
                lines.append(row(lam, arm, data[(arm, lam)], len(SEEDS)))
            lines.append(row(lam, "公式int（E001、seed 0）", [official[lam]], 1))
        lines.append("")
        if not all(r is not None for runs in data.values() for r in runs):
            complete = False
            lines += ["（このシーンの12 runが揃ってからBD-rateを出す）", ""]
            continue
        bd = {m: metric_bd(mean_curve(data, "F2", lambdas), mean_curve(data, "OI", lambdas), m) for m in METRICS}
        q = bootstrap(data, "OI", "F2", lambdas, np.random.default_rng(0))
        verdicts[scene] = (bd, q)
        lines += header + ["| OI vs F2 | " + " | ".join(f"{fmt(bd[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |", ""]
        if all(official.values()):
            ref = [official[lam] for lam in lambdas]
            lines += ["記述（公式intはseed 0だけなので区間なし）：" + "、".join(
                f"{arm} vs 公式int：PSNR {fmt(metric_bd(ref, mean_curve(data, arm, lambdas), 'PSNR'))}・"
                f"SSIM {fmt(metric_bd(ref, mean_curve(data, arm, lambdas), 'SSIM'))}・"
                f"LPIPS {fmt(metric_bd(ref, mean_curve(data, arm, lambdas), 'LPIPS'))}" for arm in ARMS), ""]
    lines.append(f"（生きたlatentのチャネル：streamが{LIVE_CHANNEL_BYTES:,} B以上）")
    lines.append("")
    if not complete:
        return "\n".join(lines + ["- H19：2シーンの24 runが揃ってから（事前規則）", ""]) + "\n"

    def passes(scene):
        bd, q = verdicts[scene]
        return (all(bd[m] is not None for m in METRICS) and bd["PSNR"] <= H19_PCT and q["PSNR"][1] < 0
                and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0)

    def non_positive(scene):
        bd, _ = verdicts[scene]
        return all(bd[m] is not None and bd[m] <= 0 for m in METRICS)

    h19 = all(passes(s) for s in verdicts)
    small = all(non_positive(s) for s in verdicts)
    lines += [f"- H19（OI vs F2：2シーンとも、PSNR BD ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：{'成立' if h19 else '不成立'}"
              "（" + "、".join(f"{s} {'満たす' if passes(s) else '満たさない'}" for s in verdicts) + "）",
              "- 判定：" + ("**Orbit-Tは整数版でも効く → Phase 3（全シーン、整数版）を設計する**" if h19 else
                           "**整数版では小さい改善**（QATとの相互作用を調べる）" if small else
                           "**整数版への移植で得が失われる**（原因を調べる）"), ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
