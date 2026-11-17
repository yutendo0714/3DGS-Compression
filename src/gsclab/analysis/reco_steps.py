"""E022 tables (ReCo-S: per-anchor quantisation steps from the decoded context, on Orbit-T) on mipnerf360/room.

Arms: O0 / O3 from E013 (two seeds), RS = O3 + per-anchor steps for the offsets and the Gaussian scaling, RSF = RS
+ the features (E022). H22-S (RS vs O3, bootstrap stream 0) and H22-F (RSF vs O3, stream 1) are each decided as
soon as that arm's six runs exist; RSF vs RS picks the form when both hold. Descriptive comparisons use stream 2.
Rules: docs/experiments/E022_reco_steps.md.

    python -m gsclab.analysis.reco_steps
"""
import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_g3 import SEEDS, bootstrap, mean_curve
from .orbit_klt import LAMBDAS, SCENE, fmt, run_dir as e020_dir
from .orbit_reco import LIVE_CHANNEL_BYTES, ledger, live_channels
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E022_reco_steps.md"
ARMS = ("O0", "O3", "RS", "RSF")
SUFFIX = {"RS": "og", "RSF": "ogf"}
H22_PCT = -2.0
STREAM_KEYS = ("offset", "gaussian_scaling", "feat", "anchor_latent")


def run_dir(arm: str, lam: str, seed: int):
    if arm in SUFFIX:
        return OUTPUTS / "E022" / SCENE[0] / SCENE[1] / f"reco_steps_lmb{lam}_rotsteps_{SUFFIX[arm]}_seed{seed}"
    return e020_dir(arm, lam, seed)


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS] for arm in ARMS for lam in LAMBDAS}


def complete(data, arm) -> bool:
    return all(r is not None for lam in LAMBDAS for r in data[(arm, lam)])


def comparison(data, test, ref, rng) -> tuple[dict, str]:
    bd = {m: metric_bd(mean_curve(data, ref, LAMBDAS), mean_curve(data, test, LAMBDAS), m) for m in METRICS}
    q = bootstrap(data, test, ref, LAMBDAS, rng)
    return bd, f"| {test} vs {ref} | " + " | ".join(f"{fmt(bd[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |"


def passes(bd) -> bool:
    return all(bd[m] is not None for m in METRICS) and bd["PSNR"] <= H22_PCT and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0


def table() -> str:
    data = cells()
    lines = ["### 集計（`python -m gsclab.analysis.reco_steps` が自動生成）", "",
             "| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | offset % | Gaussスケール % | 特徴 % | latent % | 生きたlatentのチャネル（seedごと） |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        for arm in ARMS:
            runs = [r for r in data[(arm, lam)] if r]
            if not runs:
                lines.append(f"| {lam} | {arm} | 0/{len(SEEDS)} |  |  |  |  |  |  |  |  |  |")
                continue
            share = lambda k: np.mean([100 * ledger(r).get(k, 0) / ledger(r)["total"] for r in runs])
            lines.append(f"| {lam} | {arm} | {len(runs)}/{len(SEEDS)} | {np.mean([r['PSNR'] for r in runs]):.3f} "
                         f"| {np.mean([r['SSIM'] for r in runs]):.4f} | {np.mean([r['LPIPS'] for r in runs]):.4f} "
                         f"| {np.mean([r['bytes'] for r in runs]):,.0f} | "
                         + " | ".join(f"{share(k):.2f}" for k in STREAM_KEYS)
                         + f" | {[live_channels(r) for r in runs]} |")
    lines += ["", f"（生きたlatentのチャネル：streamが{LIVE_CHANNEL_BYTES:,} B以上）", ""]
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    have = {arm: complete(data, arm) for arm in ARMS}
    rows, verdicts, bd = [], [], {}
    for arm, label, stream in (("RS", "H22-S", 0), ("RSF", "H22-F", 1)):
        if have[arm] and have["O3"]:
            bd[arm], row = comparison(data, arm, "O3", np.random.default_rng(stream))
            rows.append(row)
            verdicts.append(f"- {label}（{arm} vs O3：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0）：{'成立' if passes(bd[arm]) else '不成立'}")
        else:
            verdicts.append(f"- {label}：{arm}の6 runが揃ってから（事前規則）")
    if rows:
        lines += header + rows + [""]
    lines += verdicts
    described = []
    if all(have.values()):
        rng = np.random.default_rng(2)
        rsf_vs_rs, row = comparison(data, "RSF", "RS", rng)
        described = [row] + [comparison(data, arm, "O0", rng)[1] for arm in ("RS", "RSF")]
        s, f = passes(bd["RS"]), passes(bd["RSF"])
        if s and f:
            verdict = ("**RSF（特徴も含める）をReCo-Sの形にする**" if rsf_vs_rs["PSNR"] is not None and rsf_vs_rs["PSNR"] <= 0
                       else "**RS（offset・Gaussのスケール）をReCo-Sの形にする**") + "（両方成立、RSF vs RSで選ぶ）"
        elif s:
            verdict = "**ReCo-S（offset・Gaussのスケール）はOrbit-Tに得を足す** → 2つ目のシーンと、E021の方法との組み合わせを設計する"
        elif f:
            verdict = "**得は特徴のステップから来る**（offset・Gaussのスケールだけでは足りない） → RSFで2つ目のシーンと組み合わせを設計する"
        else:
            verdict = "**復号済みの文脈から予測するanchorごとのステップは、Orbit-Tを改善しない** → 次は、送る領域コードからステップを決める形"
        lines += ["- 判定：" + verdict]
    else:
        lines += ["- 判定：両方の系の12 runが揃ってから"]
    lines.append("")
    if described:
        lines += ["記述（判定にはRSF vs RSだけを使う。ブートストラップの乱数はseed 2）：", ""] + header + described + [""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
