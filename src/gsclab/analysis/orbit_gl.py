"""E021 tables (Orbit's next forms: OL = the full linear gauge, OKR = the learned rotation started at the KLT) on
mipnerf360/room.

Arms: O0 / O1 / O3 from E013, OK from E020 (two seeds each), OL and OKR from E021. H21-L (OL vs O3, bootstrap
stream 0) and H21-K (OKR vs OK, stream 1) are each decided as soon as that arm's six runs exist; OKR vs O3 also
picks the method when H21-K holds, OL vs OKR when both hold. Descriptive comparisons use stream 2. Rules:
docs/experiments/E021_orbit_gl.md.

    python -m gsclab.analysis.orbit_gl
"""
import numpy as np
import torch

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_g3 import SEEDS, bootstrap, mean_curve
from .orbit_klt import LAMBDAS, SCENE, fmt, run_dir as e020_dir
from .orbit_reco import LIVE_CHANNEL_BYTES, ledger, live_channels
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E021_orbit_gl.md"
ARMS = ("O0", "O1", "O3", "OK", "OL", "OKR")
SUFFIX = {"OL": "linear", "OKR": "kltrotsteps"}
H21_PCT = -2.0


def run_dir(arm: str, lam: str, seed: int):
    if arm in SUFFIX:
        return OUTPUTS / "E021" / SCENE[0] / SCENE[1] / f"orbit_gl_lmb{lam}_{SUFFIX[arm]}_seed{seed}"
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
    return all(bd[m] is not None for m in METRICS) and bd["PSNR"] <= H21_PCT and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0


def non_positive(bd) -> bool:
    return all(bd[m] is not None and bd[m] <= 0 for m in METRICS)


def gauge(run) -> str:
    """cond(M) and |sym G|_F / |skew G|_F of an OL run (from final.pt)."""
    path = run["dir"] / "checkpoints" / "final.pt"
    if not path.exists():
        return "—"
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
    g = state["orbit_linear_generator"].double()
    singular = torch.linalg.svdvals(torch.linalg.matrix_exp(g))
    return f"{float(singular.max() / singular.min()):.1f} / {float((g + g.T).norm() / 2):.2f} / {float((g - g.T).norm() / 2):.2f}"


def table() -> str:
    data = cells()
    lines = ["### 集計（`python -m gsclab.analysis.orbit_gl` が自動生成）", "",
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
    ol_runs = [(lam, s, r) for lam in LAMBDAS for s, r in zip(SEEDS, data[("OL", lam)]) if r]
    if ol_runs:
        lines += ["OLのゲージ（runごと、cond(M) / Gの対称部分の|·|_F / 歪対称部分の|·|_F）：" +
                  "、".join(f"λ={lam} seed {s}：{gauge(r)}" for lam, s, r in ol_runs), ""]
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    verdicts, rows = [], []
    have = {arm: complete(data, arm) for arm in ARMS}
    if have["OL"] and have["O3"]:
        bd_l, row = comparison(data, "OL", "O3", np.random.default_rng(0))
        rows.append(row)
        verdicts.append(f"- H21-L（OL vs O3：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0）：{'成立' if passes(bd_l) else '不成立'}")
    else:
        bd_l = None
        verdicts.append("- H21-L：OLの6 runが揃ってから（事前規則）")
    if have["OKR"] and have["OK"]:
        bd_k, row = comparison(data, "OKR", "OK", np.random.default_rng(1))
        rows.append(row)
        verdicts.append(f"- H21-K（OKR vs OK：PSNR BD ≤ −2%、SSIM・LPIPS ≤ 0）：{'成立' if passes(bd_k) else '不成立'}")
    else:
        bd_k = None
        verdicts.append("- H21-K：OKRの6 runが揃ってから（事前規則）")
    if rows:
        lines += header + rows + [""]
    lines += verdicts
    described = []
    if all(have.values()):
        rng = np.random.default_rng(2)
        okr_vs_o3, row_okr_o3 = comparison(data, "OKR", "O3", rng)
        ol_vs_okr, row_ol_okr = comparison(data, "OL", "OKR", rng)
        described = [row_okr_o3, row_ol_okr] + [comparison(data, "OL", ref, rng)[1] for ref in ("O0", "OK")]
        h_l, h_k = passes(bd_l), passes(bd_k)
        if h_l and h_k:
            verdict = ("**OLをOrbitの方法にする**" if ol_vs_okr["PSNR"] is not None and ol_vs_okr["PSNR"] <= 0
                       else "**OKRをOrbitの方法にする**") + "（両方成立、OL vs OKRで選ぶ。KLTから始めるOLを別のノートで考える）"
        elif h_l:
            verdict = "**OL（一般の線形ゲージ）をOrbitの方法にする** → 整数版への移植と、シーンを増やした評価を設計する"
        elif h_k:
            verdict = ("**KLTの上で学ぶ回転は、KLTより良い**（SHTCとの線引き）。" +
                       ("OKR vs O3も3指標で0以下なので、**OKRを方法の候補にする**" if non_positive(okr_vs_o3)
                        else "OKR vs O3は3指標で0以下ではないので、**方法はO3のまま**"))
        else:
            verdict = "**一般の線形ゲージも、KLTからの開始も、Orbit-Tを改善しない** → O3を方法のまま、シーンを増やした評価とReCo-Sへ"
        lines += ["- 判定：" + verdict]
    else:
        lines += ["- 判定：両方の系の12 runが揃ってから"]
    lines.append("")
    if described:
        lines += ["記述（判定にはOKR vs O3・OL vs OKRだけを使う。ブートストラップの乱数はseed 2）：", ""] + header + described + [""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
