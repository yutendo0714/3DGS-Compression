"""E011 tables (Orbit-T): official float vs per-channel steps (O1) vs rotation + steps (O3).

Applies the pre-registered rules of docs/experiments/E011_orbit_training.md (H11, H11-Q)
and rewrites the note's results block. BD-rates are on the real bitstream (PCHIP, common
interval) for PSNR, SSIM and LPIPS; same-λ points also get the raw size ratio, the paired
per-view ΔPSNR and the matched-PSNR ratio (raw ratio × exp(−k·ΔPSNR), k from the paper's
float curve as in E003).

    python -m gsclab.analysis.orbit_training
"""
import json
import math

from ..paths import OUTPUTS, ROOT
from .baselines import MIB, NOTES, link, read_results, replace_block, wandb_links
from .latent_collapse import float_slope, paired_dpsnr
from .rd import bd_rate

NOTE = NOTES / "E011_orbit_training.md"
SCENE = ("deep_blending", "playroom")
LAMBDAS = ("0.001", "0.004", "0.016")
ARMS = {"O0": "公式float", "O1": "チャネル別ステップ", "O3": "回転Q＋チャネル別ステップ"}
H11_PCT, H11Q_PCT = -5.0, -2.0
METRICS = ("PSNR", "SSIM", "LPIPS")


def run_dir(arm: str, lam: str):
    base = OUTPUTS / "E011" / SCENE[0] / SCENE[1]
    if arm == "O0":
        return (OUTPUTS / "E001" / SCENE[0] / SCENE[1] / "float_lmb0.004") if lam == "0.004" else base / f"float_lmb{lam}"
    return base / f"orbit_lmb{lam}_{'steps' if arm == 'O1' else 'rotsteps'}"


def point(path) -> dict | None:
    if not (path / "results.json").exists():
        return None
    r = read_results(path / "results.json")
    ledger = json.loads((path / "ledger.json").read_text())
    return {"dir": path, "bytes": r["actual_total_bytes"], "feat": ledger["feat"], "anchors": r["anchors"],
            **{m: r[m] for m in METRICS}}


def metric_bd(ref: list[dict], test: list[dict], metric: str) -> float | None:
    if len(ref) < 2 or len(test) < 2:
        return None
    sign = -1.0 if metric == "LPIPS" else 1.0
    curve = lambda c: ([p["bytes"] / MIB for p in c], [sign * p[metric] for p in c])
    return bd_rate(*curve(ref), *curve(test), min_overlap_db=0.05 if metric == "PSNR" else 0.0)


def matched_ratio(test: dict, ref: dict) -> tuple[float, float, float]:
    """(raw size ratio, paired ΔPSNR, matched-PSNR ratio) of `test` vs `ref` at the same λ."""
    dpsnr, _ = paired_dpsnr(test["dir"], ref["dir"])
    k = float_slope(*SCENE, ref["PSNR"])
    raw = test["bytes"] / ref["bytes"]
    return raw, dpsnr, raw * math.exp(-k * dpsnr)


def table() -> str:
    links = wandb_links()
    points = {arm: {lam: point(run_dir(arm, lam)) for lam in LAMBDAS} for arm in ARMS}
    lines = ["### 集計（`python -m gsclab.analysis.orbit_training` が自動生成）", "",
             f"**{SCENE[0]}/{SCENE[1]}**", "",
             "| λ | 系 | PSNR | SSIM | LPIPS | 全体 B | 特徴 B | anchors | O0比：サイズ（生） | ΔPSNR（対応差 ± SE） | 同PSNR換算 | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        for arm, name in ARMS.items():
            p = points[arm][lam]
            if p is None:
                lines.append(f"| {lam} | {arm} {name} | （未完了） |  |  |  |  |  |  |  |  |  |")
                continue
            ref = points["O0"][lam]
            if arm != "O0" and ref:
                raw, _, matched = matched_ratio(p, ref)
                mean, se = paired_dpsnr(p["dir"], ref["dir"])
                cmp = f"{raw:.3f} | {mean:+.3f} ± {se:.3f} | {matched:.3f}"
            else:
                cmp = "— | — | —"
            url = links.get(str(p["dir"].relative_to(ROOT)), "")
            lines.append(f"| {lam} | {arm} {name} | {p['PSNR']:.3f} | {p['SSIM']:.4f} | {p['LPIPS']:.4f} | {p['bytes']:,} "
                         f"| {p['feat']:,} | {p['anchors']:,} | {cmp} | {link(url)} |")
    seed1 = point(OUTPUTS / "E011" / SCENE[0] / SCENE[1] / "float_lmb0.004_seed1")
    if seed1 and points["O0"]["0.004"]:
        raw, _, matched = matched_ratio(seed1, points["O0"]["0.004"])
        mean, se = paired_dpsnr(seed1["dir"], points["O0"]["0.004"]["dir"])
        lines += ["", f"参考（seedによるばらつき）：O0 seed 1（λ=0.004）は {seed1['PSNR']:.3f} dB / {seed1['bytes']:,} B。"
                      f"seed 0に対して生のサイズ比 {raw:.3f}、ΔPSNR {mean:+.3f} ± {se:.3f} dB、同PSNR換算 {matched:.3f}。"]
    complete = all(points[arm][lam] for arm in ARMS for lam in LAMBDAS)
    curve = {arm: [points[arm][lam] for lam in LAMBDAS if points[arm][lam]] for arm in ARMS}
    fmt = lambda v: "—" if v is None else f"{v:+.2f}%"
    lines += ["", "| 比較 | BD-rate PSNR | BD-rate SSIM | BD-rate LPIPS |", "|---|---|---|---|"]
    bd = {}
    for test, ref in (("O1", "O0"), ("O3", "O0"), ("O3", "O1")):
        bd[(test, ref)] = {m: metric_bd(curve[ref], curve[test], m) for m in METRICS}
        lines.append(f"| {test} vs {ref} | " + " | ".join(fmt(bd[(test, ref)][m]) for m in METRICS) + " |")
    if not complete:
        return "\n".join(lines + ["", "- 判定：9点が揃ってから（事前規則）", ""]) + "\n"
    o3 = bd[("O3", "O0")]
    h11 = all(v is not None for v in o3.values()) and o3["PSNR"] <= H11_PCT and o3["SSIM"] <= 0 and o3["LPIPS"] <= 0
    matched_vs_o1 = [matched_ratio(points["O3"][lam], points["O1"][lam])[2] for lam in LAMBDAS]
    o3_o1 = bd[("O3", "O1")]["PSNR"]
    h11q = o3_o1 is not None and o3_o1 <= H11Q_PCT and all(r < 1 for r in matched_vs_o1)
    lines += ["",
              f"- H11（O3 vs O0：PSNRのBD-rate ≤ −5%、SSIM・LPIPS ≤ 0）：{'成立' if h11 else '不成立'}",
              f"- H11-Q（O3 vs O1：PSNRのBD-rate ≤ −2%、各λの同PSNR換算比 < 1）：{'成立' if h11q else '不成立'}"
              f"（各λの比：" + "、".join(f"λ={lam} {r:.3f}" for lam, r in zip(LAMBDAS, matched_vs_o1)) + "）",
              "- 判定：" + ("**Go**（2シーン×3レートとint版への移植を設計する）" if h11 and h11q else
                           "利得はチャネル別ステップによるもの（回転の主張は支持されない）" if h11 else
                           "**全anchor共通のゲージ（Orbitの元の形）はno-go**（提案書の撤退基準）"), ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
