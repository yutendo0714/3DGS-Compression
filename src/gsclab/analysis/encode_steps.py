"""E005 table: encode-time step scaling against the λ curve, metric by metric.

For every `outputs/E005/**/encode_steps.json`: the size ratio and the paired per-view
metric differences against the β = 1 re-encoding, and the matched-metric size ratio
r_m = size ratio × exp(−k_m·Δm), with k_m = d ln(size)/d m of the paper's float curve for
the scene (PCHIP at the run's value, as in E003). Applies the pre-registered H5/H5′ rules
of docs/experiments/E005_encode_time_steps.md and rewrites the note's results block.

    python -m gsclab.analysis.encode_steps
"""
import json
import math
import re

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, paper_values, replace_block, wandb_links
from .latent_collapse import float_slope

METRICS = ("PSNR", "SSIM", "LPIPS")
H5_RATIO, H5_PRIME_RATIO, MAJORITY = 0.97, 0.99, 3
POPULATION = ("E003/deep_blending/playroom/int_lmb0.004_qat5k", "E003/deep_blending/playroom/int_lmb0.004_seed1",
              "E001/deep_blending/drjohnson/int_lmb0.004", "E001/mipnerf360/bicycle/int_lmb0.002")


def secant_slope(dataset: str, scene: str, lam: float, metric: str) -> float:
    """d ln(MiB)/d metric between the paper's float points either side of λ (reference only)."""
    points = sorted((l, r) for (d, s, l), r in paper_values("float_30k").items() if (d, s) == (dataset, scene))
    i = [l for l, _ in points].index(lam)
    a, b = points[max(i - 1, 0)][1], points[min(i + 1, len(points) - 1)][1]
    return (math.log(a["size_mib"]) - math.log(b["size_mib"])) / (a[metric] - b[metric])


def paired(per_view: dict, reference: dict, metric: str) -> tuple[float, float]:
    d = np.array([per_view[v][metric] - reference[v][metric] for v in sorted(reference)])
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def rows() -> list[dict]:
    out = []
    for path in sorted(OUTPUTS.glob("E005/*/*/*/encode_steps.json")):
        p = json.loads(path.read_text())
        dataset, scene = path.parts[-4], path.parts[-3]
        lam = float(re.search(r"lmb([0-9.]+)", path.parts[-2]).group(1))
        (base,) = [v for v in p["variants"] if v["attribute"] == "none"]
        k = {m: float_slope(dataset, scene, base["metrics"][m], m.lower()) for m in METRICS}
        k_secant = {m: secant_slope(dataset, scene, lam, m.lower()) for m in METRICS}
        for v in p["variants"]:
            ratio = v["bytes"] / base["bytes"]
            entry = {"run": p["run"], "path": path, "attribute": v["attribute"], "beta": v["beta"],
                     "bytes": v["bytes"], "ratio": ratio, "control_ok": base["identical_to_run"]}
            for m in METRICS:
                delta = v["metrics"][m] - base["metrics"][m]
                entry[f"d_{m}"] = paired(v["per_view"], base["per_view"], m)
                entry[f"r_{m}"] = ratio * math.exp(-k[m] * delta)
                entry[f"r_{m}_secant"] = ratio * math.exp(-k_secant[m] * delta)
            out.append(entry)
    return out


def judgement(data: list[dict]) -> list[str]:
    feat = {}
    for r in data:
        if r["attribute"] == "feat":
            feat.setdefault(r["run"], []).append(r)
    missing = [run for run in POPULATION if run not in feat]
    if missing:
        return [f"- 判定：対象4 runが揃ってから（未完了：{', '.join(missing)}）"]
    if not all(r["control_ok"] for r in data if r["run"] in POPULATION):
        return ["- 判定保留：β=1 の再符号化が元の`scene.bin`と一致しないrunがある（事前規則）"]
    best = {run: min(feat[run], key=lambda r: r["r_PSNR"]) for run in POPULATION}
    h5_runs = [run for run in POPULATION if best[run]["r_PSNR"] <= H5_RATIO]
    other_runs = [run for run in POPULATION
                  if best[run]["r_SSIM"] <= H5_PRIME_RATIO and best[run]["r_LPIPS"] <= H5_PRIME_RATIO]
    h5 = len(h5_runs) >= MAJORITY
    h5_prime = h5 and len(other_runs) >= MAJORITY
    lines = ["- 最良β（特徴、r_PSNR最小）：" + "、".join(
        f"{run.split('/')[2]}/{run.split('/')[3]} β={best[run]['beta']:g}（r_PSNR {best[run]['r_PSNR']:.3f}、"
        f"r_SSIM {best[run]['r_SSIM']:.3f}、r_LPIPS {best[run]['r_LPIPS']:.3f}）" for run in POPULATION),
             f"- H5（r_PSNR ≤ {H5_RATIO}が{MAJORITY}/4 run以上）：{'成立' if h5 else '不成立'}（{len(h5_runs)}/4）",
             f"- H5′（加えて r_SSIM・r_LPIPS ≤ {H5_PRIME_RATIO}が{MAJORITY}/4 run以上）："
             f"{'成立' if h5_prime else '不成立'}（{len(other_runs)}/4）"]
    if h5_prime:
        lines.append("- 事前規則による結論：**学習後のステップは全指標でRD最適より粗い** → Stage Bへ")
    elif h5:
        lines.append("- 事前規則による結論：**PSNRだけの効果（指標間のトレードオフ）**として終了")
    else:
        lines.append("- 事前規則による結論：**実bitstreamでは余地なし**として終了")
    return lines


def fmt_delta(value: tuple[float, float], digits: int) -> str:
    return f"{value[0]:+.{digits}f} ± {value[1]:.{digits}f}"


def table() -> str:
    links, data = wandb_links(), rows()
    lines = ["### Stage A 集計（`python -m gsclab.analysis.encode_steps` が自動生成）", "",
             "r_m＝同指標換算サイズ比（λ曲線より効率的なら < 1）。Δはテスト視点ごとの対応差（β=1比）の平均 ± 標準誤差。",
             "",
             "| run | 属性 | β | 全体 B | サイズ比 | ΔPSNR | ΔSSIM | ΔLPIPS | r_PSNR | r_SSIM | r_LPIPS "
             "| r（割線の傾き、参考：PSNR / SSIM / LPIPS） | 対照一致 | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in data:
        url = links.get(str(r["path"].relative_to(ROOT)), "")
        control = ("yes" if r["control_ok"] else "**no**") if r["attribute"] == "none" else ""
        lines.append(
            f"| {r['run']} | {r['attribute']} | {r['beta']:g} | {r['bytes']:,} | {r['ratio']:.4f} "
            f"| {fmt_delta(r['d_PSNR'], 4)} | {fmt_delta(r['d_SSIM'], 5)} | {fmt_delta(r['d_LPIPS'], 5)} "
            f"| {r['r_PSNR']:.3f} | {r['r_SSIM']:.3f} | {r['r_LPIPS']:.3f} "
            f"| {r['r_PSNR_secant']:.3f} / {r['r_SSIM_secant']:.3f} / {r['r_LPIPS_secant']:.3f} | {control} | {link(url)} |")
    lines += ["", *judgement(data)]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTES / "E005_encode_time_steps.md", table())
    print("updated E005 table")


if __name__ == "__main__":
    main()
