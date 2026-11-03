"""Other codecs' published rate-distortion points against COSA-GS's published curves.

For every point in configs/reference/literature_rd_points.json: the size relative to COSA
at the same PSNR, SSIM and LPIPS (COSA's dataset-average curve for that setting, Pareto
points only, log-size interpolated with PCHIP; outside COSA's range → none), and per method
the BD-rate against COSA where two or more points overlap. All values are as published by
their sources, not reproduced here. Rewrites the results block of the survey note.

    python -m gsclab.analysis.literature
"""
import json
import math
from collections import defaultdict

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..paths import CONFIGS, ROOT
from .baselines import replace_block
from .rd import bd_rate

NOTE = ROOT / "docs" / "literature" / "2026-11-03_survey.md"
METRICS = ("psnr", "ssim", "lpips")
DATASETS = ("mipnerf360", "tandt", "deep_blending")


def cosa_curves(setting: str = "float_30k") -> dict[str, list[dict]]:
    """Dataset averages per λ of COSA-GS's scene-wise appendix tables."""
    rows = json.loads((CONFIGS / "reference" / "cosa_paper_results.json").read_text())["rows"]
    groups = defaultdict(list)
    for r in rows:
        if r["setting"] == setting:
            groups[(r["dataset"], r["lambda"])].append(r)
    curves = defaultdict(list)
    for (dataset, lam), members in sorted(groups.items()):
        curves[dataset].append({"lambda": lam, **{k: float(np.mean([m[k] for m in members])) for k in (*METRICS, "size_mib")}})
    return curves


def better(metric: str, a: float, b: float) -> bool:
    return a < b if metric == "lpips" else a > b


def pareto(curve: list[dict], metric: str) -> list[dict]:
    """Points not dominated by another point that is both better in `metric` and smaller."""
    return [p for p in curve if not any(better(metric, q[metric], p[metric]) and q["size_mib"] < p["size_mib"]
                                        for q in curve if q is not p)]


def size_at(curve: list[dict], metric: str, value: float) -> float | None:
    """COSA's size at `value` of `metric`, on the Pareto points of its curve; None outside the range."""
    x, y = map(np.array, zip(*sorted((p[metric], math.log(p["size_mib"])) for p in pareto(curve, metric))))
    if len(x) < 2 or not x[0] <= value <= x[-1]:
        return None
    return float(math.exp(PchipInterpolator(x, y)(value)))


def table(setting: str = "float_30k") -> str:
    curves = cosa_curves(setting)
    points = json.loads((CONFIGS / "reference" / "literature_rd_points.json").read_text())["points"]
    lines = [f"### 文献の公表値とCOSA-GS（{setting}、論文の公表値）の比較（`python -m gsclab.analysis.literature` が自動生成）", "",
             "比＝その手法のサイズ ÷ 同じ指標値でのCOSAのサイズ（1未満ならCOSAより小さい）。どれも各論文・リーダーボードの公表値（データセット平均）で、本環境では再現していない。", ""]
    for dataset in DATASETS:
        curve = curves[dataset]
        lines += [f"**{dataset}**（COSAの5点：" + "、".join(f"λ={p['lambda']} {p['psnr']:.2f} dB / {p['size_mib']:.2f} MiB" for p in curve) + "）", "",
                  "| 手法 | 設定 | PSNR | SSIM | LPIPS | MiB | 比（同PSNR） | 比（同SSIM） | 比（同LPIPS） |", "|---|---|---|---|---|---|---|---|---|"]
        by_method = defaultdict(list)
        for p in sorted((p for p in points if p["dataset"] == dataset), key=lambda p: (p["method"], p["size_mib"])):
            by_method[p["method"]].append(p)
            ratio = [size_at(curve, m, p[m]) for m in METRICS]
            cells = ["—" if s is None else f"{p['size_mib'] / s:.2f}" for s in ratio]
            lines.append(f"| {p['method']} | {p['variant']} | {p['psnr']:.2f} | {p['ssim']:.3f} | {p['lpips']:.3f} | {p['size_mib']:.2f} | " + " | ".join(cells) + " |")
        lines += ["", "BD-rate（PSNR、PCHIP、共通区間。負ならその手法がCOSAより小さい）：" + "、".join(
            f"{method} {bd:+.1f}%" for method, members in by_method.items()
            if len(members) >= 2 and (bd := bd_rate([q["size_mib"] for q in pareto(curve, "psnr")], [q["psnr"] for q in pareto(curve, "psnr")],
                                                    [m["size_mib"] for m in members], [m["psnr"] for m in members])) is not None) or "—", ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
