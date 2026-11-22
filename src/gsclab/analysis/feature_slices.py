"""E037 tables (DCAE's entropy model in COSA: feature slices decoded in order, with and without the dictionary) on
the theme's three development scenes, beside E033's dictionary on the context (the 2 x 2 design).

Arms, seed 0: O3 from E023; OD from E033; OS (4 slices) and OSD (4 slices + dictionary) from E037. H37-S: OS vs O3,
H37-D: OSD vs OS, on the three-scene average curve (PSNR BD <= -1% and <= -0.5%; SSIM, LPIPS BD <= 0), once the
arms of the comparison have all nine runs. Descriptive: per-point size and PSNR, the streams' bytes. Rules:
docs/experiments/E037_feature_slices.md.

    python -m gsclab.analysis.feature_slices
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .dict_context import run_dir as e033_dir
from .heldout import LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E037_feature_slices.md"
DATASET = "mipnerf360"
SCENES = ("counter", "kitchen", "bonsai")
ARMS = ("O3", "OD", "OS", "OSD")
SUFFIX = {"OS": "_rotsteps_s4_seed0", "OSD": "_rotsteps_s4_d64_seed0"}
STREAMS = ("feat", "offset", "gaussian_scaling", "anchor_latent", "entropy_model")
HYPOTHESES = {"H37-S": ("OS", "O3", -1.0), "H37-D": ("OSD", "OS", -0.5)}


def run_dir(scene: str, arm: str, lam: str):
    if arm in SUFFIX:
        return OUTPUTS / "E037" / DATASET / scene / f"orbit_slices_lmb{lam}{SUFFIX[arm]}"
    if arm == "OD":
        return e033_dir(scene, "OD", lam)
    return e023_dir(DATASET, scene, arm, lam)


def curves() -> dict:
    return {(arm, s): [point(run_dir(s, arm, lam)) for lam in LAMBDAS[DATASET]] for arm in ARMS for s in SCENES}


def complete(data, arm) -> bool:
    return all(p is not None for s in SCENES for p in data[(arm, s)])


def average_curve(data, arm, scenes):
    return [{k: float(np.mean([data[(arm, s)][j][k] for s in scenes])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMBDAS[DATASET]))]


def bd(data, test, reference, scenes) -> dict:
    return {m: metric_bd(average_curve(data, reference, scenes), average_curve(data, test, scenes), m) for m in METRICS}


def table() -> str:
    data = curves()
    count = {arm: sum(p is not None for s in SCENES for p in data[(arm, s)]) for arm in ARMS}
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"### 集計（`python -m gsclab.analysis.feature_slices` が自動生成。開発用の3シーン、seed 0。"
             + "、".join(f"{a} {count[a]}/9" for a in ARMS) + "）", "",
             "| シーン | λ | O3：PSNR / MB | OD | OS | OSD | streamの差 OS − O3（特徴 / offset / Gaussのスケール / latent / 確率モデル、KB） |",
             "|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            row = [cell(data[(arm, s)][j]) for arm in ARMS]
            diff = "—"
            if data[("O3", s)][j] and data[("OS", s)][j]:
                l3 = json.loads((run_dir(s, "O3", lam) / "ledger.json").read_text())
                ls = json.loads((run_dir(s, "OS", lam) / "ledger.json").read_text())
                diff = " / ".join(f"{(ls[k] - l3[k]) / 1000:+.1f}" for k in STREAMS)
            lines.append(f"| {s} | {lam} | " + " | ".join(row) + f" | {diff} |")
    lines.append("")
    pairs = [("OD", "O3"), ("OS", "O3"), ("OSD", "O3"), ("OSD", "OS")]
    shown = [(t, r) for t, r in pairs if complete(data, t) and complete(data, r)]
    if shown:
        lines += ["| 比較（3シーンの平均曲線） | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
        for t, r in shown:
            b = bd(data, t, r, SCENES)
            lines.append(f"| {t} vs {r} | " + " | ".join(fmt(b[m]) for m in METRICS) + " |")
        lines.append("")
    for name, (test, reference, threshold) in HYPOTHESES.items():
        if not (complete(data, test) and complete(data, reference)):
            lines.append(f"- {name}（{test} vs {reference}）：両方の9 runが揃ってから（事前規則）")
            continue
        b = bd(data, test, reference, SCENES)
        ok = all(b[m] is not None for m in METRICS) and b["PSNR"] <= threshold and b["SSIM"] <= 0 and b["LPIPS"] <= 0
        lines.append(f"- {name}（{test} vs {reference}：PSNR BD ≤ {threshold:g}%、SSIM・LPIPS ≤ 0）："
                     f"{'**成立**' if ok else '**不成立**'}")
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
