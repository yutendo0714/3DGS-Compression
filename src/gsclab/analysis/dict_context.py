"""E033 tables (dictionary context, form 1, on Orbit-T) on the theme's three development scenes.

Arms, seed 0: O3 from E023; OD = O3 + DCAE's dictionary cross-attention in the fused context (gsclab.models.cosa_orbit_dict,
N = 64, d = 16) from E033. H33 on the three-scene average curve: OD vs O3, PSNR BD <= -1%, SSIM and LPIPS BD <= 0, once all
nine OD runs exist. Descriptive: per-scene BD, per-point size and PSNR, the streams' bytes, the four latent channels'
bytes and the dictionary's use (dict_usage.json of gsclab.probes.dict_usage). Rules: docs/experiments/E033_dict_context.md.

    python -m gsclab.analysis.dict_context
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .heldout import LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E033_dict_context.md"
DATASET = "mipnerf360"
SCENES = ("counter", "kitchen", "bonsai")
ARMS = ("O3", "OD")
H33_PCT = -1.0
SUFFIX = "_rotsteps_d64_seed0"
STREAMS = ("feat", "offset", "gaussian_scaling", "anchor_latent", "entropy_model")


def run_dir(scene: str, arm: str, lam: str):
    if arm == "OD":
        return OUTPUTS / "E033" / DATASET / scene / f"orbit_dict_lmb{lam}{SUFFIX}"
    return e023_dir(DATASET, scene, arm, lam)


def curves() -> dict:
    return {(arm, s): [point(run_dir(s, arm, lam)) for lam in LAMBDAS[DATASET]] for arm in ARMS for s in SCENES}


def average_curve(data, arm, scenes):
    return [{k: float(np.mean([data[(arm, s)][j][k] for s in scenes])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMBDAS[DATASET]))]


def bd(data, scenes) -> dict:
    return {m: metric_bd(average_curve(data, "O3", scenes), average_curve(data, "OD", scenes), m) for m in METRICS}


COLLAPSED_B = 1000          # a latent channel coded in under 1 KB carries (almost) nothing


def latent_channels(run) -> list[int]:
    """Bytes of the anchor latent's channels (ledger streams anchor_latent_0, _1, ...)."""
    ledger = json.loads((run / "ledger.json").read_text())
    return [ledger[k] for k in sorted((k for k in ledger if k.startswith("anchor_latent_")), key=lambda k: int(k.rsplit("_", 1)[1]))]


def latent_table(data) -> list[str]:
    """Descriptive: per point, the latent channels' KB of O3 and OD, how many are collapsed, the feature stream's
    difference and the dictionary's use."""
    lines = ["latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満）：", "",
             "| シーン | λ | O3のlatent（KB、ch 0〜3） | ODのlatent | 潰れたch O3 → OD | 特徴の差（KB） | 辞書：実質の項目 / 最上位の割合 / 文脈のRMS比 |",
             "|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            if not (data[("O3", s)][j] and data[("OD", s)][j]):
                continue
            c3, cd = (latent_channels(run_dir(s, arm, lam)) for arm in ARMS)
            kb = lambda c: " · ".join(f"{b / 1000:.1f}" if b >= COLLAPSED_B else f"{b / 1000:.2f}" for b in c)
            collapsed = lambda c: sum(b < COLLAPSED_B for b in c)
            usage = run_dir(s, "OD", lam) / "dict_usage.json"
            if usage.exists():
                u = json.loads(usage.read_text())
                use = f"{u['effective_entries']:.1f} / {u['top_share']['1']:.2f} / {u['contribution_rms_ratio']:.2f}"
            else:
                use = "—"
            feat = (data[("OD", s)][j]["feat"] - data[("O3", s)][j]["feat"]) / 1000
            lines.append(f"| {s} | {lam} | {kb(c3)} | {kb(cd)} | {collapsed(c3)} → {collapsed(cd)} | {feat:+.1f} | {use} |")
    return lines + [""]


def table() -> str:
    data = curves()
    done = sum(p is not None for s in SCENES for p in data[("OD", s)])
    lines = [f"### 集計（`python -m gsclab.analysis.dict_context` が自動生成。開発用の3シーン、seed 0。OD {done}/9 run）", "",
             "| シーン | λ | O3：PSNR / SSIM / LPIPS / MB | OD：PSNR / SSIM / LPIPS / MB | サイズ OD/O3 − 1 | ΔPSNR dB | streamの差（特徴 / offset / Gaussのスケール / latent / 確率モデル、KB） |",
             "|---|---|---|---|---|---|---|"]
    cell = lambda p: f"{p['PSNR']:.3f} / {p['SSIM']:.4f} / {p['LPIPS']:.4f} / {p['bytes'] / 1e6:.3f}" if p else "—"
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            o3, od = data[("O3", s)][j], data[("OD", s)][j]
            if o3 and od:
                l3 = json.loads((run_dir(s, "O3", lam) / "ledger.json").read_text())
                ld = json.loads((run_dir(s, "OD", lam) / "ledger.json").read_text())
                diff = " / ".join(f"{(ld[k] - l3[k]) / 1000:+.1f}" for k in STREAMS)
                lines.append(f"| {s} | {lam} | {cell(o3)} | {cell(od)} | {100 * (od['bytes'] / o3['bytes'] - 1):+.2f}% "
                             f"| {od['PSNR'] - o3['PSNR']:+.3f} | {diff} |")
            else:
                lines.append(f"| {s} | {lam} | {cell(o3)} | {cell(od)} | — | — | — |")
    lines += ["", *latent_table(data)]
    if done < 9:
        return "\n".join(lines + ["- H33：ODの9 runが揃ってから（事前規則）", ""]) + "\n"
    main_bd = bd(data, SCENES)
    ok = all(main_bd[m] is not None for m in METRICS) and main_bd["PSNR"] <= H33_PCT and main_bd["SSIM"] <= 0 and main_bd["LPIPS"] <= 0
    lines += ["| 比較（3シーンの平均曲線） | PSNR | SSIM | LPIPS |", "|---|---|---|---|",
              "| OD vs O3 | " + " | ".join(fmt(main_bd[m]) for m in METRICS) + " |", "",
              f"- H33（OD vs O3：PSNR BD ≤ {H33_PCT:g}%、SSIM・LPIPS ≤ 0）：{'**成立**' if ok else '**不成立**'}", "",
              "シーンごとのBD-rate（記述）：", "", "| シーン | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    for s in SCENES:
        per = bd(data, [s])
        lines.append(f"| {s} | " + " | ".join(fmt(per[m]) for m in METRICS) + " |")
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
