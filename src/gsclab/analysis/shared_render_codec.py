"""E038 tables (form 3 stage B): COSA float with the shared render MLP frozen and not sent (SB) against the official
float (O0, E023) on the theme's development scenes. H38: SB vs O0 on the three-scene average curve, PSNR BD <= +1 %
(non-inferiority), once all nine SB runs exist. Rules: docs/experiments/E038_shared_render_codec.md.

    python -m gsclab.analysis.shared_render_codec
"""
import json

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .feature_slices import average_curve
from .heldout import LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E038_shared_render_codec.md"
DATASET = "mipnerf360"
SCENES = ("counter", "kitchen", "bonsai")
H38_PCT = 1.0
STREAMS = ("feat", "offset", "gaussian_scaling", "anchor_latent", "render_mlp")


def shared_set() -> str | None:
    found = sorted({p.name.split("_")[2] for p in (OUTPUTS / "E038" / DATASET).glob("*/shared_lmb*")})
    return found[0] if len(found) == 1 else None


def run_dir(scene: str, arm: str, lam: str):
    if arm == "SB":
        return OUTPUTS / "E038" / DATASET / scene / f"shared_lmb{lam}_{shared_set()}_seed0"
    return e023_dir(DATASET, scene, "O0", lam)


def table() -> str:
    if shared_set() is None:
        return "（runがまだない）\n"
    data = {(arm, s): [point(run_dir(s, arm, lam)) for lam in LAMBDAS[DATASET]] for arm in ("O0", "SB") for s in SCENES}
    done = sum(p is not None for s in SCENES for p in data[("SB", s)])
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"### 集計（`python -m gsclab.analysis.shared_render_codec` が自動生成。共有のMLP {shared_set()}、SB {done}/9 run）",
             "", "| シーン | λ | O0：PSNR / MB | SB：PSNR / MB | サイズ SB/O0 − 1 | ΔPSNR dB | streamの差 SB − O0（特徴 / offset / Gaussのスケール / latent / 描画MLP、KB） |",
             "|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            a, b = data[("O0", s)][j], data[("SB", s)][j]
            if a and b:
                la = json.loads((run_dir(s, "O0", lam) / "ledger.json").read_text())
                lb = json.loads((run_dir(s, "SB", lam) / "ledger.json").read_text())
                diff = " / ".join(f"{(lb[k] - la[k]) / 1000:+.1f}" for k in STREAMS)
                lines.append(f"| {s} | {lam} | {cell(a)} | {cell(b)} | {100 * (b['bytes'] / a['bytes'] - 1):+.2f}% | "
                             f"{b['PSNR'] - a['PSNR']:+.3f} | {diff} |")
            else:
                lines.append(f"| {s} | {lam} | {cell(a)} | {cell(b)} | — | — | — |")
    lines.append("")
    if done < 9:
        return "\n".join(lines + ["- H38：SBの9 runが揃ってから（事前規則）", ""]) + "\n"
    b = {m: metric_bd(average_curve(data, "O0", SCENES), average_curve(data, "SB", SCENES), m) for m in METRICS}
    ok = b["PSNR"] is not None and b["PSNR"] <= H38_PCT
    lines += ["| 比較（3シーンの平均曲線） | PSNR | SSIM | LPIPS |", "|---|---|---|---|",
              "| SB vs O0 | " + " | ".join(fmt(b[m]) for m in METRICS) + " |"]
    for s in SCENES:
        per = {m: metric_bd(average_curve(data, "O0", [s]), average_curve(data, "SB", [s]), m) for m in METRICS}
        lines.append(f"| {s} | " + " | ".join(fmt(per[m]) for m in METRICS) + " |")
    lines += ["", f"- H38（SB vs O0：PSNR BD ≤ +{H38_PCT:g}%）：{'**成立**' if ok else '**不成立**'}", ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
