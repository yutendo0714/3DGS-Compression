"""E042 tables: the shared render MLP set S128 (E035, frozen) with a per-scene FiLM, on the theme's development
scenes (rules: docs/experiments/E042_shared_render_film.md).

Stage A (Scaffold-GS 15K): A0 the official stage, A-S128 (E035), A-S128F (S128 + FiLM). G42a on the three-scene
mean test PSNR: A-S128F >= A0 - 0.10 dB, once its three scenes exist; the verdict is also written to
outputs/E042/G42a.json for the queue (stage B runs only when it holds).
Stage B (codec, only after G42a): SBF (COSA float, S128 + the scene's FiLM, the FiLM sent) vs O0 (E023), three
rates. H42 on the three-scene average curve: PSNR BD <= +1%, once all nine SBF runs exist.

    python -m gsclab.analysis.shared_render_film
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from . import shared_render
from .baselines import NOTES, replace_block, wandb_links
from .heldout import LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E042_shared_render_film.md"
SCENES = shared_render.SCENES
STAGE_A = ("A0", "A-S128", "A-S128F")
G42A_DB = -0.10
H42_PCT = 1.0
DATASET = "mipnerf360"
SUFFIX = "_s128f_seed0"
VERDICT = OUTPUTS / "E042" / "G42a.json"
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "entropy_model", "render_mlp")


def stage_a_dir(arm: str, scene: str):
    if arm == "A-S128F":
        return OUTPUTS / "E042" / "scaffold15k_s128f" / DATASET / scene
    return shared_render.run_dir(arm, scene)


def stage_a_result(arm: str, scene: str) -> dict | None:
    path = stage_a_dir(arm, scene) / "results.json"
    if not path.exists():
        return None
    (values,) = json.loads(path.read_text()).values()
    return values


def film_stats(scene: str) -> str:
    path = stage_a_dir("A-S128F", scene) / "point_cloud" / "iteration_15000" / "shared_mlp.json"
    if not path.exists():
        return ""
    stats = json.loads(path.read_text()).get("film_stats", {})
    return " / ".join(f"{s['gamma_rms']:.2f}, {s['beta_rms']:.2f}" for s in stats.values())


def stage_a() -> tuple[list[str], bool | None]:
    links = wandb_links()
    data = {(arm, s): stage_a_result(arm, s) for arm in STAGE_A for s in SCENES}
    lines = ["段階A：開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：", "",
             "| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | FiLMのRMS（γ − 1, β：opacity / 共分散 / 色） | W&B |",
             "|---|---|---|---|---|---|---|---|---|"]
    for scene in SCENES:
        base = data[("A0", scene)]
        for arm in STAGE_A:
            r = data[(arm, scene)]
            if r is None:
                lines.append(f"| {scene} | {arm} | — | — | — | — | — | | |")
                continue
            url = links.get(str(stage_a_dir(arm, scene).relative_to(ROOT)), "")
            diff = f"{r['PSNR'] - base['PSNR']:+.3f}" if base and arm != "A0" else ""
            film = film_stats(scene) if arm == "A-S128F" else ""
            lines.append(f"| {scene} | {arm} | {r['PSNR']:.3f} | {r['SSIM']:.4f} | {r['LPIPS']:.4f} | {r['anchors']} | "
                         f"{diff} | {film} | {f'[run]({url})' if url else ''} |")
    complete = {arm: all(data[(arm, s)] for s in SCENES) for arm in STAGE_A}
    means = {arm: {m: float(np.mean([data[(arm, s)][m] for s in SCENES])) for m in ("PSNR", "SSIM", "LPIPS", "anchors")}
             for arm in STAGE_A if complete[arm]}
    lines += ["", "3シーンの平均（PSNR / SSIM / LPIPS / anchor）：" + "、".join(
        f"{arm} {v['PSNR']:.3f} / {v['SSIM']:.4f} / {v['LPIPS']:.4f} / {v['anchors']:.0f}" for arm, v in means.items()), ""]
    if not all(complete.values()):
        return lines + ["- G42a：A-S128Fの3シーンが揃ってから（事前規則）", ""], None
    gap = means["A-S128F"]["PSNR"] - means["A0"]["PSNR"]
    passed = gap >= G42A_DB
    lines += [f"- G42a（A-S128F ≥ A0 − 0.10 dB）：{'**成立**' if passed else '**不成立**'}（{gap:+.3f} dB）", ""]
    return lines, passed


def stage_b_dir(scene: str, arm: str, lam: str):
    if arm == "SBF":
        return OUTPUTS / "E042" / DATASET / scene / f"shared_film_lmb{lam}{SUFFIX}"
    return e023_dir(DATASET, scene, arm, lam)


def stage_b() -> list[str]:
    arms = ("O0", "SBF")
    data = {(arm, s): [point(stage_b_dir(s, arm, lam)) for lam in LAMBDAS[DATASET]] for arm in arms for s in SCENES}
    done = sum(p is not None for s in SCENES for p in data[("SBF", s)])
    if done == 0:
        return ["段階B：runがまだない（G42aが成立したときだけ回す）", ""]
    cell = lambda p: f"{p['PSNR']:.3f} / {p['SSIM']:.4f} / {p['LPIPS']:.4f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"段階B：COSAのfloat（SBF {done}/9 run、seed 0）：", "",
             "| シーン | λ | O0：PSNR / SSIM / LPIPS / MB | SBF：PSNR / SSIM / LPIPS / MB | サイズ SBF/O0 − 1 | ΔPSNR dB | "
             "streamの差（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル / 描画MLP、KB） |",
             "|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            o0, sbf = data[("O0", s)][j], data[("SBF", s)][j]
            if o0 and sbf:
                l0 = json.loads((stage_b_dir(s, "O0", lam) / "ledger.json").read_text())
                lb = json.loads((stage_b_dir(s, "SBF", lam) / "ledger.json").read_text())
                diff = " / ".join(f"{(lb[k] - l0[k]) / 1000:+.1f}" for k in STREAMS)
                lines.append(f"| {s} | {lam} | {cell(o0)} | {cell(sbf)} | {100 * (sbf['bytes'] / o0['bytes'] - 1):+.2f}% "
                             f"| {sbf['PSNR'] - o0['PSNR']:+.3f} | {diff} |")
            else:
                lines.append(f"| {s} | {lam} | {cell(o0)} | {cell(sbf)} | — | — | — |")
    if done < 9:
        return lines + ["", "- H42：SBFの9 runが揃ってから（事前規則）", ""]

    def average(arm, scenes):
        return [{k: float(np.mean([data[(arm, s)][j][k] for s in scenes])) for k in ("bytes", *METRICS)}
                for j in range(len(LAMBDAS[DATASET]))]

    main_bd = {m: metric_bd(average("O0", SCENES), average("SBF", SCENES), m) for m in METRICS}
    ok = main_bd["PSNR"] is not None and main_bd["PSNR"] <= H42_PCT
    lines += ["", "| 比較（3シーンの平均曲線） | PSNR | SSIM | LPIPS |", "|---|---|---|---|",
              "| SBF vs O0 | " + " | ".join(fmt(main_bd[m]) for m in METRICS) + " |", "",
              f"- H42（SBF vs O0：PSNR BD ≤ +{H42_PCT:g}%）：{'**成立**' if ok else '**不成立**'}", "",
              "シーンごとのBD-rate（記述）：", "", "| シーン | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    for s in SCENES:
        per = {m: metric_bd(average("O0", [s]), average("SBF", [s]), m) for m in METRICS}
        lines.append(f"| {s} | " + " | ".join(fmt(per[m]) for m in METRICS) + " |")
    return lines + [""]


def table() -> tuple[str, bool | None]:
    a_lines, passed = stage_a()
    lines = ["### 集計（`python -m gsclab.analysis.shared_render_film` が自動生成）", "", *a_lines, *stage_b()]
    return "\n".join(lines) + "\n", passed


def main():
    text, passed = table()
    replace_block(NOTE, text)
    if passed is not None:
        VERDICT.parent.mkdir(parents=True, exist_ok=True)
        VERDICT.write_text(json.dumps({"G42a": passed}) + "\n")
    print(f"updated {NOTE.relative_to(ROOT)}" + ("" if passed is None else f" (G42a {'holds' if passed else 'fails'})"))


if __name__ == "__main__":
    main()
