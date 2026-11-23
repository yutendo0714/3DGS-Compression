"""E044 tables: the shared render MLP set learnt together with each scene's FiLM (P128F) on E035's eight DL3DV
scenes, then frozen with a FiLM per development scene (rules: docs/experiments/E044_shared_render_film_pretrain.md).

The pretraining against E035's S128 (same scenes, no FiLM); stage A (Scaffold-GS 15K) against A0, A-S128 (E035)
and A-S128F (E042); stage B (COSA float, seeds 0 and 1): H44 SBP vs O0 PSNR BD <= +1 %, H44-P SBP vs SBF PSNR BD
<= -0.5 % with SSIM and LPIPS BD <= 0, both on the two-seed mean curves (gsclab.analysis.two_seeds), once the
compared arms have their 18 runs.

    python -m gsclab.analysis.shared_render_film_pretrain
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from . import shared_render, shared_render_film, two_seeds
from .baselines import NOTES, replace_block, wandb_links
from .heldout import fmt
from .orbit_training import METRICS

NOTE = NOTES / "E044_shared_render_film_pretrain.md"
SCENES = two_seeds.SCENES
PRETRAIN = OUTPUTS / "E044" / "shared" / "p128f"
STAGE_A = ("A0", "A-S128", "A-S128F", "A-P128F")
H44_PCT, H44P_PCT = 1.0, -0.5


def pretraining() -> list[str]:
    rows = []
    for name, path in (("S128（E035）", OUTPUTS / "E035" / "shared" / "s128"), ("P128F", PRETRAIN)):
        results = path / "results.json"
        if not results.exists():
            rows.append(f"| {name} | — | — | — |")
            continue
        (values,) = json.loads(results.read_text()).values()
        scenes = " / ".join(f"{s['test_psnr']:.2f}" for s in values["per_scene"].values())
        rows.append(f"| {name} | {values['PSNR']:.3f} | {scenes} | {values['train_seconds'] / 3600:.2f} |")
    return ["共有の学習（DL3DVの8シーン、各シーンの最後のテストPSNR）：", "",
            "| 共有MLP | 平均PSNR | シーンごとのPSNR | 学習（時間） |", "|---|---|---|---|", *rows, ""]


def stage_a_dir(arm: str, scene: str):
    if arm == "A-P128F":
        return OUTPUTS / "E044" / "scaffold15k_p128f" / "mipnerf360" / scene
    if arm == "A-S128F":
        return shared_render_film.stage_a_dir(arm, scene)
    return shared_render.run_dir(arm, scene)


def stage_a() -> list[str]:
    links = wandb_links()
    data = {}
    for arm in STAGE_A:
        for s in SCENES:
            path = stage_a_dir(arm, s) / "results.json"
            data[(arm, s)] = next(iter(json.loads(path.read_text()).values())) if path.exists() else None
    lines = ["段階A：開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：", "",
             "| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | W&B |", "|---|---|---|---|---|---|---|---|"]
    for s in SCENES:
        base = data[("A0", s)]
        for arm in STAGE_A:
            r = data[(arm, s)]
            if r is None:
                lines.append(f"| {s} | {arm} | — | — | — | — | — | |")
                continue
            url = links.get(str(stage_a_dir(arm, s).relative_to(ROOT)), "")
            diff = f"{r['PSNR'] - base['PSNR']:+.3f}" if base and arm != "A0" else ""
            lines.append(f"| {s} | {arm} | {r['PSNR']:.3f} | {r['SSIM']:.4f} | {r['LPIPS']:.4f} | {r['anchors']} | {diff} | "
                         f"{f'[run]({url})' if url else ''} |")
    means = [f"{arm} {np.mean([data[(arm, s)]['PSNR'] for s in SCENES]):.3f}" for arm in STAGE_A
             if all(data[(arm, s)] for s in SCENES)]
    return lines + ["", "3シーンの平均PSNR（記述）：" + "、".join(means), ""]


def stage_b() -> list[str]:
    lines = ["段階B（COSAのfloat、2 seedの平均曲線。runの数：SBP seed 0 "
             f"{two_seeds.count('SBP', 0)}/9・seed 1 {two_seeds.count('SBP', 1)}/9、O0 seed 1 {two_seeds.count('O0', 1)}/9、"
             f"SBF seed 0 {two_seeds.count('SBF', 0)}/9・seed 1 {two_seeds.count('SBF', 1)}/9）：", "",
             "| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |", "|---|---|---|---|---|"]
    for name, ref, threshold, quality in (("H44", "O0", H44_PCT, False), ("H44-P", "SBF", H44P_PCT, True)):
        cells = []
        for seeds in ((0,), (1,), two_seeds.SEEDS):
            values = two_seeds.bd("SBP", ref, seeds=seeds)
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        both = two_seeds.bd("SBP", ref)
        verdict = ("**成立**" if two_seeds.holds(both, threshold, quality) else "**不成立**") if both else "揃ってから"
        rule = f"PSNR BD ≤ {threshold:+g}%" + ("、SSIM・LPIPS ≤ 0" if quality else "")
        lines.append(f"| {name}：SBP vs {ref}（{rule}） | {cells[0]} | {cells[1]} | {cells[2]} | {verdict} |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.shared_render_film_pretrain` が自動生成）", "",
             *pretraining(), *stage_a(), *stage_b()]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
