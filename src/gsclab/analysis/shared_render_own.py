"""E072 tables: the scene's own opacity MLP (official, trained and sent) with the shared set S128 (E035, frozen)
and the scene's FiLM for the covariance and colour MLPs (rules: docs/experiments/E072_shared_render_own_opacity.md).

Stage A (Scaffold-GS 15K) against A0 and A-S128F (E042); stage B (COSA float, seeds 0 and 1) on the two-seed mean
curves (gsclab.analysis.two_seeds):
- H72-M: SBO vs SBF, PSNR BD <= -10 % and the paired comparison noise-aware (mean > 2 SE, every drop-one mean > 0);
- H72: SBO vs O0, PSNR BD <= +1 % and the paired comparison not visibly worse (mean + 2 SE >= 0);
each once both compared arms have their 18 runs (O0's and SBF's seed 1 are E043 part b's).

    python -m gsclab.analysis.shared_render_own
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from . import shared_render_film, two_seeds
from .baselines import NOTES, replace_block, wandb_links
from .heldout import fmt
from .orbit_training import METRICS

NOTE = NOTES / "E072_shared_render_own_opacity.md"
SCENES = two_seeds.SCENES
STAGE_A = ("A0", "A-S128F", "A-S128FO")
H72M_PCT, H72_PCT = -10.0, 1.0


def stage_a_dir(arm: str, scene: str):
    if arm == "A-S128FO":
        return OUTPUTS / "E072" / "scaffold15k_s128fo" / "mipnerf360" / scene
    return shared_render_film.stage_a_dir(arm, scene)


def film_cell(scene: str) -> str:
    path = stage_a_dir("A-S128FO", scene) / "point_cloud" / "iteration_15000" / "shared_mlp.json"
    if not path.exists():
        return ""
    stats = json.loads(path.read_text()).get("film_stats", {})
    return " / ".join(f"{s['gamma_rms']:.2f}, {s['beta_rms']:.2f}" for s in stats.values())


def stage_a() -> list[str]:
    links = wandb_links()
    data = {}
    for arm in STAGE_A:
        for s in SCENES:
            path = stage_a_dir(arm, s) / "results.json"
            data[(arm, s)] = next(iter(json.loads(path.read_text()).values())) if path.exists() else None
    lines = ["段階A：開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：", "",
             "| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | FiLMのRMS（γ − 1, β：共分散 / 色） | W&B |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in SCENES:
        base = data[("A0", s)]
        for arm in STAGE_A:
            r = data[(arm, s)]
            if r is None:
                lines.append(f"| {s} | {arm} | — | — | — | — | — | | |")
                continue
            url = links.get(str(stage_a_dir(arm, s).relative_to(ROOT)), "")
            diff = f"{r['PSNR'] - base['PSNR']:+.3f}" if base and arm != "A0" else ""
            film = film_cell(s) if arm == "A-S128FO" else ""
            lines.append(f"| {s} | {arm} | {r['PSNR']:.3f} | {r['SSIM']:.4f} | {r['LPIPS']:.4f} | {r['anchors']} | {diff} | "
                         f"{film} | {f'[run]({url})' if url else ''} |")
    means = [f"{arm} {np.mean([data[(arm, s)]['PSNR'] for s in SCENES]):.3f}" for arm in STAGE_A
             if all(data[(arm, s)] for s in SCENES)]
    return lines + ["", "3シーンの平均PSNR（記述）：" + "、".join(means), ""]


def paired_cell(summary: dict | None) -> str:
    if not summary:
        return "—"
    return (f"{summary['mean']:+.3f} ± {summary['se']:.3f} dB（{summary['positive']}/{summary['n']}が正、"
            f"1組を抜いた最小 {summary['drop_one_min']:+.3f}）")


def verdicts() -> dict:
    """{name: (BD dict, BD-PSNR, paired summary, holds)} on the two-seed curves, holds None while runs are missing."""
    out = {}
    for name, ref in (("H72-M", "SBF"), ("H72", "O0")):
        bd = two_seeds.bd("SBO", ref)
        pair = two_seeds.paired("SBO", ref)
        bdp = two_seeds.bd_psnr("SBO", ref)
        if bd is None or pair is None or bd["PSNR"] is None:
            out[name] = (bd, bdp, pair, None)
            continue
        if name == "H72-M":
            ok = bd["PSNR"] <= H72M_PCT and two_seeds.noise_aware(pair)
        else:
            ok = bd["PSNR"] <= H72_PCT and pair["mean"] + 2 * pair["se"] >= 0
        out[name] = (bd, bdp, pair, ok)
    return out


def stage_b() -> list[str]:
    counts = (f"SBO seed 0 {two_seeds.count('SBO', 0)}/9・seed 1 {two_seeds.count('SBO', 1)}/9、"
              f"SBF seed 0 {two_seeds.count('SBF', 0)}/9・seed 1 {two_seeds.count('SBF', 1)}/9、"
              f"O0 seed 0 {two_seeds.count('O0', 0)}/9・seed 1 {two_seeds.count('O0', 1)}/9")
    lines = [f"段階B（COSAのfloat。runの数：{counts}）：", "",
             "| 比較 | seed 0のBD：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | BD-PSNR（2 seed） | 対の比べ（18組） | 判定 |",
             "|---|---|---|---|---|---|---|"]
    rules = {"H72-M": f"PSNR BD ≤ {H72M_PCT:+g}%、対の比べが平均 > 2 SEかつ1組を抜いても > 0",
             "H72": f"PSNR BD ≤ {H72_PCT:+g}%、対の比べが平均 + 2 SE ≥ 0"}
    for name, (bd, bdp, pair, ok) in verdicts().items():
        ref = "SBF" if name == "H72-M" else "O0"
        cells = []
        for seeds in ((0,), (1,)):
            values = two_seeds.bd("SBO", ref, seeds=seeds)
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        both = " / ".join(fmt(bd[m]) for m in METRICS) if bd else "—"
        verdict = "揃ってから" if ok is None else ("**成立**" if ok else "**不成立**")
        lines.append(f"| {name}：SBO vs {ref}（{rules[name]}） | {cells[0]} | {cells[1]} | {both} | "
                     f"{'—' if bdp is None else f'{bdp:+.3f} dB'} | {paired_cell(pair)} | {verdict} |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.shared_render_own` が自動生成）", "", *stage_a(), *stage_b()]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
