"""E035 tables: Scaffold-GS 15K on the theme's development scenes with render MLPs that are not the scene's own
(rules: docs/experiments/E035_shared_render.md).

Arms: A0 the official stage (outputs/scaffold15k); A-R32 a random width-32 set, A-S32 / A-S128 the sets learnt on
8 DL3DV scenes (outputs/E035/scaffold15k_<arm>), all frozen. G35a on the three-scene mean test PSNR:
max(A-S32, A-S128) >= A0 - 0.10 dB, once all three arms have the three scenes.

    python -m gsclab.analysis.shared_render
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block, wandb_links

NOTE = NOTES / "E035_shared_render.md"
SCENES = ("counter", "kitchen", "bonsai")
ARMS = ("A0", "A-R32", "A-S32", "A-S128")
G35A_DB = -0.10


def run_dir(arm: str, scene: str):
    if arm == "A0":
        return OUTPUTS / "scaffold15k" / "mipnerf360" / scene
    return OUTPUTS / "E035" / f"scaffold15k_{arm[2:].lower()}" / "mipnerf360" / scene


def result(arm: str, scene: str) -> dict | None:
    path = run_dir(arm, scene) / "results.json"
    if not path.exists():
        return None
    (values,) = json.loads(path.read_text()).values()
    return values


def pretrain_rows() -> list[str]:
    lines = []
    for hidden in (32, 128):
        path = OUTPUTS / "E035" / "shared" / f"s{hidden}" / "results.json"
        if not path.exists():
            continue
        (values,) = json.loads(path.read_text()).values()
        scenes = " / ".join(f"{s['test_psnr']:.2f}" for s in values["per_scene"].values())
        lines.append(f"| S{hidden} | {values['PSNR']:.3f} | {scenes} | {values['train_seconds'] / 3600:.2f} |")
    if not lines:
        return []
    return ["共有学習（DL3DVの8シーン、各シーンの最後のテストPSNR）：", "",
            "| 共有MLP | 平均PSNR | シーンごとのPSNR | 学習（時間） |", "|---|---|---|---|", *lines, ""]


def table() -> str:
    links = wandb_links()
    data = {(arm, s): result(arm, s) for arm in ARMS for s in SCENES}
    lines = ["### 集計（`python -m gsclab.analysis.shared_render` が自動生成）", "", *pretrain_rows(),
             "開発用のシーンでのScaffold-GS 15K（テスト視点、8 bitに丸めた描画）：", "",
             "| シーン | 系 | PSNR | SSIM | LPIPS | anchor | A0との差（dB） | W&B |", "|---|---|---|---|---|---|---|---|"]
    for scene in SCENES:
        base = data[("A0", scene)]
        for arm in ARMS:
            r = data[(arm, scene)]
            if r is None:
                lines.append(f"| {scene} | {arm} | — | — | — | — | — | |")
                continue
            url = links.get(str(run_dir(arm, scene).relative_to(ROOT)), "")
            diff = f"{r['PSNR'] - base['PSNR']:+.3f}" if base and arm != "A0" else ""
            lines.append(f"| {scene} | {arm} | {r['PSNR']:.3f} | {r['SSIM']:.4f} | {r['LPIPS']:.4f} | {r['anchors']} | "
                         f"{diff} | {f'[run]({url})' if url else ''} |")
    complete = {arm: all(data[(arm, s)] for s in SCENES) for arm in ARMS}
    means = {arm: float(np.mean([data[(arm, s)]["PSNR"] for s in SCENES])) for arm in ARMS if complete[arm]}
    lines += ["", "3シーンの平均PSNR：" + "、".join(f"{arm} {m:.3f}" for arm, m in means.items()), ""]
    if all(complete.values()):
        best = max(means["A-S32"], means["A-S128"])
        verdict = best - means["A0"] >= G35A_DB
        lines.append(f"- G35a（max(A-S32, A-S128) ≥ A0 − 0.10 dB）：{'成立' if verdict else '不成立'}"
                     f"（{best - means['A0']:+.3f} dB）")
    else:
        lines.append("- G35a：3つの系の3シーンが揃ってから（事前規則）")
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
