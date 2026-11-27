"""E049 tables: E047's geometric dictionary with the query centred and scaled over the scene's anchors and matched by
cosine (GDN, the block learnt on six DL3DV scenes as GDN6, frozen and unsent), on the theme's development scenes with
two seeds (rules: docs/experiments/E049_geo_dict_norm.md).

H49: GDN vs O3, PSNR BD <= -1 % with SSIM and LPIPS BD <= 0; H49-D: GDN vs GM (E047), PSNR BD <= -0.5 % with SSIM and
LPIPS BD <= 0; both on the two-seed mean curves, once GDN and GM have their 18 runs each. Descriptive: GDN vs GD (the
collapsed dictionary), per-seed and per-scene BD-rates, the dictionary's use in the pretraining's scenes and the runs.

    python -m gsclab.analysis.geo_dict_norm
"""
import json

from ..paths import OUTPUTS, ROOT
from . import dictionary_use, two_seeds
from .baselines import NOTES, replace_block
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS

NOTE = NOTES / "E049_geo_dict_norm.md"
SCENES = two_seeds.SCENES
TESTS = (("H49", "GDN", "O3", -1.0), ("H49-D", "GDN", "GM", -0.5))
DESCRIPTIVE = (("GDN", "GD"), ("GM", "O3"))
PRETRAIN = {"GD6（E047）": OUTPUTS / "E047" / "pretrain" / "gd6", "GDN6": OUTPUTS / "E049" / "pretrain" / "gdn6"}


def ready() -> bool:
    """The verdicts wait for GDN's and GM's 18 runs (the pre-registered rule)."""
    return all(two_seeds.count(arm, seed) == 9 for arm in ("GDN", "GM") for seed in two_seeds.SEEDS)


def bd_cells(test: str, ref: str) -> list[str]:
    cells = []
    for seeds in ((0,), (1,), two_seeds.SEEDS):
        values = two_seeds.bd(test, ref, seeds=seeds)
        cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
    return cells


def verdicts() -> list[str]:
    counts = "、".join(f"{arm} seed {k}：{two_seeds.count(arm, k)}/9" for arm in ("GDN", "GM", "GD", "O3") for k in two_seeds.SEEDS)
    lines = [f"BD-rate（runの数：{counts}）：", "",
             "| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |", "|---|---|---|---|---|"]
    for name, test, ref, threshold in TESTS:
        cells = bd_cells(test, ref)
        verdict = "揃ってから"
        if ready():
            verdict = "**成立**" if two_seeds.holds(two_seeds.bd(test, ref), threshold, True) else "**不成立**"
        lines.append(f"| {name}：{test} vs {ref}（PSNR BD ≤ {threshold:+g}%、SSIM・LPIPS ≤ 0） | "
                     f"{cells[0]} | {cells[1]} | {cells[2]} | {verdict} |")
    for test, ref in DESCRIPTIVE:
        cells = bd_cells(test, ref)
        lines.append(f"| 記述：{test} vs {ref} | {cells[0]} | {cells[1]} | {cells[2]} |  |")
    return lines + [""]


def pretraining() -> list[str]:
    lines = ["共有の部品を学ぶ段（DL3DVの6シーン。各シーンは、共有の部品を送らずに符号化した。記述）：", "",
             "| 学習 | シーン | λ | PSNR / SSIM / LPIPS | MB | 辞書：実質の項目 / 最上位の割合 / 項のRMS比 |",
             "|---|---|---|---|---|---|"]
    for name, path in PRETRAIN.items():
        results = path / "results.json"
        if not results.exists():
            lines.append(f"| {name} | — | — | — | — | — |")
            continue
        (summary,) = json.loads(results.read_text()).values()
        for scene, r in summary["per_scene"].items():
            lines.append(f"| {name} | {scene[:8]} | {r['lambda_rate']:g} | {r['PSNR']:.3f} / {r['SSIM']:.4f} / "
                         f"{r['LPIPS']:.4f} | {r['actual_total_MB']:.3f} | {dictionary_use.cell(path / 'scenes' / scene[:16])} |")
    return lines + [""]


def per_point(seed: int) -> list[str]:
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"同じ点の比べ（seed {seed}）：", "",
             "| シーン | λ | O3：PSNR / MB | GM | GD | GDN | サイズ GDN/GM − 1 | ΔPSNR GDN − GM | GDNの辞書：実質の項目 / 最上位の割合 / 項のRMS比 |",
             "|---|---|---|---|---|---|---|---|---|"]
    arms = ("O3", "GM", "GD", "GDN")
    for s in SCENES:
        curves = {arm: two_seeds.points(arm, s, seed) for arm in arms}
        for j, lam in enumerate(LAMBDAS[two_seeds.DATASET]):
            p = {arm: curves[arm][j] for arm in arms}
            if p["GDN"] and p["GM"]:
                size = f"{100 * (p['GDN']['bytes'] / p['GM']['bytes'] - 1):+.2f}%"
                psnr = f"{p['GDN']['PSNR'] - p['GM']['PSNR']:+.3f}"
            else:
                size = psnr = "—"
            usage = dictionary_use.cell(two_seeds.run_dir("GDN", s, lam, seed)) if p["GDN"] else "—"
            lines.append(f"| {s} | {lam} | {cell(p['O3'])} | {cell(p['GM'])} | {cell(p['GD'])} | {cell(p['GDN'])} | "
                         f"{size} | {psnr} | {usage} |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.geo_dict_norm` が自動生成。開発用の3シーン × 3レート × 2 seed）", "",
             *verdicts(), *pretraining(), *per_point(0), *per_point(1)]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
