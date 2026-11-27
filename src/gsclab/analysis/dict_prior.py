"""E048 tables: E041's dictionary block (PD6) shared, frozen and unsent beside COSA's entropy model trained and sent per
scene from the pretraining's values (AD), and the same without a dictionary from E045's P6 (A), on the theme's
development scenes with two seeds (rules: docs/experiments/E048_dict_prior_adapted.md).

H48: AD vs O3, PSNR BD <= -1 % with SSIM and LPIPS BD <= 0; H48-D: AD vs A, PSNR BD <= -0.5 % with SSIM and LPIPS
BD <= 0; both on the two-seed mean curves, once AD and A have their 18 runs each. Descriptive: A vs O3, AD vs PD,
A vs P, AD vs OD, per-seed and per-scene BD-rates, and per point the streams' bytes, the anchors and the latent
channels.

    python -m gsclab.analysis.dict_prior
"""
import json

from ..paths import ROOT
from . import two_seeds
from .baselines import NOTES, replace_block
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS
from .shared_prior_ablation import STREAMS, channels, ledger

NOTE = NOTES / "E048_dict_prior_adapted.md"
SCENES = two_seeds.SCENES
TESTS = (("H48", "AD", "O3", -1.0), ("H48-D", "AD", "A", -0.5))
DESCRIPTIVE = (("A", "O3"), ("AD", "PD"), ("A", "P"), ("AD", "OD"))


def ready() -> bool:
    """The verdicts wait for both new arms' 18 runs (the pre-registered rule)."""
    return all(two_seeds.count(arm, seed) == 9 for arm in ("AD", "A") for seed in two_seeds.SEEDS)


def bd_cells(test: str, ref: str) -> list[str]:
    cells = []
    for seeds in ((0,), (1,), two_seeds.SEEDS):
        values = two_seeds.bd(test, ref, seeds=seeds)
        cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
    return cells


def verdicts() -> list[str]:
    counts = "、".join(f"{arm} seed {k}：{two_seeds.count(arm, k)}/9"
                      for arm in ("AD", "A", "O3", "PD", "P", "OD") for k in two_seeds.SEEDS)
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


def per_scene() -> list[str]:
    lines = ["シーンごとのBD-rate（2 seedの平均曲線、記述。PSNR / SSIM / LPIPS）：", "",
             "| 比較 | " + " | ".join(SCENES) + " |", "|---|" + "---|" * len(SCENES)]
    for test, ref in (("AD", "O3"), ("AD", "A"), ("A", "O3")):
        cells = []
        for s in SCENES:
            values = two_seeds.bd(test, ref, scenes=(s,))
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        lines.append(f"| {test} vs {ref} | " + " | ".join(cells) + " |")
    return lines + [""]


def per_point(seed: int) -> list[str]:
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"同じ点の比べ（seed {seed}。O3・PDは同じseedのrun）：", "",
             "| シーン | λ | O3：PSNR / MB | PD | AD | A | サイズ AD/A − 1 | ΔPSNR AD − A | "
             "streamの差 AD − A（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | "
             "anchor（O3 / AD / A） | latentの使うch（AD / A） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    arms = ("O3", "PD", "AD", "A")
    for s in SCENES:
        curves = {arm: two_seeds.points(arm, s, seed) for arm in arms}
        for j, lam in enumerate(LAMBDAS[two_seeds.DATASET]):
            p = {arm: curves[arm][j] for arm in arms}
            anchors = " / ".join(str(p[a]["anchors"]) if p[a] else "—" for a in ("O3", "AD", "A"))
            used = " / ".join(channels(ledger(two_seeds.run_dir(a, s, lam, seed))) if p[a] else "—" for a in ("AD", "A"))
            if p["AD"] and p["A"]:
                la = ledger(two_seeds.run_dir("AD", s, lam, seed))
                lb = ledger(two_seeds.run_dir("A", s, lam, seed))
                diff = " / ".join(f"{(la[k] - lb[k]) / 1000:+.1f}" for k in STREAMS)
                size = f"{100 * (p['AD']['bytes'] / p['A']['bytes'] - 1):+.2f}%"
                psnr = f"{p['AD']['PSNR'] - p['A']['PSNR']:+.3f}"
            else:
                diff, size, psnr = "—", "—", "—"
            lines.append(f"| {s} | {lam} | {cell(p['O3'])} | {cell(p['PD'])} | {cell(p['AD'])} | {cell(p['A'])} | "
                         f"{size} | {psnr} | {diff} | {anchors} | {used} |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.dict_prior` が自動生成。開発用の3シーン × 3レート × 2 seed）", "",
             *verdicts(), *per_scene(), *per_point(0), *per_point(1)]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
