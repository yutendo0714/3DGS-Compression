"""E047 tables: the decoded anchors' neighbourhood as the context's common-space query, with an external dictionary of
typical local structures (gsclab.models.cosa_orbit_geo on Orbit-T), on the theme's development scenes with two seeds
(rules: docs/experiments/E047_geo_context.md).

Arms (both seeds in E047; O3's seed 0 is E023's, its seed 1 E039's): G (the scene's own geometric encoder and
projection, sent), GM (the geometric encoder learnt on six DL3DV scenes, kept and not sent; the scene's projection),
GD (the encoder and the dictionary learnt on the six scenes, kept and not sent; the scene's projection).
Hypotheses on the two-seed mean curves, once both arms of a comparison have their 18 runs:
- H47:   GD vs O3, PSNR BD <= -1 % with SSIM and LPIPS BD <= 0;
- H47-D: GD vs GM, PSNR BD <= -0.5 % with SSIM and LPIPS BD <= 0;
- H47-G: G vs O3, PSNR BD <= -1 % with SSIM and LPIPS BD <= 0.
Descriptive: GM vs G, GM vs O3, per-seed and per-scene BD-rates, the pretraining's own scenes, the streams' bytes,
the latent channels and the dictionary's use (dict_usage.json of gsclab.probes.dict_usage; for GD's runs also their
overlap with the GD6 pretraining scenes' use).

    python -m gsclab.analysis.geo_context
"""
import json

from ..paths import OUTPUTS, ROOT
from . import dictionary_use, latent_use, two_seeds
from .baselines import NOTES, link, replace_block, wandb_links
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS

NOTE = NOTES / "E047_geo_context.md"
SCENES = two_seeds.SCENES
ARMS = ("O3", "G", "GM", "GD")
# name -> (test arm, reference arm, PSNR BD threshold in %, or None for a descriptive comparison)
COMPARISONS = {
    "H47": ("GD", "O3", -1.0),
    "H47-D": ("GD", "GM", -0.5),
    "H47-G": ("G", "O3", -1.0),
    "記述（共有して送らない符号器 vs シーンごとの符号器）": ("GM", "G", None),
    "記述（共有の符号器 vs O3）": ("GM", "O3", None),
}
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "entropy_model")
PRETRAIN = {"GM6": OUTPUTS / "E047" / "pretrain" / "gm6", "GD6": OUTPUTS / "E047" / "pretrain" / "gd6"}


def pool(name: str) -> list:
    """The folders of a pretraining's own scenes (empty until it has finished)."""
    results = PRETRAIN[name] / "results.json"
    if not results.exists():
        return []
    (summary,) = json.loads(results.read_text()).values()
    return [PRETRAIN[name] / "scenes" / scene[:16] for scene in summary["per_scene"]]


def pretraining() -> list[str]:
    lines = ["共有の部品を学ぶ段（DL3DVの6シーン。各シーンは、共有の部品を送らずに符号化した。記述）：", "",
             "| 学習 | シーン | λ | PSNR / SSIM / LPIPS | MB | 辞書：実質の項目 / 最上位の割合 / 項のRMS比 |",
             "|---|---|---|---|---|---|"]
    overlaps = []
    for name, path in PRETRAIN.items():
        results = path / "results.json"
        if not results.exists():
            lines.append(f"| {name} | — | — | — | — | — |")
            continue
        (summary,) = json.loads(results.read_text()).values()
        for scene, r in summary["per_scene"].items():
            lines.append(f"| {name} | {scene[:8]} | {r['lambda_rate']:g} | {r['PSNR']:.3f} / {r['SSIM']:.4f} / "
                         f"{r['LPIPS']:.4f} | {r['actual_total_MB']:.3f} | {dictionary_use.cell(path / 'scenes' / scene[:16])} |")
        shared = dictionary_use.overlap_line(pool(name))
        if shared:
            overlaps.append(f"{shared}（{name}）")
    return lines + [""] + (overlaps + [""] if overlaps else [])


def per_point(seed: int) -> list[str]:
    links = wandb_links()
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"同じ点の比べ（seed {seed}）：", "",
             "| シーン | λ | O3：PSNR / MB | G | GM | GD | サイズ GD/O3 − 1 | ΔPSNR GD − O3 | streamの差 GD − O3（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（O3 · G · GM · GD） |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SCENES:
        curves = {arm: two_seeds.points(arm, s, seed) for arm in ARMS}
        for j, lam in enumerate(LAMBDAS[two_seeds.DATASET]):
            runs = " · ".join(link(links.get(str(two_seeds.run_dir(arm, s, lam, seed).relative_to(ROOT)), "")) or "—"
                              for arm in ARMS)
            o3, gd = curves["O3"][j], curves["GD"][j]
            if o3 and gd:
                l3 = json.loads((two_seeds.run_dir("O3", s, lam, seed) / "ledger.json").read_text())
                ld = json.loads((two_seeds.run_dir("GD", s, lam, seed) / "ledger.json").read_text())
                diff = " / ".join(f"{(ld[k] - l3[k]) / 1000:+.1f}" for k in STREAMS)
                cmp = f"{100 * (gd['bytes'] / o3['bytes'] - 1):+.2f}% | {gd['PSNR'] - o3['PSNR']:+.3f} | {diff}"
            else:
                cmp = "— | — | —"
            lines.append(f"| {s} | {lam} | " + " | ".join(cell(curves[arm][j]) for arm in ARMS) + f" | {cmp} | {runs} |")
    return lines + [""]


def latent_table() -> list[str]:
    """Descriptive: per point and seed, every arm's collapsed latent channels, GD's dictionary use and its overlap with
    the GD6 pretraining scenes' use."""
    scenes = pool("GD6")
    lines = ["latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満。学ぶ段の6シーンとの重なり：その平均の注意との"
             "Bhattacharyya係数。共通の項目：6シーンのうち3シーン以上が使う項目）：", "",
             "| シーン | λ | seed | 潰れたch O3 / G / GM / GD | GDのlatent（KB、ch 0〜3） | GDの辞書：実質の項目 / 最上位の割合 / 項のRMS比 | "
             "GD6の6シーンとの重なり / 共通の項目への重み |",
             "|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for lam in LAMBDAS[two_seeds.DATASET]:
            for seed in two_seeds.SEEDS:
                dirs = {arm: two_seeds.run_dir(arm, s, lam, seed) for arm in ARMS}
                if not (dirs["GD"] / "ledger.json").exists():
                    continue
                counts = " / ".join(str(latent_use.collapsed(latent_use.channels(d))) if (d / "ledger.json").exists()
                                    else "—" for d in dirs.values())
                lines.append(f"| {s} | {lam} | {seed} | {counts} | {latent_use.kb(latent_use.channels(dirs['GD']))} | "
                             f"{dictionary_use.cell(dirs['GD'])} | {dictionary_use.against_cell(dirs['GD'], scenes)} |")
    return lines + [""]


def verdicts() -> list[str]:
    counts = "、".join(f"{arm} seed {k}：{two_seeds.count(arm, k)}/9" for arm in ARMS for k in two_seeds.SEEDS)
    lines = [f"BD-rate（runの数：{counts}）：", "",
             "| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |", "|---|---|---|---|---|"]
    for name, (test, ref, threshold) in COMPARISONS.items():
        cells = []
        for seeds in ((0,), (1,), two_seeds.SEEDS):
            values = two_seeds.bd(test, ref, seeds=seeds)
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        both = two_seeds.bd(test, ref)
        if threshold is None:
            verdict = ""
        else:
            verdict = ("**成立**" if two_seeds.holds(both, threshold, True) else "**不成立**") if both else "揃ってから"
        rule = f"（PSNR BD ≤ {threshold:+g}%、SSIM・LPIPS ≤ 0）" if threshold is not None else ""
        lines.append(f"| {name}：{test} vs {ref}{rule} | {cells[0]} | {cells[1]} | {cells[2]} | {verdict} |")
    lines += ["", "シーンごとのBD-rate（2 seedの平均曲線、記述。PSNR / SSIM / LPIPS）：", "",
              "| 比較 | " + " | ".join(SCENES) + " |", "|---|" + "---|" * len(SCENES)]
    for name, (test, ref, _) in COMPARISONS.items():
        cells = []
        for s in SCENES:
            values = two_seeds.bd(test, ref, scenes=(s,))
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        lines.append(f"| {test} vs {ref} | " + " | ".join(cells) + " |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.geo_context` が自動生成。開発用の3シーン × 3レート × 2 seed）", "",
             *verdicts(), *pretraining(), *per_point(0), *per_point(1), *latent_table()]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
