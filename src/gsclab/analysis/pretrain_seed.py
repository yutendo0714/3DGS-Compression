"""E051 tables: E047's shared geometric block learnt again with pretraining seed 1 (GD6b: the encoder with the
dictionary, GM6b: the encoder alone; gsclab.models.cosa_geo_pretrain, otherwise as E047), on the theme's development
scenes with two codec seeds (rules: docs/experiments/E051_pretrain_seed.md).

Arms: O3 (E023 / E039), GD and GM (E047: pretraining seed 0), GDb and GMb (E051: pretraining seed 1). Hypotheses on
the two-seed mean curves and the 18 matched points (two_seeds.paired), once the arms of a comparison have their runs:
- H51:    GDb vs O3, PSNR BD <= -1 % with SSIM and LPIPS BD <= 0 (H47's rule);
- H51-N:  GDb vs O3, paired mean > 2 SE and the mean without any one point > 0 (two_seeds.noise_aware);
- H51-D:  GDb vs GMb, PSNR BD <= -0.5 % with SSIM and LPIPS BD <= 0 (H47-D's rule); H51-DN: its paired comparison
          as H51-N;
- H51-P:  GDb vs GD and GMb vs GM: the pretraining difference shows when |paired mean| > 2 SE in either.
Descriptive: BD-PSNR of every comparison, the codec seed's own differences (O3, GD, GM), the form's effect pooled over
both pretrainings, per-scene values, the pretrainings' own scenes and blocks, the streams, the latent channels and
GD6b's and GDb's dictionary use.

    python -m gsclab.analysis.pretrain_seed
"""
import json
import math

import numpy as np
import torch

from ..paths import OUTPUTS, ROOT
from . import dictionary_use, latent_use, two_seeds
from .baselines import NOTES, link, replace_block, wandb_links
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS, metric_bd
from .rd import bd_psnr

NOTE = NOTES / "E051_pretrain_seed.md"
SCENES = two_seeds.SCENES
ARMS = ("O3", "GD", "GDb", "GM", "GMb")
NEW = ("GDb", "GMb")
# name -> (test arm, reference arm, PSNR BD threshold in % or None, the paired rule: "positive" (noise_aware),
# "either" (|mean| > 2 SE) or None)
COMPARISONS = {
    "H51": ("GDb", "O3", -1.0, None),
    "H51-N": ("GDb", "O3", None, "positive"),
    "H51-D": ("GDb", "GMb", -0.5, None),
    "H51-DN": ("GDb", "GMb", None, "positive"),
    "H51-P（GD）": ("GDb", "GD", None, "either"),
    "H51-P（GM）": ("GMb", "GM", None, "either"),
    "記述（seed 1の共有の符号器 vs O3）": ("GMb", "O3", None, None),
    "記述（E047のH47）": ("GD", "O3", None, None),
    "記述（E047のH47-D）": ("GD", "GM", None, None),
    "記述（E047のGM vs O3）": ("GM", "O3", None, None),
}
SEED_REFERENCES = ("O3", "GD", "GM", "GDb", "GMb")          # codec seed 1 vs codec seed 0 of the same arm
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "entropy_model")
PRETRAIN = {"GD6": OUTPUTS / "E047" / "pretrain" / "gd6", "GD6b": OUTPUTS / "E051" / "pretrain" / "gd6b",
            "GM6": OUTPUTS / "E047" / "pretrain" / "gm6", "GM6b": OUTPUTS / "E051" / "pretrain" / "gm6b"}
SEED0_OF = {"GD6b": "GD6", "GM6b": "GM6"}


def complete(arm: str) -> bool:
    return all(two_seeds.count(arm, seed) == 9 for seed in two_seeds.SEEDS)


def paired_cell(p: dict | None) -> str:
    if not p:
        return "—"
    return (f"{p['mean']:+.3f} ± {p['se']:.3f} dB（t = {p['t']:+.2f}、正 {p['positive']}/{p['n']}、"
            f"drop-oneの最小 {p['drop_one_min']:+.3f}）")


def db(value) -> str:
    return "—" if value is None else f"{value:+.3f} dB"


def verdict(test, ref, threshold, rule) -> str:
    if threshold is None and rule is None:
        return ""
    if not (complete(test) and complete(ref)):
        return "揃ってから"
    if threshold is not None:
        return "**成立**" if two_seeds.holds(two_seeds.bd(test, ref), threshold, True) else "**不成立**"
    p = two_seeds.paired(test, ref)
    if rule == "positive":
        return "**成立**" if two_seeds.noise_aware(p) else "**不成立**"
    return "**差が見える**" if abs(p["mean"]) > 2 * p["se"] else "**差が見えない**"


def rule_text(threshold, rule) -> str:
    if threshold is not None:
        return f"PSNR BD ≤ {threshold:+g}%、SSIM・LPIPS ≤ 0"
    return {"positive": "対応のある比べ：平均 > 2 SE、drop-oneの最小 > 0", "either": "対応のある比べ：平均の絶対値 > 2 SE",
            None: ""}[rule]


def verdicts() -> list[str]:
    counts = "、".join(f"{arm} seed {k}：{two_seeds.count(arm, k)}/9" for arm in ARMS for k in two_seeds.SEEDS)
    lines = [f"判定と比べ（runの数：{counts}）：", "",
             "| 比較 | 基準 | BD-rate seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | BD-PSNR（2 seed） | "
             "対応のある比べ（18点） | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    for name, (test, ref, threshold, rule) in COMPARISONS.items():
        cells = []
        for seeds in ((0,), (1,), two_seeds.SEEDS):
            values = two_seeds.bd(test, ref, seeds=seeds)
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        lines.append(f"| {name}：{test} vs {ref} | {rule_text(threshold, rule)} | {cells[0]} | {cells[1]} | {cells[2]} | "
                     f"{db(two_seeds.bd_psnr(test, ref))} | {paired_cell(two_seeds.paired(test, ref))} | "
                     f"{verdict(test, ref, threshold, rule)} |")
    lines += ["", "揺れの目安（記述）：同じ系の、符号化のseed 1 vs seed 0（9点の対応のある比べ）：", "",
              "| 系 | BD-rate PSNR / SSIM / LPIPS | BD-PSNR | 対応のある比べ（9点） |", "|---|---|---|---|"]
    for arm in SEED_REFERENCES:
        ref, new = two_seeds.average_curve(arm, seeds=(0,)), two_seeds.average_curve(arm, seeds=(1,))
        values = {m: metric_bd(ref, new, m) for m in METRICS} if ref and new else None
        lines.append(f"| {arm} | {' / '.join(fmt(values[m]) for m in METRICS) if values else '—'} | "
                     f"{db(two_seeds.bd_psnr(arm, arm, seeds=(1,), reference_seeds=(0,)))} | "
                     f"{paired_cell(two_seeds.paired(arm, arm, seeds=(1,), reference_seeds=(0,)))} |")
    lines += ["", *pooled(), "", "シーンごと（2 seedの平均曲線、記述。PSNRのBD-rate / BD-PSNR）：", "",
              "| 比較 | " + " | ".join(SCENES) + " |", "|---|" + "---|" * len(SCENES)]
    for name, (test, ref, _, _) in COMPARISONS.items():
        if name.endswith("N"):
            continue
        cells = []
        for s in SCENES:
            values = two_seeds.bd(test, ref, scenes=(s,))
            cells.append(f"{fmt(values['PSNR'])} / {db(two_seeds.bd_psnr(test, ref, scenes=(s,)))}" if values else "—")
        lines.append(f"| {test} vs {ref} | " + " | ".join(cells) + " |")
    return lines + [""]


def pooled_curve(arms) -> list | None:
    """The mean over `arms` of their two-seed mean curves, or None while a run is missing."""
    curves = [two_seeds.average_curve(arm) for arm in arms]
    if any(c is None for c in curves):
        return None
    return [{k: float(np.mean([c[j][k] for c in curves])) for k in ("bytes", *METRICS)}
            for j in range(len(curves[0]))]


def pooled() -> list[str]:
    """Descriptive: the form's effect over both pretrainings (GD and GDb against GM and GMb) and the pretraining
    seed's effect over both forms (GDb and GMb against GD and GM)."""
    lines = ["2つの学ぶ段でまとめた比べ（記述。平均曲線は系ごとの2 seedの平均曲線の平均。対応のある比べは、2組の18点を合わせた36点）：", "",
             "| 比較 | BD-rate PSNR / SSIM / LPIPS | BD-PSNR | 対応のある比べ（36点） |", "|---|---|---|---|"]
    for label, tests, refs in (("形：GD・GDb vs GM・GMb", ("GD", "GDb"), ("GM", "GMb")),
                               ("学ぶ段のseed：GDb・GMb vs GD・GM", ("GDb", "GMb"), ("GD", "GM"))):
        ref, new = pooled_curve(refs), pooled_curve(tests)
        pairs = [two_seeds.paired(t, r) for t, r in zip(tests, refs)]
        if ref is None or new is None or any(p is None for p in pairs):
            lines.append(f"| {label} | — | — | — |")
            continue
        values = {m: metric_bd(ref, new, m) for m in METRICS}
        psnr = bd_psnr([p["bytes"] for p in ref], [p["PSNR"] for p in ref], [p["bytes"] for p in new],
                       [p["PSNR"] for p in new])
        both = {**two_seeds.summarise(pairs[0]["values"] + pairs[1]["values"])}
        lines.append(f"| {label} | {' / '.join(fmt(values[m]) for m in METRICS)} | {db(psnr)} | {paired_cell(both)} |")
    return lines


def pool(name: str) -> list:
    """The folders of a pretraining's own scenes (empty until it has finished)."""
    results = PRETRAIN[name] / "results.json"
    if not results.exists():
        return []
    (summary,) = json.loads(results.read_text()).values()
    return [PRETRAIN[name] / "scenes" / scene[:16] for scene in summary["per_scene"]]


def block_distance(name: str) -> str:
    """||θ_seed1 − θ_seed0|| / ||θ_seed0|| over the shared block's parameters (the seed changed the block), or —."""
    paths = PRETRAIN[name] / "shared_prior.pt", PRETRAIN[SEED0_OF[name]] / "shared_prior.pt"
    if not all(p.exists() for p in paths):
        return "—"
    new, old = (torch.load(p, map_location="cpu", weights_only=False)["state"] for p in paths)
    keys = sorted(set(new) & set(old))
    diff = math.sqrt(sum(float((new[k].double() - old[k].double()).pow(2).sum()) for k in keys))
    norm = math.sqrt(sum(float(old[k].double().pow(2).sum()) for k in keys))
    return f"{diff / norm:.3f}（{len(keys)}個のテンソル）"


def run_facts(path) -> str:
    """Hours and peak GPU memory of a pretraining, from its metrics.jsonl."""
    metrics = path / "metrics.jsonl"
    if not metrics.exists():
        return "—"
    last = json.loads(metrics.read_text().splitlines()[-1])
    return f"{last['seconds'] / 3600:.2f}時間、最大{last['peak_memory_gib']:.2f} GiB"


def pretraining() -> list[str]:
    lines = ["共有の部品を学ぶ段（DL3DVの6シーン。各シーンは、共有の部品を送らずに符号化した。記述）：", "",
             "| 学習 | 学ぶ段のseed | シーン | λ | PSNR / SSIM / LPIPS | MB | 辞書：実質の項目 / 最上位の割合 / 項のRMS比 |",
             "|---|---|---|---|---|---|---|"]
    for name, path in PRETRAIN.items():
        seed = 1 if name.endswith("b") else 0
        results = path / "results.json"
        if not results.exists():
            lines.append(f"| {name} | {seed} | — | — | — | — | — |")
            continue
        (summary,) = json.loads(results.read_text()).values()
        for scene, r in summary["per_scene"].items():
            lines.append(f"| {name} | {seed} | {scene[:8]} | {r['lambda_rate']:g} | {r['PSNR']:.3f} / {r['SSIM']:.4f} / "
                         f"{r['LPIPS']:.4f} | {r['actual_total_MB']:.3f} | "
                         f"{dictionary_use.cell(path / 'scenes' / scene[:16])} |")
    lines += ["", "| 学習 | 時間・最大のGPUメモリ | seed 0のブロックからの距離（相対L2） |", "|---|---|---|"]
    for name, path in PRETRAIN.items():
        lines.append(f"| {name} | {run_facts(path)} | {block_distance(name) if name in SEED0_OF else '（seed 0）'} |")
    return lines + [""]


def per_point(seed: int) -> list[str]:
    links = wandb_links()
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"同じ点の比べ（符号化のseed {seed}。PSNR / MB）：", "",
             "| シーン | λ | " + " | ".join(ARMS) + " | ΔPSNR GDb − GD / サイズ比 − 1 | ΔPSNR GMb − GM / サイズ比 − 1 | "
             "streamの差 GDb − GD（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（GDb · GMb） |",
             "|---|---|" + "---|" * len(ARMS) + "---|---|---|---|"]
    for s in SCENES:
        curves = {arm: two_seeds.points(arm, s, seed) for arm in ARMS}
        for j, lam in enumerate(LAMBDAS[two_seeds.DATASET]):
            pairs = []
            for new, old in (("GDb", "GD"), ("GMb", "GM")):
                a, b = curves[new][j], curves[old][j]
                pairs.append(f"{a['PSNR'] - b['PSNR']:+.3f} / {100 * (a['bytes'] / b['bytes'] - 1):+.2f}%" if a and b
                             else "—")
            a, b = (two_seeds.run_dir(arm, s, lam, seed) / "ledger.json" for arm in ("GDb", "GD"))
            if a.exists() and b.exists():
                la, lb = json.loads(a.read_text()), json.loads(b.read_text())
                diff = " / ".join(f"{(la[k] - lb[k]) / 1000:+.1f}" for k in STREAMS)
            else:
                diff = "—"
            runs = " · ".join(link(links.get(str(two_seeds.run_dir(arm, s, lam, seed).relative_to(ROOT)), "")) or "—"
                              for arm in NEW)
            lines.append(f"| {s} | {lam} | " + " | ".join(cell(curves[arm][j]) for arm in ARMS)
                         + f" | {pairs[0]} | {pairs[1]} | {diff} | {runs} |")
    return lines + [""]


def latent_table() -> list[str]:
    """Descriptive: per point and seed, every arm's collapsed latent channels and GDb's dictionary use and its overlap
    with the GD6b pretraining scenes' use."""
    scenes = pool("GD6b")
    lines = ["latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満。学ぶ段の6シーンとの重なり：その平均の注意との"
             "Bhattacharyya係数。共通の項目：6シーンのうち3シーン以上が使う項目）：", "",
             "| シーン | λ | seed | 潰れたch " + " / ".join(ARMS) + " | GDbの辞書：実質の項目 / 最上位の割合 / 項のRMS比 | "
             "GD6bの6シーンとの重なり / 共通の項目への重み |",
             "|---|---|---|---|---|---|"]
    for s in SCENES:
        for lam in LAMBDAS[two_seeds.DATASET]:
            for seed in two_seeds.SEEDS:
                dirs = {arm: two_seeds.run_dir(arm, s, lam, seed) for arm in ARMS}
                if not any((dirs[arm] / "ledger.json").exists() for arm in NEW):
                    continue
                counts = " / ".join(str(latent_use.collapsed(latent_use.channels(d))) if (d / "ledger.json").exists()
                                    else "—" for d in dirs.values())
                gdb = dirs["GDb"]
                usage = (f"{dictionary_use.cell(gdb)} | {dictionary_use.against_cell(gdb, scenes)}"
                         if (gdb / "ledger.json").exists() else "— | —")
                lines.append(f"| {s} | {lam} | {seed} | {counts} | {usage} |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.pretrain_seed` が自動生成。開発用の3シーン × 3レート × 2 seed）", "",
             *verdicts(), *pretraining(), *per_point(0), *per_point(1), *latent_table()]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
