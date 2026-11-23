"""E046 tables: E041's shared prior with the dictionary (PD) and E045's without it (P), learnt on 24 DL3DV scenes
instead of six (gsclab.models.cosa_prior_pretrain; the scenes: gsclab.dl3dv), frozen and unsent on the theme's
development scenes, with two seeds (rules: docs/experiments/E046_more_scenes.md).

Arms (gsclab.analysis.two_seeds): O3 (E023, E039), PD (PD6: E041, seed 1 in E043), P (P6: E045), PD24 and P24
(E046, both seeds). Hypotheses on the two-seed mean curves, once both arms of a comparison have their 18 runs:
- H46-S: PD24 vs PD, PSNR BD <= -0.5 % with SSIM and LPIPS BD <= 0;
- H46-D: PD24 vs P24, PSNR BD <= -0.5 % with SSIM and LPIPS BD <= 0;
- H46:   PD24 vs O3, PSNR BD <= -1 % with SSIM and LPIPS BD <= 0.
Descriptive: P24 vs P, P24 vs O3, per-seed and per-scene BD-rates, the scenes taken and skipped, the pretrainings
(time, peak GPU and resident memory, each scene's results and latent channels, the dictionary's use and its overlap
across the scenes), the development runs' streams, latent channels and dictionary use (with its overlap with the
24 scenes' use).

    python -m gsclab.analysis.more_scenes
"""
import json

from ..paths import OUTPUTS, ROOT
from . import dictionary_use, latent_use, two_seeds
from .baselines import NOTES, link, replace_block, wandb_links
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS

NOTE = NOTES / "E046_more_scenes.md"
SCENES = two_seeds.SCENES
ARMS = ("O3", "PD", "P", "PD24", "P24")
# name -> (test arm, reference arm, PSNR BD threshold in %, or None for a descriptive comparison)
COMPARISONS = {
    "H46-S": ("PD24", "PD", -0.5),
    "H46-D": ("PD24", "P24", -0.5),
    "H46": ("PD24", "O3", -1.0),
    "記述（辞書なしで学ぶシーンを増やす）": ("P24", "P", None),
    "記述（辞書なしの24シーン vs O3）": ("P24", "O3", None),
}
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "entropy_model")
PRETRAIN = {"PD24": OUTPUTS / "E046" / "pretrain" / "pd24", "P24": OUTPUTS / "E046" / "pretrain" / "p24"}
SCENES_JSON = OUTPUTS / "E046" / "scenes.json"


def pool(arm: str) -> list:
    """The folders of a pretraining's own scenes (empty until it has finished)."""
    results = PRETRAIN[arm] / "results.json"
    if not results.exists():
        return []
    (summary,) = json.loads(results.read_text()).values()
    return [PRETRAIN[arm] / "scenes" / name for name in summary["per_scene"]]


def peaks(run) -> tuple[str, str]:
    """The largest peak GPU memory (allocated) and peak resident memory a pretraining logged, in GiB."""
    path = run / "metrics.jsonl"
    if not path.exists():
        return "—", "—"
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    out = []
    for key in ("peak_memory_gib", "peak_rss_gib"):
        values = [r[key] for r in lines if r.get(key) is not None]
        out.append(f"{max(values):.2f} GiB" if values else "—")
    return out[0], out[1]


def selection() -> list[str]:
    if not SCENES_JSON.exists():
        return ["- 新しい18シーンの選び方の記録：Scaffold-GS 15Kが揃ってから", ""]
    record = json.loads(SCENES_JSON.read_text())
    counts = [a["anchors"] for a in record["accepted"]]
    skipped = "、".join(f"{s['scene'][:8]}（{s['reason']}" + (f"、{s['anchors']}個" if "anchors" in s else "") + "）"
                       for s in record["skipped"]) or "なし"
    return [f"- 新しい{len(counts)}シーン（候補の順に取った。Scaffold-GS 15Kのanchor {min(counts)}〜{max(counts)}個）："
            + "、".join(a["scene"][:8] for a in record["accepted"]) + f"。飛ばしたシーン：{skipped}。", ""]


def pretraining() -> list[str]:
    links = wandb_links()
    lines = []
    for arm, path in PRETRAIN.items():
        results = path / "results.json"
        if not results.exists():
            lines.append(f"- {arm}の学ぶ段：まだ終わっていない")
            continue
        (summary,) = json.loads(results.read_text()).values()
        gpu, rss = peaks(path)
        url = links.get(str(path.relative_to(ROOT)), "")
        lines.append(f"- {arm}の学ぶ段：{summary['scenes']}シーン、{summary['train_seconds'] / 3600:.1f}時間、最大のGPUメモリ {gpu}、"
                     f"最大のRAM {rss}、W&B {link(url) or '—'}")
    lines.append("")
    if not any((path / "results.json").exists() for path in PRETRAIN.values()):
        return lines
    lines += ["学ぶ段の各シーン（記述。共有の部品を送らずに符号化した）：", "",
              "| シーン | λ | PD24：PSNR / MB | PD24：潰れたlatentのch | PD24の辞書：実質の項目 / 最上位の割合 / 文脈のRMS比 | "
              "P24：PSNR / MB | P24：潰れたlatentのch |", "|---|---|---|---|---|---|---|"]
    per = {}
    for arm, path in PRETRAIN.items():
        if (path / "results.json").exists():
            (summary,) = json.loads((path / "results.json").read_text()).values()
            per[arm] = summary["per_scene"]
    names = next(iter(per.values()))
    for name in names:
        cells = [name[:8], f"{names[name]['lambda_rate']:g}"]
        for arm in PRETRAIN:
            r = per.get(arm, {}).get(name)
            scene = PRETRAIN[arm] / "scenes" / name
            cells.append(f"{r['PSNR']:.3f} / {r['actual_total_MB']:.3f}" if r else "—")
            ledger = (scene / "ledger.json").exists()
            cells.append(str(latent_use.collapsed(latent_use.channels(scene))) if r and ledger else "—")
            if arm == "PD24":
                cells.append(dictionary_use.cell(scene) if r else "—")
        lines.append("| " + " | ".join(cells) + " |")
    shared = dictionary_use.overlap_line(pool("PD24"))
    return lines + ([""] + [f"{shared}（PD24）"] if shared else []) + [""]


def per_point(seed: int) -> list[str]:
    links = wandb_links()
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"同じ点の比べ（seed {seed}。PSNR / MB）：", "",
             "| シーン | λ | O3 | PD | P | PD24 | P24 | サイズ PD24/PD − 1 | ΔPSNR PD24 − PD | streamの差 PD24 − PD（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | W&B（PD24 · P24） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in SCENES:
        curves = {arm: two_seeds.points(arm, s, seed) for arm in ARMS}
        for j, lam in enumerate(LAMBDAS[two_seeds.DATASET]):
            runs = " · ".join(link(links.get(str(two_seeds.run_dir(arm, s, lam, seed).relative_to(ROOT)), "")) or "—"
                              for arm in ("PD24", "P24"))
            pd, new = curves["PD"][j], curves["PD24"][j]
            if pd and new:
                lp = json.loads((two_seeds.run_dir("PD", s, lam, seed) / "ledger.json").read_text())
                ln = json.loads((two_seeds.run_dir("PD24", s, lam, seed) / "ledger.json").read_text())
                diff = " / ".join(f"{(ln[k] - lp[k]) / 1000:+.1f}" for k in STREAMS)
                cmp = f"{100 * (new['bytes'] / pd['bytes'] - 1):+.2f}% | {new['PSNR'] - pd['PSNR']:+.3f} | {diff}"
            else:
                cmp = "— | — | —"
            lines.append(f"| {s} | {lam} | " + " | ".join(cell(curves[arm][j]) for arm in ARMS) + f" | {cmp} | {runs} |")
    return lines + [""]


def latent_table() -> list[str]:
    """Descriptive: per point and seed, every arm's collapsed latent channels, PD24's dictionary use and its overlap
    with the 24 pretraining scenes' use."""
    scenes = pool("PD24")
    lines = ["latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満。学ぶ段の24シーンとの重なり：その平均の注意との"
             "Bhattacharyya係数。共通の項目：24シーンのうち12シーン以上が使う項目）：", "",
             "| シーン | λ | seed | 潰れたch O3 / PD / P / PD24 / P24 | PD24のlatent（KB、ch 0〜3） | "
             "PD24の辞書：実質の項目 / 最上位の割合 / 文脈のRMS比 | 学ぶ段の24シーンとの重なり / 共通の項目への重み |",
             "|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for lam in LAMBDAS[two_seeds.DATASET]:
            for seed in two_seeds.SEEDS:
                dirs = {arm: two_seeds.run_dir(arm, s, lam, seed) for arm in ARMS}
                if not (dirs["PD24"] / "ledger.json").exists():
                    continue
                counts = " / ".join(str(latent_use.collapsed(latent_use.channels(d))) if (d / "ledger.json").exists()
                                    else "—" for d in dirs.values())
                lines.append(f"| {s} | {lam} | {seed} | {counts} | {latent_use.kb(latent_use.channels(dirs['PD24']))} | "
                             f"{dictionary_use.cell(dirs['PD24'])} | {dictionary_use.against_cell(dirs['PD24'], scenes)} |")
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
    lines = ["### 集計（`python -m gsclab.analysis.more_scenes` が自動生成。開発用の3シーン × 3レート × 2 seed）", "",
             *verdicts(), *selection(), *pretraining(), *per_point(0), *per_point(1), *latent_table()]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
