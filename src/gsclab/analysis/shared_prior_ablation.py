"""E045 tables: E041's shared prior learnt without the dictionary (P6), against E041's PD, on the theme's development
scenes with two seeds (rules: docs/experiments/E045_shared_prior_no_dict.md). H45: PD vs P on the two-seed mean
curves, PSNR BD <= -0.5 % with SSIM and LPIPS BD <= 0, once both arms have their 18 runs. Descriptive: P vs O3,
the pretraining's own scenes, per-seed and per-scene BD-rates and the streams' bytes.

    python -m gsclab.analysis.shared_prior_ablation
"""
import json

from ..bitstream import ledger_for_run
from ..paths import OUTPUTS, ROOT
from . import two_seeds
from .baselines import NOTES, replace_block
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS

NOTE = NOTES / "E045_shared_prior_no_dict.md"
SCENES = two_seeds.SCENES
H45_PCT = -0.5
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "entropy_model")
PRETRAIN = {"PD6（E041）": OUTPUTS / "E041" / "pretrain" / "pd6", "P6": OUTPUTS / "E045" / "pretrain" / "p6"}


def ledger(run) -> dict:
    """The run's ledger.json: the launcher's, or (the pretraining's scenes) read once from scene.bin and kept, as
    shared_prior_runs does for E041's (about 30 s a scene beside training)."""
    path = run / "ledger.json"
    if not path.exists():
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(ledger_for_run(run, int_codec=False), indent=2))
        tmp.replace(path)
    return json.loads(path.read_text())


def channels(parts: dict) -> str:
    """The latent channels a run codes, e.g. "0,1" (a channel under 1 KB is collapsed, as in E041's tables)."""
    n = sum(k.startswith("anchor_latent_") for k in parts)
    return ",".join(str(c) for c in range(n) if parts[f"anchor_latent_{c}"] >= 1000) or "なし"


def pretraining() -> list[str]:
    lines = ["共有の部品を学ぶ段（DL3DVの6シーン、各シーンを共有の部品を送らずに符号化。記述）：", "",
             "| 学習 | シーン | λ | PSNR / SSIM / LPIPS | MB | latentの使うch |", "|---|---|---|---|---|---|"]
    for name, path in PRETRAIN.items():
        results = path / "results.json"
        if not results.exists():
            lines.append(f"| {name} | — | — | — | — | — |")
            continue
        (summary,) = json.loads(results.read_text()).values()
        for scene, r in summary["per_scene"].items():
            lines.append(f"| {name} | {scene[:8]} | {r['lambda_rate']:g} | {r['PSNR']:.3f} / {r['SSIM']:.4f} / "
                         f"{r['LPIPS']:.4f} | {r['actual_total_MB']:.3f} | {channels(ledger(path / 'scenes' / scene))} |")
    return lines + [""]


def per_point() -> list[str]:
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = ["同じ点の比べ（seed 0。PDはE041、PはこのE045）：", "",
             "| シーン | λ | O3：PSNR / MB | PD | P | サイズ PD/P − 1 | ΔPSNR PD − P | streamの差 PD − P（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | latentの使うch（O3 / PD / P） |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in SCENES:
        arms = ("O3", "PD", "P")
        o3, pd, p = (two_seeds.points(arm, s, 0) for arm in arms)
        for j, lam in enumerate(LAMBDAS[two_seeds.DATASET]):
            parts = {arm: ledger(two_seeds.run_dir(arm, s, lam, 0)) if pts[j] else None
                     for arm, pts in zip(arms, (o3, pd, p))}
            used = " / ".join(channels(parts[arm]) if parts[arm] else "—" for arm in arms)
            if pd[j] and p[j]:
                diff = " / ".join(f"{(parts['PD'][k] - parts['P'][k]) / 1000:+.1f}" for k in STREAMS)
                lines.append(f"| {s} | {lam} | {cell(o3[j])} | {cell(pd[j])} | {cell(p[j])} | "
                             f"{100 * (pd[j]['bytes'] / p[j]['bytes'] - 1):+.2f}% | {pd[j]['PSNR'] - p[j]['PSNR']:+.3f} | {diff} | {used} |")
            else:
                lines.append(f"| {s} | {lam} | {cell(o3[j])} | {cell(pd[j])} | {cell(p[j])} | — | — | — | {used} |")
    return lines + [""]


def verdicts() -> list[str]:
    counts = "、".join(f"{arm} seed {k}：{two_seeds.count(arm, k)}/9" for arm in ("PD", "P", "O3") for k in two_seeds.SEEDS)
    lines = [f"BD-rate（runの数：{counts}）：", "",
             "| 比較 | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 判定 |", "|---|---|---|---|---|"]
    for name, test, ref, threshold, quality in (("H45", "PD", "P", H45_PCT, True), ("記述", "P", "O3", None, False)):
        cells = []
        for seeds in ((0,), (1,), two_seeds.SEEDS):
            values = two_seeds.bd(test, ref, seeds=seeds)
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        both = two_seeds.bd(test, ref)
        if threshold is None:
            verdict = ""
        else:
            verdict = ("**成立**" if two_seeds.holds(both, threshold, quality) else "**不成立**") if both else "揃ってから"
        label = f"{name}：{test} vs {ref}" + (f"（PSNR BD ≤ {threshold:+g}%、SSIM・LPIPS ≤ 0）" if threshold is not None else "")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {verdict} |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.shared_prior_ablation` が自動生成。開発用の3シーン × 3レート）", "",
             *pretraining(), *per_point(), *verdicts()]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
