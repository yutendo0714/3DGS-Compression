"""E041 tables (a shared prior and dictionary learnt on DL3DV, frozen and unsent) on the theme's development scenes.

Arms, seed 0: O3 from E023; PD = the shared prior (gsclab.models.cosa_shared_prior: COSA's prior after the coordinate
encoder and a 128-entry dictionary, learnt on six DL3DV scenes by gsclab.models.cosa_prior_pretrain), Orbit-L, only
the scene's 944 parameters of the entropy model sent. H41 on the three-scene average curve: PD vs O3, PSNR BD <= -1%,
SSIM and LPIPS BD <= 0, once all nine PD runs exist. Descriptive: per-scene BD, per-point size and PSNR, the streams'
bytes, the learnt Orbit-L maps, the latent's channels and the dictionary's use (dict_usage.json of
gsclab.probes.dict_usage; for the development runs also their overlap with the pretraining scenes' use), the
pretraining's own scenes, time and peak memory. Rules: docs/experiments/E041_shared_prior.md.

    python -m gsclab.analysis.shared_prior_runs
"""
import json

import numpy as np
import torch

from ..paths import OUTPUTS, ROOT
from . import dictionary_use, latent_use
from .baselines import NOTES, link, replace_block, wandb_links
from .heldout import LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E041_shared_prior.md"
DATASET = "mipnerf360"
SCENES = ("counter", "kitchen", "bonsai")
ARMS = ("O3", "PD")
H41_PCT = -1.0
SUFFIX = "_ol_d128_pd6_seed0"
PRETRAIN = OUTPUTS / "E041" / "pretrain" / "pd6"
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "entropy_model")


def run_dir(scene: str, arm: str, lam: str):
    if arm == "PD":
        return OUTPUTS / "E041" / DATASET / scene / f"shared_prior_lmb{lam}{SUFFIX}"
    return e023_dir(DATASET, scene, arm, lam)


def curves() -> dict:
    return {(arm, s): [point(run_dir(s, arm, lam)) for lam in LAMBDAS[DATASET]] for arm in ARMS for s in SCENES}


def average_curve(data, arm, scenes):
    return [{k: float(np.mean([data[(arm, s)][j][k] for s in scenes])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMBDAS[DATASET]))]


def bd(data, scenes) -> dict:
    return {m: metric_bd(average_curve(data, "O3", scenes), average_curve(data, "PD", scenes), m) for m in METRICS}


def gauge(run) -> str:
    """|log M| (Frobenius norm of G) and the condition number of M = exp(G) of a PD run's final state."""
    path = run / "checkpoints" / "final.pt"
    if not path.exists():
        return "—"
    g = torch.load(path, map_location="cpu", weights_only=False)["model_state"]["orbit_linear_generator"].double()
    s = torch.linalg.svdvals(torch.linalg.matrix_exp(g))
    return f"{float(g.norm()):.2f} / {float(s[0] / s[-1]):.2f}"


def peak_memory(run) -> str:
    """The largest peak_memory_gib a training loop logged in its metrics.jsonl."""
    path = run / "metrics.jsonl"
    if not path.exists():
        return "—"
    peaks = [json.loads(line).get("peak_memory_gib") for line in path.read_text().splitlines() if line.strip()]
    peaks = [p for p in peaks if p is not None]
    return f"{max(peaks):.2f} GiB" if peaks else "—"


def pretrain_scenes() -> list:
    """The folders of the pretraining's own scenes (empty until it has finished)."""
    results = PRETRAIN / "results.json"
    if not results.exists():
        return []
    (_, summary), = json.loads(results.read_text()).items()
    return [PRETRAIN / "scenes" / name for name in summary["per_scene"]]


def pretraining() -> list[str]:
    results = PRETRAIN / "results.json"
    if not results.exists():
        return ["- 共有の部品を学ぶ段：まだ終わっていない", ""]
    (key, summary), = json.loads(results.read_text()).items()
    url = wandb_links().get(str(PRETRAIN.relative_to(ROOT)), "")
    lines = [f"共有の部品を学んだDL3DVの6シーン（記述。共有の部品を送らずに符号化。学ぶ段 {summary['train_seconds'] / 3600:.1f} 時間、"
             f"最大のGPUメモリ {peak_memory(PRETRAIN)}、W&B {link(url) or '—'}）：", "",
             "| シーン | λ | anchor | PSNR / SSIM / LPIPS | MB | 確率モデル B | latent（KB、ch 0〜3） | "
             "辞書：実質の項目 / 最上位の割合 / 文脈のRMS比 |", "|---|---|---|---|---|---|---|---|"]
    for name, r in summary["per_scene"].items():
        scene = PRETRAIN / "scenes" / name
        ledger = scene / "ledger.json"
        if not ledger.exists() and (scene / "scene.bin").exists():
            from ..bitstream import ledger_for_run
            ledger.write_text(json.dumps(ledger_for_run(scene, int_codec=False), indent=2))
        entropy = json.loads(ledger.read_text())["entropy_model"] if ledger.exists() else "—"
        latent = latent_use.kb(latent_use.channels(scene)) if ledger.exists() else "—"
        lines.append(f"| {name[:8]} | {r['lambda_rate']:g} | {r['anchors']} | {r['PSNR']:.3f} / {r['SSIM']:.4f} / "
                     f"{r['LPIPS']:.4f} | {r['actual_total_MB']:.3f} | {entropy} | {latent} | {dictionary_use.cell(scene)} |")
    shared = dictionary_use.overlap_line(pretrain_scenes())
    return lines + (["", shared] if shared else []) + [""]


def latent_table(data) -> list[str]:
    """Descriptive: per point, the latent channels' KB of O3 and PD, how many are collapsed, the feature stream's
    difference, the dictionary's use and its overlap with the pretraining scenes' use."""
    pool = pretrain_scenes()
    lines = ["latentのチャネルと辞書の使われ方（記述。潰れたチャネル：1 KB未満。学ぶ段の6シーンとの重なり：その平均の注意との"
             "Bhattacharyya係数。共通の項目：6シーンのうち3シーン以上が使う項目）：", "",
             "| シーン | λ | O3のlatent（KB、ch 0〜3） | PDのlatent | 潰れたch O3 → PD | 特徴の差（KB） | "
             "辞書：実質の項目 / 最上位の割合 / 文脈のRMS比 | 学ぶ段の6シーンとの重なり / 共通の項目への重み |",
             "|---|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            if not (data[("O3", s)][j] and data[("PD", s)][j]):
                continue
            c3, cp = (latent_use.channels(run_dir(s, arm, lam)) for arm in ARMS)
            feat = (data[("PD", s)][j]["feat"] - data[("O3", s)][j]["feat"]) / 1000
            lines.append(f"| {s} | {lam} | {latent_use.kb(c3)} | {latent_use.kb(cp)} | "
                         f"{latent_use.collapsed(c3)} → {latent_use.collapsed(cp)} | {feat:+.1f} | {dictionary_use.cell(run_dir(s, 'PD', lam))} "
                         f"| {dictionary_use.against_cell(run_dir(s, 'PD', lam), pool)} |")
    return lines + [""] if len(lines) > 4 else []


def table() -> str:
    data, links = curves(), wandb_links()
    done = sum(p is not None for s in SCENES for p in data[("PD", s)])
    lines = [f"### 集計（`python -m gsclab.analysis.shared_prior_runs` が自動生成。開発用の3シーン、seed 0。PD {done}/9 run）", "",
             "| シーン | λ | O3：PSNR / SSIM / LPIPS / MB | PD：PSNR / SSIM / LPIPS / MB | サイズ PD/O3 − 1 | ΔPSNR dB | "
             "streamの差（特徴 / offset / Gaussのスケール / 位置のスケール / latent / 確率モデル、KB） | PDのM（‖G‖ / 条件数） | W&B（O3 · PD） |",
             "|---|---|---|---|---|---|---|---|---|"]
    cell = lambda p: f"{p['PSNR']:.3f} / {p['SSIM']:.4f} / {p['LPIPS']:.4f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            o3, pd = data[("O3", s)][j], data[("PD", s)][j]
            runs = " · ".join(link(links.get(str(run_dir(s, arm, lam).relative_to(ROOT)), "")) or "—" for arm in ARMS)
            if o3 and pd:
                l3 = json.loads((run_dir(s, "O3", lam) / "ledger.json").read_text())
                lp = json.loads((run_dir(s, "PD", lam) / "ledger.json").read_text())
                diff = " / ".join(f"{(lp[k] - l3[k]) / 1000:+.1f}" for k in STREAMS)
                lines.append(f"| {s} | {lam} | {cell(o3)} | {cell(pd)} | {100 * (pd['bytes'] / o3['bytes'] - 1):+.2f}% "
                             f"| {pd['PSNR'] - o3['PSNR']:+.3f} | {diff} | {gauge(run_dir(s, 'PD', lam))} | {runs} |")
            else:
                lines.append(f"| {s} | {lam} | {cell(o3)} | {cell(pd)} | — | — | — | — | {runs} |")
    lines += ["", *latent_table(data), *pretraining()]
    if done < 9:
        return "\n".join(lines + ["- H41：PDの9 runが揃ってから（事前規則）", ""]) + "\n"
    main_bd = bd(data, SCENES)
    ok = (all(main_bd[m] is not None for m in METRICS) and main_bd["PSNR"] <= H41_PCT
          and main_bd["SSIM"] <= 0 and main_bd["LPIPS"] <= 0)
    lines += ["| 比較（3シーンの平均曲線） | PSNR | SSIM | LPIPS |", "|---|---|---|---|",
              "| PD vs O3 | " + " | ".join(fmt(main_bd[m]) for m in METRICS) + " |", "",
              f"- H41（PD vs O3：PSNR BD ≤ {H41_PCT:g}%、SSIM・LPIPS ≤ 0）：{'**成立**' if ok else '**不成立**'}", "",
              "シーンごとのBD-rate（記述）：", "", "| シーン | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    for s in SCENES:
        per = bd(data, [s])
        lines.append(f"| {s} | " + " | ".join(fmt(per[m]) for m in METRICS) + " |")
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
