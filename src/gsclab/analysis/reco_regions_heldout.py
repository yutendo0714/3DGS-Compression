"""E032 tables (ReCo-S2, region form, on Orbit-T) on the seven held-out mipnerf360 scenes.

Arms, seed 0: O0 and O3 from E023, OR2 = O3 + per-anchor steps from region codes (gsclab.models.cosa_reco_regions,
B = 128) from E032. H32 is decided on the dataset-average curves (as E023's rules): OR2 vs O3, PSNR BD <= -2%, SSIM
and LPIPS BD <= 0, once all 21 OR2 runs exist. Descriptive: the scene bootstrap of the average-curve BD (stream 0),
per-scene BD, per-point size and PSNR, the codes' bytes and spread, OR2 vs O0. Rules:
docs/experiments/E032_reco_regions.md.

    python -m gsclab.analysis.reco_regions_heldout
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .heldout import DRAWS, HELDOUT, LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E032_reco_regions.md"
DATASET = "mipnerf360"
SCENES = HELDOUT[DATASET]
ARMS = ("O0", "O3", "OR2")
H32_PCT = -2.0
SUFFIX = "_rotsteps_b128_seed0"


def run_dir(scene: str, arm: str, lam: str):
    if arm == "OR2":
        return OUTPUTS / "E032" / DATASET / scene / f"reco_regions_lmb{lam}{SUFFIX}"
    return e023_dir(DATASET, scene, arm, lam)


def curves() -> dict:
    return {(arm, s): [point(run_dir(s, arm, lam)) for lam in LAMBDAS[DATASET]] for arm in ARMS for s in SCENES}


def complete(data: dict, arm: str) -> bool:
    return all(p is not None for s in SCENES for p in data[(arm, s)])


def average_curve(data: dict, arm: str, scenes) -> list[dict]:
    return [{k: float(np.mean([data[(arm, s)][j][k] for s in scenes])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMBDAS[DATASET]))]


def bd(data: dict, test: str, ref: str, scenes) -> dict:
    return {m: metric_bd(average_curve(data, ref, scenes), average_curve(data, test, scenes), m) for m in METRICS}


def bootstrap(data: dict, test: str, ref: str, rng) -> dict:
    draws = {m: [] for m in METRICS}
    for _ in range(DRAWS):
        pick = [SCENES[i] for i in rng.integers(0, len(SCENES), len(SCENES))]
        for m, v in bd(data, test, ref, pick).items():
            if v is not None:
                draws[m].append(v)
    return {m: (np.percentile(v, (5, 95)) if v else (np.nan, np.nan)) for m, v in draws.items()}


def passes(result: dict) -> bool:
    return all(result[m] is not None for m in METRICS) and result["PSNR"] <= H32_PCT and result["SSIM"] <= 0 \
        and result["LPIPS"] <= 0


def code_stats(run) -> str:
    """The codes' share of the file and the spread (std over the occupied blocks) of l = R tanh(code / R) per stream."""
    path = run / "checkpoints" / "final.pt"
    if not (path.exists() and (run / "ledger.json").exists()):
        return "—"
    import torch

    ledger = json.loads((run / "ledger.json").read_text())
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
    codes = state["reco_step_codes"].float()
    ell = 2.0 * torch.tanh(torch.round(codes * 4.0) / 4.0 / 2.0)
    spread = " / ".join(f"{float(x):.2f}" for x in ell.std(0))
    return f"{100 * ledger.get('reco_codes', 0) / ledger['total']:.2f}%（l の標準偏差 {spread}）"


def table() -> str:
    data = curves()
    lines = ["### 集計（`python -m gsclab.analysis.reco_regions_heldout` が自動生成。mipnerf360の開発に使っていない7シーン、seed 0）", "",
             f"完了：OR2 {sum(p is not None for s in SCENES for p in data[('OR2', s)])}/21", "",
             "| シーン | λ | O3：PSNR / SSIM / LPIPS / MB | OR2：PSNR / SSIM / LPIPS / MB | サイズ OR2/O3 − 1 | ΔPSNR dB | 符号の割合（lの標準偏差：offset / Gaussのスケール / 特徴） |",
             "|---|---|---|---|---|---|---|"]
    cell = lambda p: f"{p['PSNR']:.3f} / {p['SSIM']:.4f} / {p['LPIPS']:.4f} / {p['bytes'] / 1e6:.3f}" if p else "—"
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            o3, r2 = data[("O3", s)][j], data[("OR2", s)][j]
            ratio = f"{100 * (r2['bytes'] / o3['bytes'] - 1):+.2f}%" if o3 and r2 else "—"
            dpsnr = f"{r2['PSNR'] - o3['PSNR']:+.3f}" if o3 and r2 else "—"
            lines.append(f"| {s} | {lam} | {cell(o3)} | {cell(r2)} | {ratio} | {dpsnr} | {code_stats(run_dir(s, 'OR2', lam)) if r2 else '—'} |")
    lines.append("")
    if not (complete(data, "OR2") and complete(data, "O3")):
        return "\n".join(lines + ["- H32：OR2の21 runが揃ってから（事前規則）", ""]) + "\n"
    header = ["| 比較（平均曲線） | PSNR（シーンのブートストラップ5〜95%） | SSIM | LPIPS |", "|---|---|---|---|"]
    main_bd = bd(data, "OR2", "O3", SCENES)
    q = bootstrap(data, "OR2", "O3", np.random.default_rng(0))
    row = lambda name, b, q: f"| {name} | " + " | ".join(f"{fmt(b[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |"
    lines += header + [row("OR2 vs O3", main_bd, q)]
    if complete(data, "O0"):
        lines.append(row("OR2 vs O0（記述）", bd(data, "OR2", "O0", SCENES), bootstrap(data, "OR2", "O0", np.random.default_rng(2))))
    lines += ["", f"- H32（OR2 vs O3の平均曲線：PSNR BD ≤ {H32_PCT:g}%、SSIM・LPIPS ≤ 0）：{'**成立**' if passes(main_bd) else '**不成立**'}", "",
              "シーンごとのBD-rate（OR2 vs O3、記述。曲線が平らなシーンでは大きく揺れる）：", "",
              "| シーン | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    for s in SCENES:
        per = bd(data, "OR2", "O3", [s])
        lines.append(f"| {s} | " + " | ".join(fmt(per[m]) for m in METRICS) + " |")
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
