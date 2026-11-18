"""E031 tables (Set-R, stage B: rank labels on Orbit-T in the codec stage) on mipnerf360/room.

Stage B0: the rank-labelled Scaffold-GS 15K on room (scaffold15k_rank) against the official one, gate G31a.
Stage B: OR = O3's settings with the render MLP rows assigned by rank among the active offsets and the canonical
slot order (gsclab.models.cosa_orbit_rank, from the rank-labelled Scaffold-GS 15K), against O3 and O0 of E013
(two seeds each): H31 (OR vs O3, bootstrap stream 0) once OR's six runs exist; OR vs O0 is descriptive (stream 2).
Rules: docs/experiments/E031_set_rank_codec.md.

    python -m gsclab.analysis.set_rank_codec            # update the note
    python -m gsclab.analysis.set_rank_codec --gate     # exit 0 if G31a holds, 1 if not, 2 if stage B0 is missing
"""
import argparse
import sys

import numpy as np

from ..models.rank_labels import relabelled_share
from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, read_results, replace_block
from .orbit_g3 import SEEDS, bootstrap, mean_curve
from .orbit_klt import LAMBDAS, SCENE, fmt, run_dir as e020_dir
from .orbit_reco import ledger
from .orbit_training import METRICS, metric_bd, point
from .set_rank import checkpoint_offsets, wandb_link
from .set_training import mask_stats

NOTE = NOTES / "E031_set_rank_codec.md"
ARMS = ("O0", "O3", "OR")
H31_PCT = -2.0
RANK_SCAFFOLD = OUTPUTS / "scaffold15k_rank" / SCENE[0] / SCENE[1]
OFFICIAL_SCAFFOLD = OUTPUTS / "scaffold15k" / SCENE[0] / SCENE[1]
G31A_MARGIN = 0.10                     # dB below the official Scaffold-GS 15K test PSNR (pre-registered)


def run_dir(arm: str, lam: str, seed: int):
    if arm == "OR":
        return OUTPUTS / "E031" / SCENE[0] / SCENE[1] / f"orbit_rank_lmb{lam}_seed{seed}"
    return e020_dir(arm, lam, seed)


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS] for arm in ARMS for lam in LAMBDAS}


def complete(data, arm) -> bool:
    return all(r is not None for lam in LAMBDAS for r in data[(arm, lam)])


def gate_threshold() -> float:
    return read_results(OFFICIAL_SCAFFOLD / "results.json")["PSNR"] - G31A_MARGIN


def gate() -> bool | None:
    """G31a: test PSNR of the rank-labelled Scaffold-GS 15K on room >= official - 0.10 dB (None: not finished)."""
    if not (RANK_SCAFFOLD / "results.json").exists():
        return None
    return read_results(RANK_SCAFFOLD / "results.json")["PSNR"] >= gate_threshold()


def comparison(data, test, ref, rng) -> tuple[dict, str]:
    bd = {m: metric_bd(mean_curve(data, ref, LAMBDAS), mean_curve(data, test, LAMBDAS), m) for m in METRICS}
    q = bootstrap(data, test, ref, LAMBDAS, rng)
    return bd, f"| {test} vs {ref} | " + " | ".join(f"{fmt(bd[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |"


def passes(bd) -> bool:
    return all(bd[m] is not None for m in METRICS) and bd["PSNR"] <= H31_PCT and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0


def scaffold_row(label: str, run) -> str:
    if not (run / "results.json").exists():
        return f"| {label} | — | — | — | — | — | — |"
    s = read_results(run / "results.json")
    return (f"| {label} | {s['PSNR']:.3f} | {s['SSIM']:.4f} | {s['LPIPS']:.4f} | {s['anchors']:,} "
            f"| {100 * relabelled_share(*checkpoint_offsets(run)):.1f}% | {wandb_link(run)} |")


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.set_rank_codec` が自動生成）", "",
             "**段階B0（Scaffold-GS 15K、room、seed 0）**", "",
             "| renderer | PSNR | SSIM | LPIPS | anchors | 順位がslotの番号と違うoffset | W&B |", "|---|---|---|---|---|---|---|",
             scaffold_row("順位のラベル（E031）", RANK_SCAFFOLD), scaffold_row("公式（E000）", OFFICIAL_SCAFFOLD), ""]
    g = gate()
    if g is None:
        return "\n".join(lines + ["- G31a：段階B0の結果待ち", ""]) + "\n"
    lines += [f"- G31a（テストPSNR ≥ {gate_threshold():.3f} dB）：" + ("成立 → 段階Bへ" if g else "**不成立** → 段階Bは回さない"), ""]
    if not g:
        return "\n".join(lines) + "\n"
    data = cells()
    lines += ["**段階B（コーデック30K）**", "",
              "| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | anchors | mask bits/anchor | mask % | offset % | 特徴 % |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        for arm in ARMS:
            runs = [r for r in data[(arm, lam)] if r]
            if not runs:
                lines.append(f"| {lam} | {arm} | 0/{len(SEEDS)} |  |  |  |  |  |  |  |  |  |")
                continue
            st = [mask_stats(r) for r in runs]
            mean = lambda key, rows: np.mean([r[key] for r in rows])
            feat = np.mean([100 * ledger(r)["feat"] / ledger(r)["total"] for r in runs])
            lines.append(f"| {lam} | {arm} | {len(runs)}/{len(SEEDS)} | {mean('PSNR', runs):.3f} | {mean('SSIM', runs):.4f} "
                         f"| {mean('LPIPS', runs):.4f} | {mean('bytes', runs):,.0f} | {mean('anchors', runs):,.0f} "
                         f"| {mean('mask_bits_per_anchor', st):.2f} | {mean('mask_share', st):.2f} | {mean('offset_share', st):.2f} "
                         f"| {feat:.2f} |")
    lines.append("")
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    if not (complete(data, "OR") and complete(data, "O3")):
        return "\n".join(lines + ["- H31：ORの6 runが揃ってから（事前規則）", ""]) + "\n"
    bd, row = comparison(data, "OR", "O3", np.random.default_rng(0))
    h31 = passes(bd)
    lines += header + [row, "",
                       f"- H31（OR vs O3：PSNR BD ≤ {H31_PCT:g}%、SSIM・LPIPS ≤ 0）：{'**成立**' if h31 else '**不成立**'}"]
    if complete(data, "O0"):
        lines += ["", "記述（判定に使わない。ブートストラップの乱数はseed 2）：", "", *header,
                  comparison(data, "OR", "O0", np.random.default_rng(2))[1]]
    return "\n".join(lines + [""]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", action="store_true", help="only check G31a (exit 0 holds / 1 fails / 2 missing)")
    args = parser.parse_args(argv)
    if args.gate:
        g = gate()
        print(f"[set_rank_codec] G31a: {'missing' if g is None else 'holds' if g else 'fails'}", flush=True)
        return 2 if g is None else 0 if g else 1
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
