"""E040 tables: procedure W (warm-start screen) against Orbit-T's full-training gain on playroom.

C = the official float run (O0) continued for K = 5,000 iterations, T = O3 started from the same state at Q = I,
C' (Ccam1) = C with the camera-order seed 1. Sources: the O0 runs of seeds 1 and 2 (E011, E012).
H40-T: BD(T vs C), PSNR, mean of the two source seeds <= -7.0 %; H40-N: |BD(C' vs C)| <= 2.0 %; once all fifteen
runs exist. Rules: docs/experiments/E040_warmstart_screen.md.

    python -m gsclab.analysis.warmstart_screen
"""
import json

import torch

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .heldout import fmt
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E040_warmstart_screen.md"
PLAYROOM = OUTPUTS / "E040" / "deep_blending" / "playroom"
LAMBDAS = ("0.001", "0.004", "0.016")
SEEDS = (1, 2)
K = 5000
H40_T, H40_N = -7.0, 2.0
SOURCES = {(1, "0.004"): OUTPUTS / "E011" / "deep_blending" / "playroom" / "float_lmb0.004_seed1",
           **{(s, lam): OUTPUTS / "E012" / "deep_blending" / "playroom" / f"float_lmb{lam}_seed{s}"
              for s in SEEDS for lam in LAMBDAS if (s, lam) != (1, "0.004")}}


def run_dir(seed: int, lam: str, arm: str):
    """arm: C, T, Ccam1 (the screen), O0 (the source) or O3 (the full-training Orbit-T run of that seed, E012)."""
    if arm == "O0":
        return SOURCES[(seed, lam)]
    if arm == "O3":
        return OUTPUTS / "E012" / "deep_blending" / "playroom" / f"orbit_lmb{lam}_rotsteps_seed{seed}"
    return PLAYROOM / f"warm_lmb{lam}_{arm}_src{seed}_k{K}"


def curve(seed: int, arm: str) -> list[dict] | None:
    points = [point(run_dir(seed, lam, arm)) for lam in LAMBDAS]
    return points if all(points) else None


def bds(ref, test) -> dict:
    return {m: (metric_bd(ref, test, m) if ref and test else None) for m in METRICS}


def gauge(run) -> str:
    """|A - A^T| (Frobenius) and the range of the channel log-steps of a T run's final state."""
    path = run / "checkpoints" / "final.pt"
    if not path.exists():
        return "—"
    state = torch.load(path, map_location="cpu", weights_only=False)["model_state"]
    a, s = state["orbit_generator"], state["orbit_log_channel_scale"]
    return f"{float((a - a.T).norm()):.3f} / {float(s.min()):+.2f}〜{float(s.max()):+.2f}"


def feat_kb(p) -> str:
    return f"{p['feat'] / 1e3:.1f}" if p else "—"


def table() -> str:
    cells = {(s, lam, arm): point(run_dir(s, lam, arm)) for s in SEEDS for lam in LAMBDAS
             for arm in ("O0", "O3", "C", "T", "Ccam1")}
    done = sum(cells[(s, lam, arm)] is not None for s in SEEDS for lam in LAMBDAS for arm in ("C", "T")) \
        + sum(cells[(1, lam, "Ccam1")] is not None for lam in LAMBDAS)
    if done == 0:
        return "（runがまだない）\n"
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"### 集計（`python -m gsclab.analysis.warmstart_screen` が自動生成。{done}/15 run）", "",
             "| 出発点のseed | λ | O0（出発点、30K）：PSNR / MB | C（K = 5,000） | T | C′ | サイズ T/C − 1 | ΔPSNR T − C dB | "
             "特徴 C / T KB | Tの回転・ステップ（‖A − Aᵀ‖ / log s） |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        for lam in LAMBDAS:
            o0, c, t, c2 = (cells[(s, lam, a)] for a in ("O0", "C", "T", "Ccam1"))
            diff = (f"{100 * (t['bytes'] / c['bytes'] - 1):+.2f}% | {t['PSNR'] - c['PSNR']:+.3f}" if c and t else "— | —")
            lines.append(f"| {s} | {lam} | {cell(o0)} | {cell(c)} | {cell(t)} | {cell(c2) if s == 1 else '（なし）'} | "
                         f"{diff} | {feat_kb(c)} / {feat_kb(t)} | {gauge(run_dir(s, lam, 'T'))} |")
    lines += ["", "| 比較（playroomの3点の曲線） | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    screen = {}
    for s in SEEDS:
        screen[s] = bds(curve(s, "C"), curve(s, "T"))
        full = bds(curve(s, "O0"), curve(s, "O3"))
        moved = bds(curve(s, "O0"), curve(s, "C"))
        lines += [f"| 選別：T vs C（出発点seed {s}） | " + " | ".join(fmt(screen[s][m]) for m in METRICS) + " |",
                  f"| 参考：学習の全体のO3 vs O0（seed {s}、E011・E012） | " + " | ".join(fmt(full[m]) for m in METRICS) + " |",
                  f"| 参考：C vs 出発点（seed {s}、続けた分の動き） | " + " | ".join(fmt(moved[m]) for m in METRICS) + " |"]
    null = bds(curve(1, "C"), curve(1, "Ccam1"))
    lines.append("| 雑音：C′ vs C（出発点seed 1） | " + " | ".join(fmt(null[m]) for m in METRICS) + " |")
    lines.append("")
    if done < 15:
        return "\n".join(lines + ["- H40：15 runが揃ってから（事前規則）", ""]) + "\n"
    mean_t = (screen[1]["PSNR"] + screen[2]["PSNR"]) / 2 if None not in (screen[1]["PSNR"], screen[2]["PSNR"]) else None
    ok_t = mean_t is not None and mean_t <= H40_T
    ok_n = null["PSNR"] is not None and abs(null["PSNR"]) <= H40_N
    lines += [f"- H40-T（T vs CのPSNR BD、2つの出発点の平均 ≤ {H40_T:g}%）：{fmt(mean_t)} → {'**成立**' if ok_t else '**不成立**'}",
              f"- H40-N（|C′ vs CのPSNR BD| ≤ {H40_N:g}%）：{fmt(null['PSNR'])} → {'**成立**' if ok_n else '**不成立**'}", ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
