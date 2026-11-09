"""E017 tables (Set-T with the renderer swapped at the codec stage) on playroom.

Both arms start from the official Scaffold-GS 15K (the anchors of O0); the slot-free head is
distilled from the official slot MLPs when the checkpoint is loaded (gsclab.models.cosa_set).
Stage A: S2o (canonical order) at λ = 0.004, seed 0, against the gate G17a. Stage B: S2o and S1o
(renderer only) at three rates and two seeds; H17 on S2o vs O0 (E012, 3 seeds) as soon as the
six S2o runs exist, the decomposition once all twelve (and E014's S1/S2) do.
Rules: docs/experiments/E017_set_swap.md.

    python -m gsclab.analysis.set_swap            # update the note
    python -m gsclab.analysis.set_swap --gate     # exit 0 if G17a holds, 1 if not, 2 if Stage A is missing
"""
import argparse
import sys

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_training import LAMBDAS, SCENE, point
from . import set_training as e014

NOTE = NOTES / "E017_set_swap.md"
G17A_PSNR = 30.802                     # O0's 3-seed mean at λ = 0.004 (30.902 dB) − 0.10 dB (pre-registered)
GATE_RUN = ("S2o", "0.004", 0)
ARMS = {"S1o": "_render", "S2o": "_canonical"}
SEEDS = {"O0": e014.SEEDS["O0"], "S1o": (0, 1), "S2o": (0, 1), "S1": e014.SEEDS["S1"], "S2": e014.SEEDS["S2"]}


def run_dir(arm: str, lam: str, seed: int):
    if arm in ARMS:
        return OUTPUTS / "E017" / SCENE[0] / SCENE[1] / f"set_lmb{lam}{ARMS[arm]}_seed{seed}"
    return e014.run_dir(arm, lam, seed)


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS[arm]] for arm in SEEDS for lam in LAMBDAS}


def gate() -> bool | None:
    """G17a: test PSNR of S2o at λ = 0.004, seed 0 ≥ G17A_PSNR (None: not run yet)."""
    run = point(run_dir(*GATE_RUN))
    return None if run is None else run["PSNR"] >= G17A_PSNR


def done(data, arms) -> bool:
    return all(r is not None for arm in arms for lam in LAMBDAS for r in data[(arm, lam)])


def table() -> str:
    data = cells()
    lines = ["### 集計（`python -m gsclab.analysis.set_swap` が自動生成）", ""]
    g = gate()
    if g is None:
        return "\n".join(lines + ["- G17a：段階A（S2o、λ=0.004、seed 0）の結果待ち", ""]) + "\n"
    gate_run = point(run_dir(*GATE_RUN))
    lines += [f"段階A：S2o（λ=0.004、seed 0）PSNR {gate_run['PSNR']:.3f}、SSIM {gate_run['SSIM']:.4f}、LPIPS {gate_run['LPIPS']:.4f}、"
              f"{gate_run['bytes']:,} B、{gate_run['anchors']:,} anchors", "",
              f"- G17a（PSNR ≥ {G17A_PSNR:.3f} dB）：{'成立 → 段階Bへ' if g else '不成立 → 段階Bは回さない'}", ""]
    lines += e014.arm_rows(data, ("O0", "S1o", "S2o"), SEEDS)
    if not g:
        return "\n".join(lines) + "\n"
    if not done(data, ("O0", "S2o")):
        return "\n".join(lines + ["- H17：S2oの6 runが揃ってから（事前規則）", ""]) + "\n"
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    bd, q = e014.compare(data, "S2o", "O0", SEEDS, np.random.default_rng(0))
    h17, small = e014.set_rule(bd, q)
    lines += header + [e014.comparison_row("S2o vs O0", bd, q), "",
                       f"- H17（S2o vs O0：PSNR BD ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：{'成立' if h17 else '不成立'}",
                       "- 判定：" + ("**Set-T（コーデックの段でrendererを差し替える形）をG3へ**" if h17 else
                                    "**小さい改善**（Orbit-Tとの組み合わせを別ノートで設計）" if small else
                                    "**この形のSet-Tはno-go**（分解は12 runが揃ってから下に出す）"), ""]
    if not done(data, SEEDS):
        return "\n".join(lines + ["- 分解（記述）：12 runが揃ってから", ""]) + "\n"
    rng = np.random.default_rng(1)
    lines += ["分解（記述、判定には使わない）：", ""] + header
    for test, ref in (("S1o", "O0"), ("S2o", "S1o"), ("S1o", "S1"), ("S2o", "S2")):
        lines.append(e014.comparison_row(f"{test} vs {ref}", *e014.compare(data, test, ref, SEEDS, rng)))
    return "\n".join(lines + [""]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", action="store_true", help="only check G17a (exit 0 holds / 1 fails / 2 missing)")
    args = parser.parse_args(argv)
    if args.gate:
        g = gate()
        print(f"[set_swap] G17a: {'missing' if g is None else 'holds' if g else 'fails'}", flush=True)
        return 2 if g is None else 0 if g else 1
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
