"""E015 tables (Set-T with symmetry-breaking offset initialisation) on playroom.

Stage A: the slot-free Scaffold-GS 15K with o_k ~ U[-1/2, 1/2]^3 (scaffold15k_set_uniform) against
the official one and E014's zero-initialised one, with the gate G15a.
Stage B: the codec stage from that checkpoint, S1u (slot-free renderer) and S2u (+ canonical
slot order), against the official float O0 (E012, 3 seeds): H15 on S2u vs O0 as soon as the six
S2u runs exist, the decomposition once all twelve do. Rules: docs/experiments/E015_set_uniform_init.md.

    python -m gsclab.analysis.set_init            # update the note
    python -m gsclab.analysis.set_init --gate     # exit 0 if G15a holds, 1 if not, 2 if Stage A is missing
"""
import argparse
import sys

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, read_results, replace_block
from .orbit_training import LAMBDAS, SCENE, point
from . import set_training as e014

NOTE = NOTES / "E015_set_uniform_init.md"
SCAFFOLD = OUTPUTS / "scaffold15k_set_uniform" / SCENE[0] / SCENE[1]
G15A_PSNR = 30.944                      # official Scaffold-GS 15K test PSNR 31.044 − 0.10 dB (pre-registered)
ARMS = {"S1u": "_render", "S2u": "_canonical"}
SEEDS = {"O0": e014.SEEDS["O0"], "S1u": (0, 1), "S2u": (0, 1), "S1": e014.SEEDS["S1"], "S2": e014.SEEDS["S2"]}


def run_dir(arm: str, lam: str, seed: int):
    if arm in ARMS:
        return OUTPUTS / "E015" / SCENE[0] / SCENE[1] / f"set_lmb{lam}{ARMS[arm]}_seed{seed}"
    return e014.run_dir(arm, lam, seed)


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS[arm]] for arm in SEEDS for lam in LAMBDAS}


def gate() -> bool | None:
    """G15a: test PSNR of the uniform-initialised slot-free Scaffold-GS 15K ≥ G15A_PSNR (None: not run yet)."""
    if not (SCAFFOLD / "results.json").exists():
        return None
    return read_results(SCAFFOLD / "results.json")["PSNR"] >= G15A_PSNR


def done(data, arms) -> bool:
    return all(r is not None for arm in arms for lam in LAMBDAS for r in data[(arm, lam)])


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.set_init` が自動生成）", "", "**段階A（Scaffold-GS 15K、playroom、seed 0）**", ""]
    lines += e014.scaffold_line("slot無し＋uniform初期化（E015）", SCAFFOLD)
    lines += e014.scaffold_line("slot無し＋0初期化（E014）", e014.SCAFFOLD)
    lines += e014.scaffold_line("公式", e014.OFFICIAL_SCAFFOLD)
    g = gate()
    if g is None:
        return "\n".join(lines + ["- G15a：段階Aの結果待ち", ""]) + "\n"
    lines += [f"- G15a（テストPSNR ≥ {G15A_PSNR:.3f} dB）：{'成立 → 段階Bへ' if g else '不成立 → 段階Bは回さない'}", ""]
    if not g:
        return "\n".join(lines) + "\n"
    data = cells()
    lines += ["**段階B（コーデック30K）**", ""] + e014.arm_rows(data, ("O0", "S1u", "S2u"), SEEDS)
    if not done(data, ("O0", "S2u")):
        return "\n".join(lines + ["- H15：S2uの6 runが揃ってから（事前規則）", ""]) + "\n"
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    bd, q = e014.compare(data, "S2u", "O0", SEEDS, np.random.default_rng(0))
    h15, small = e014.set_rule(bd, q)
    lines += header + [e014.comparison_row("S2u vs O0", bd, q), "",
                       f"- H15（S2u vs O0：PSNR BD ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：{'成立' if h15 else '不成立'}",
                       "- 判定：" + ("**Set-T（uniform初期化）をG3へ**" if h15 else
                                    "**小さい改善**（Orbit-Tとの組み合わせを別ノートで設計）" if small else
                                    "**この形のSet-Tはno-go**（分解は12 runが揃ってから下に出す）"), ""]
    if not done(data, SEEDS):
        return "\n".join(lines + ["- 分解（記述）：12 runとE014のS1・S2が揃ってから", ""]) + "\n"
    rng = np.random.default_rng(1)
    lines += ["分解（記述、判定には使わない）：", ""] + header
    for test, ref in (("S1u", "O0"), ("S2u", "S1u"), ("S1u", "S1"), ("S2u", "S2")):
        lines.append(e014.comparison_row(f"{test} vs {ref}", *e014.compare(data, test, ref, SEEDS, rng)))
    return "\n".join(lines + [""]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gate", action="store_true", help="only check G15a (exit 0 holds / 1 fails / 2 missing)")
    args = parser.parse_args(argv)
    if args.gate:
        g = gate()
        print(f"[set_init] G15a: {'missing' if g is None else 'holds' if g else 'fails'}", flush=True)
        return 2 if g is None else 0 if g else 1
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
