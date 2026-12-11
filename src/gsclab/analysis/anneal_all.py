"""E053 (docs/experiments/E053_anneal_all_arms.md): every new-theme arm's development runs continued with E052's A
stage (gsclab.anneal_run: 2,500 iterations, every learning rate annealed to 1/100, Adam kept, the source's seed).
Lists the queue's jobs and writes the note's results block (descriptive; no verdict):
  R1 each arm after the anneal against its own 30,000 iterations;
  R2 arm comparisons after the anneal, next to the same comparisons at 30,000 iterations;
  R3 the same arm's seed 1 against seed 0, at 30,000 iterations and after the anneal;
  R4 the stream bytes the anneal changes.
Matched size: dPSNR - k * ln(size ratio), k the local slope of the reference arm's curve at the same stage (its
scene and seed; `two_seeds.slopes`); R1 and R3 use the arm's own 30,000-iteration curve and its seed-0 curve.
Part b (the arms whose 18 runs finished after part a's queue was set: OS and OSD, E037 and E043 part c) is read the
same way; OSD vs OS is a dictionary pair (queue scripts/train/queue_E053b.sh). Part c (E051's GDb and GMb, the GD and
GM forms with the shared block learned at seed 1) likewise: GDb vs GMb is a dictionary pair, and GDb vs GD and GMb vs
GM (the two shared blocks of one form; E051's H51-P after the anneal) are descriptive pairs added with part c
(queue scripts/train/queue_E053c.sh).

    python -m gsclab.analysis.anneal_all           # write the results block
    python -m gsclab.analysis.anneal_all --jobs    # the queue's jobs: arm scene lambda seed source output
"""
import argparse
import json
import math

import numpy as np

from ..paths import OUTPUTS, ROOT
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd, point
from .rd import bd_psnr

NOTE = NOTES / "E053_anneal_all_arms.md"
EXP = "E053"
SUFFIX = "_anneal"
ARMS = ("O3", "P", "PD", "GM", "GD", "GDN", "G", "OD", "O0")          # the queue's order (part a)
PART_B = ("OS", "OSD")                                                 # part b's queue order (queue_E053b.sh)
PART_C = ("GDb", "GMb")                                                # part c's queue order (queue_E053c.sh)
ALL_ARMS = ARMS + PART_B + PART_C
LAMBDAS = ts.LAMBDAS[ts.DATASET]                                       # rate order of the curves
QUEUE_LAMBDAS = ("0.002", "0.008", "0.0006")
DICTIONARY_PAIRS = (("PD", "P"), ("GD", "GM"), ("GDN", "GM"), ("OD", "O3"), ("OSD", "OS"), ("GDb", "GMb"))
OTHER_PAIRS = (("GM", "G"), ("GDb", "GD"), ("GMb", "GM"))
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "offset_mask", "geom",
           "entropy_model")
E052_A = OUTPUTS / "E052" / ts.DATASET                                 # E052's A runs (O3, evaluated every 250)


def source(arm: str, scene: str, lam: str, seed: int):
    return ts.run_dir(arm, scene, lam, seed)


def annealed(arm: str, scene: str, lam: str, seed: int):
    return OUTPUTS / EXP / ts.DATASET / scene / (source(arm, scene, lam, seed).name + SUFFIX)


def run(arm: str, scene: str, lam: str, seed: int, stage: str):
    return source(arm, scene, lam, seed) if stage == "30k" else annealed(arm, scene, lam, seed)


def jobs(arms=ARMS):
    """(arm, scene, lambda, seed, source, output) in the queue's order; sources not finished yet are left out."""
    for arm in arms:
        for lam in QUEUE_LAMBDAS:
            for scene in ts.SCENES:
                for seed in ts.SEEDS:
                    src = source(arm, scene, lam, seed)
                    if (src / "results.json").exists() and (src / "checkpoints" / "final.pt").exists():
                        yield arm, scene, lam, seed, src, annealed(arm, scene, lam, seed)


def curve(arm: str, scene: str, seed: int, stage: str) -> list:
    return [point(run(arm, scene, lam, seed, stage)) for lam in LAMBDAS]


def matched(test: dict, ref: dict, k: float) -> float:
    return (test["PSNR"] - ref["PSNR"]) - k * math.log(test["bytes"] / ref["bytes"])


def complete(c: list) -> bool:
    return all(p is not None for p in c)


def gain(arm: str) -> list:
    """R1: the arm after the anneal minus at 30,000 iterations, at each point both exist (k: the arm's own curve)."""
    out = []
    for scene in ts.SCENES:
        for seed in ts.SEEDS:
            base, after = curve(arm, scene, seed, "30k"), curve(arm, scene, seed, "A")
            if not complete(base):
                continue
            k = ts.slopes(base)
            out += [matched(a, b, k[j]) for j, (a, b) in enumerate(zip(after, base)) if a is not None]
    return out


def pair(test: str, ref: str, stage: str, seeds=ts.SEEDS) -> list:
    """R2: test minus ref at one stage, at each point both exist (k: ref's curve at that stage, complete)."""
    out = []
    for scene in ts.SCENES:
        for seed in seeds:
            r, t = curve(ref, scene, seed, stage), curve(test, scene, seed, stage)
            if not complete(r):
                continue
            k = ts.slopes(r)
            out += [matched(b, a, k[j]) for j, (a, b) in enumerate(zip(r, t)) if b is not None]
    return out


def seed_noise(arm: str, stage: str) -> list:
    """R3: seed 1 minus seed 0 of one arm at one stage (k: the arm's seed-0 curve at that stage)."""
    out = []
    for scene in ts.SCENES:
        c0, c1 = curve(arm, scene, 0, stage), curve(arm, scene, 1, stage)
        if not complete(c0):
            continue
        k = ts.slopes(c0)
        out += [matched(b, a, k[j]) for j, (a, b) in enumerate(zip(c0, c1)) if b is not None]
    return out


def average_curve(arm: str, stage: str, seeds=ts.SEEDS) -> list | None:
    curves = [curve(arm, scene, seed, stage) for scene in ts.SCENES for seed in seeds]
    if not all(complete(c) for c in curves):
        return None
    per_scene = [[{k: float(np.mean([curves[i * len(seeds) + s][j][k] for s in range(len(seeds))]))
                   for k in ("bytes", *METRICS)} for j in range(len(LAMBDAS))] for i in range(len(ts.SCENES))]
    return [{k: float(np.mean([c[j][k] for c in per_scene])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMBDAS))]


def bd_cells(test: tuple, ref: tuple, seeds=ts.SEEDS) -> str:
    """BD-rate (PSNR / SSIM / LPIPS) and BD-PSNR of two (arm, stage) average curves, or dashes while incomplete."""
    t, r = average_curve(*test, seeds), average_curve(*ref, seeds)
    if t is None or r is None:
        return "— | —"
    rates = " / ".join(f"{metric_bd(r, t, m):+.2f}%" for m in METRICS)
    psnr = bd_psnr([p["bytes"] for p in r], [p["PSNR"] for p in r], [p["bytes"] for p in t], [p["PSNR"] for p in t])
    return f"{rates} | {psnr:+.3f}"


def summary_cell(values: list) -> str:
    if len(values) < 3:
        return "—" if not values else f"{np.mean(values):+.3f}（{len(values)}点）"
    s = ts.summarise(values)
    seen = "、見える差" if ts.noise_aware(s) else ""
    return (f"{s['mean']:+.3f} ± {s['se']:.3f} dB（{s['n']}点、正 {s['positive']}、drop-oneの最小 "
            f"{s['drop_one_min']:+.3f}{seen}）")


def rms(values: list) -> str:
    return "—" if not values else f"{math.sqrt(sum(v * v for v in values) / len(values)):.3f}（{len(values)}点）"


def count(arm: str) -> tuple[int, int]:
    total = sum(1 for _ in jobs((arm,)))
    done = sum(1 for *_, out in jobs((arm,)) if (out / "results.json").exists())
    return done, total


def streams(arm: str) -> str:
    rows = []
    for arm_, scene, lam, seed, src, out in jobs((arm,)):
        if (out / "ledger.json").exists():
            a, b = (json.loads((d / "ledger.json").read_text()) for d in (out, src))
            rows.append([a.get(k, 0) - b.get(k, 0) for k in (*STREAMS, "total")])
    if not rows:
        return " | ".join("—" for _ in (*STREAMS, "total"))
    return " | ".join(f"{v / 1e3:+.1f}" for v in np.mean(rows, axis=0))


def o3_check() -> str:
    """E053's O3 against E052's A (the same stage with evaluations every 250 iterations): RMS at matched size."""
    out = []
    for scene in ts.SCENES:
        for seed in ts.SEEDS:
            base = curve("O3", scene, seed, "30k")
            k = ts.slopes(base)
            for j, lam in enumerate(LAMBDAS):
                a, b = point(annealed("O3", scene, lam, seed)), point(E052_A / scene / f"warm_lmb{lam}_a_src{seed}")
                if a is not None and b is not None:
                    out.append(matched(a, b, k[j]))
    return rms(out)


def block() -> str:
    counts = {arm: count(arm) for arm in ALL_ARMS}
    lines = ["### 集計（`python -m gsclab.analysis.anneal_all` が自動生成。記述で、判定ではない）", "",
             "runの数（Aの後 / 出発点）：" + "、".join(f"{a} {d}/{t}" for a, (d, t) in counts.items()), "",
             "R1：各系の、Aの後 vs 30,000回（kはその系の30,000回の曲線）：", "",
             "| 系 | 対応のある比べ | BD-rate PSNR / SSIM / LPIPS | BD-PSNR dB |", "|---|---|---|---|"]
    for arm in ALL_ARMS:
        seeds = (0,) if arm == "O0" else ts.SEEDS
        lines.append(f"| {arm} | {summary_cell(gain(arm))} | {bd_cells((arm, 'A'), (arm, '30k'), seeds)} |")
    lines += ["", "R2：系どうしの比べ（30,000回どうしと、Aの後どうし。kは比べる相手の、同じ段の曲線）：", "",
              "| 比べ | 30,000回どうし | Aの後どうし | Aの後のBD-rate PSNR / SSIM / LPIPS | Aの後のBD-PSNR dB |",
              "|---|---|---|---|---|"]
    comparisons = [*DICTIONARY_PAIRS, *OTHER_PAIRS, *((arm, "O3") for arm in ALL_ARMS if arm not in ("O3", "OD", "O0"))]
    for test, ref in comparisons:
        lines.append(f"| {test} vs {ref} | {summary_cell(pair(test, ref, '30k'))} | "
                     f"{summary_cell(pair(test, ref, 'A'))} | {bd_cells((test, 'A'), (ref, 'A'))} |")
    for arm in ALL_ARMS:
        if arm != "O0":
            lines.append(f"| {arm} vs O0（seed 0） | {summary_cell(pair(arm, 'O0', '30k', (0,)))} | "
                         f"{summary_cell(pair(arm, 'O0', 'A', (0,)))} | {bd_cells((arm, 'A'), ('O0', 'A'), (0,))} |")
    lines += ["", "R3：同じ系のseed 1 vs seed 0の、同じサイズでの差のRMS dB（kはseed 0の、同じ段の曲線）：", "",
              "| 系 | 30,000回 | Aの後 |", "|---|---|---|"]
    for arm in ALL_ARMS:
        if arm != "O0":
            lines.append(f"| {arm} | {rms(seed_noise(arm, '30k'))} | {rms(seed_noise(arm, 'A'))} |")
    lines += ["", "R4：Aの後 − 30,000回の、streamごとのバイト（出発点の平均、KB）：", "",
              "| 系 | " + " | ".join(STREAMS) + " | ファイル全体 |", "|---" * (len(STREAMS) + 2) + "|"]
    lines += [f"| {arm} | {streams(arm)} |" for arm in ALL_ARMS]
    lines += ["", f"O3の確認：この実験のO3 vs E052のA（途中の評価のあり・なしだけが違う）の、同じサイズでの差のRMS：{o3_check()}", ""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true", help="print the queue's jobs and exit")
    parser.add_argument("--arms", default=",".join(ARMS))
    args = parser.parse_args(argv)
    if args.jobs:
        for arm, scene, lam, seed, src, out in jobs(tuple(args.arms.split(","))):
            print(arm, scene, lam, seed, src.relative_to(ROOT), out.relative_to(ROOT))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
