"""The theme's development arms with two seeds (E043, and the experiments pre-registered with two seeds, e.g. E044):
where each arm's runs are, their two-seed mean curves and the hypotheses re-judged on them
(rules: docs/experiments/E043_two_seeds.md).

Seed 0 is each experiment's own run; seed 1 is E039 (O3), the experiment's own (SBP of E044, P of E045, G, GM and
GD of E047, PD24 and P24 of E046, AD and A of E048, GDN of E049, GDb and GMb of E051, SBO of E072: pre-registered
with two seeds) or E043 (every other arm). The seed only changes the codec stage; the Scaffold-GS stage and the shared parts (E041,
E045, E046, E047, E049) are seed 0's, except E051's shared parts (GD6b, GM6b), learnt with seed 1.

Besides the BD-rates: BD-PSNR of two arms' mean curves (`bd_psnr`) and the paired comparison of matched points
(`paired`: same scene, rate and codec seed; ΔPSNR minus the reference curve's local slope times the log size ratio),
the noise-aware measures every pre-registration from E051 on reports (docs/experiments/E051_pretrain_seed.md).

    python -m gsclab.analysis.two_seeds                  # update the note
    python -m gsclab.analysis.two_seeds --runs PD 1      # the arm's nine run folders of a seed, in the queues' order
    python -m gsclab.analysis.two_seeds --count PD 0     # how many of them are finished
"""
import argparse
import math

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS, metric_bd, point
from .rd import bd_psnr as _bd_psnr

NOTE = NOTES / "E043_two_seeds.md"
DATASET = "mipnerf360"
SCENES = ("counter", "kitchen", "bonsai")
SEEDS = (0, 1)

# arm -> (experiment of seed 0, run folder name without the seed tag)
ARMS = {
    "O0": ("E023", "float_lmb{lam}"),
    "O3": ("E023", "orbit_lmb{lam}_rotsteps"),
    "OD": ("E033", "orbit_dict_lmb{lam}_rotsteps_d64"),
    "OS": ("E037", "orbit_slices_lmb{lam}_rotsteps_s4"),
    "OSD": ("E037", "orbit_slices_lmb{lam}_rotsteps_s4_d64"),
    "PD": ("E041", "shared_prior_lmb{lam}_ol_d128_pd6"),
    "SB": ("E038", "shared_lmb{lam}_s128"),
    "SBF": ("E042", "shared_film_lmb{lam}_s128f"),
    "SBP": ("E044", "shared_film_lmb{lam}_p128f"),
    "P": ("E045", "shared_prior_lmb{lam}_ol_p6"),
    "G": ("E047", "orbit_geo_lmb{lam}_rotsteps_g32"),
    "GM": ("E047", "orbit_geo_lmb{lam}_rotsteps_gm6"),
    "GD": ("E047", "orbit_geo_lmb{lam}_rotsteps_gd6"),
    "PD24": ("E046", "shared_prior_lmb{lam}_ol_d128_pd24"),
    "P24": ("E046", "shared_prior_lmb{lam}_ol_p24"),
    "AD": ("E048", "dict_prior_lmb{lam}_ol_ad6"),
    "A": ("E048", "dict_prior_lmb{lam}_ol_a6"),
    "GDN": ("E049", "orbit_geo_lmb{lam}_rotsteps_gdn6"),
    "GDb": ("E051", "orbit_geo_lmb{lam}_rotsteps_gd6b"),
    "GMb": ("E051", "orbit_geo_lmb{lam}_rotsteps_gm6b"),
    "SBO": ("E072", "shared_film_own_lmb{lam}_s128fo"),
}
SEED1 = {"O3": "E039", "SBP": "E044", "P": "E045",       # every other arm's seed 1 is in E043
         "G": "E047", "GM": "E047", "GD": "E047", "PD24": "E046", "P24": "E046", "AD": "E048", "A": "E048",
         "GDN": "E049", "GDb": "E051", "GMb": "E051", "SBO": "E072"}
QUEUE_LAMBDAS = ("0.002", "0.008", "0.0006")             # the order the queues run the rates in
# hypothesis -> (test arm, reference arm, PSNR BD threshold in %, also require SSIM and LPIPS BD <= 0)
HYPOTHESES = {
    "H33": ("OD", "O3", -1.0, True),
    "H37-S": ("OS", "O3", -1.0, True),
    "H37-D": ("OSD", "OS", -0.5, True),
    "H41": ("PD", "O3", -1.0, True),
    "H38": ("SB", "O0", 1.0, False),
    "H42": ("SBF", "O0", 1.0, False),
}


def run_dir(arm: str, scene: str, lam: str, seed: int):
    exp, name = ARMS[arm]
    if seed != 0:
        exp = SEED1.get(arm, "E043")
    return OUTPUTS / exp / DATASET / scene / f"{name.format(lam=lam)}_seed{seed}"


def runs(arm: str, seed: int) -> list:
    """The arm's nine run folders of `seed`, in the queues' order (rate, then scene)."""
    return [run_dir(arm, scene, lam, seed) for lam in QUEUE_LAMBDAS for scene in SCENES]


def points(arm: str, scene: str, seed: int) -> list:
    return [point(run_dir(arm, scene, lam, seed)) for lam in LAMBDAS[DATASET]]


def mean_points(arm: str, scene: str, seeds=SEEDS) -> list | None:
    """The scene's curve with each point averaged over `seeds` (bytes and metrics), or None while one is missing."""
    runs = [points(arm, scene, seed) for seed in seeds]
    if any(p is None for curve in runs for p in curve):
        return None
    return [{k: float(np.mean([curve[j][k] for curve in runs])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMBDAS[DATASET]))]


def average_curve(arm: str, scenes=SCENES, seeds=SEEDS) -> list | None:
    """The scenes' average of the seed-mean curves, or None while a run is missing."""
    curves = [mean_points(arm, s, seeds) for s in scenes]
    if any(c is None for c in curves):
        return None
    return [{k: float(np.mean([c[j][k] for c in curves])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMBDAS[DATASET]))]


def bd(test: str, reference: str, scenes=SCENES, seeds=SEEDS) -> dict | None:
    ref, new = average_curve(reference, scenes, seeds), average_curve(test, scenes, seeds)
    if ref is None or new is None:
        return None
    return {m: metric_bd(ref, new, m) for m in METRICS}


def bd_psnr(test: str, reference: str, scenes=SCENES, seeds=SEEDS, reference_seeds=None) -> float | None:
    """BD-PSNR (dB, PCHIP) of `test`'s mean curve over `seeds` against `reference`'s over `reference_seeds` (default:
    the same seeds), or None while a run is missing."""
    ref = average_curve(reference, scenes, seeds if reference_seeds is None else reference_seeds)
    new = average_curve(test, scenes, seeds)
    if ref is None or new is None:
        return None
    return _bd_psnr([p["bytes"] for p in ref], [p["PSNR"] for p in ref], [p["bytes"] for p in new],
                    [p["PSNR"] for p in new])


def slopes(curve: list) -> list:
    """dPSNR / d ln(bytes) at each point of a curve in rate order: the adjacent segment's slope at the two ends, the
    mean of both sides' slopes inside."""
    x = [math.log(p["bytes"]) for p in curve]
    y = [p["PSNR"] for p in curve]
    s = [(y[j + 1] - y[j]) / (x[j + 1] - x[j]) for j in range(len(curve) - 1)]
    return [s[0], *(0.5 * (a + b) for a, b in zip(s, s[1:])), s[-1]]


def matched_differences(test_curve: list, reference_curve: list) -> list:
    """Per point of two curves of one scene and seed: (PSNR_test − PSNR_ref) − k · ln(bytes_test / bytes_ref), k the
    reference curve's local slope there (the size difference converted into PSNR along the reference curve)."""
    k = slopes(reference_curve)
    return [(t["PSNR"] - r["PSNR"]) - kj * math.log(t["bytes"] / r["bytes"])
            for t, r, kj in zip(test_curve, reference_curve, k)]


def summarise(values) -> dict:
    """Mean, standard error, t, the positive count and the smallest mean left when any one value is dropped."""
    d = np.asarray(values, dtype=float)
    n = len(d)
    mean = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    drop_one = float(((d.sum() - d) / (n - 1)).min()) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "t": mean / se if se > 0 else float("nan"),
            "positive": int((d > 0).sum()), "drop_one_min": drop_one}


def paired(test: str, reference: str, scenes=SCENES, seeds=SEEDS, reference_seeds=None) -> dict | None:
    """The paired comparison of matched points: every scene and rate, `test`'s seed seeds[i] against `reference`'s
    reference_seeds[i] (default: the same seed), summarised by `summarise` (plus the values), or None while a run
    is missing. Points of one seed (shared initialisation across scenes) or of one scene (shared Scaffold-GS stage)
    are not independent, so the SE is on the small side."""
    reference_seeds = seeds if reference_seeds is None else reference_seeds
    values = []
    for s in scenes:
        for seed, ref_seed in zip(seeds, reference_seeds):
            t, r = points(test, s, seed), points(reference, s, ref_seed)
            if any(p is None for p in (*t, *r)):
                return None
            values += matched_differences(t, r)
    return {**summarise(values), "values": values}


def noise_aware(summary: dict | None) -> bool:
    """The noise-aware condition pre-registered from E051 on: mean > 2 SE and the mean stays > 0 without any one
    point."""
    return bool(summary) and summary["mean"] > 2 * summary["se"] and summary["drop_one_min"] > 0


def holds(values: dict, threshold: float, quality: bool) -> bool:
    if any(values[m] is None for m in METRICS):
        return False
    ok = values["PSNR"] <= threshold
    return ok and (values["SSIM"] <= 0 and values["LPIPS"] <= 0 if quality else True)


def count(arm: str, seed: int) -> int:
    return sum(p is not None for s in SCENES for p in points(arm, s, seed))


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.two_seeds` が自動生成。開発用の3シーン × 3レート）", "",
             "| 系 | seed 0 | seed 1 |", "|---|---|---|"]
    for arm in ARMS:
        lines.append(f"| {arm} | {count(arm, 0)}/9 | {count(arm, 1)}/9 |")
    lines += ["", "| 仮説 | 比較 | 基準（PSNR BD） | seed 0：PSNR / SSIM / LPIPS | seed 1 | 2 seedの平均曲線 | 2 seedの判定 |",
              "|---|---|---|---|---|---|---|"]
    for name, (test, ref, threshold, quality) in HYPOTHESES.items():
        cells = []
        for seeds in ((0,), (1,), SEEDS):
            values = bd(test, ref, seeds=seeds)
            cells.append(" / ".join(fmt(values[m]) for m in METRICS) if values else "—")
        both = bd(test, ref)
        verdict = ("**成立**" if holds(both, threshold, quality) else "**不成立**") if both else "揃ってから"
        rule = f"≤ {threshold:+g}%" + ("、SSIM・LPIPS ≤ 0" if quality else "")
        lines.append(f"| {name} | {test} vs {ref} | {rule} | {cells[0]} | {cells[1]} | {cells[2]} | {verdict} |")
    return "\n".join(lines + [""]) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs=2, metavar=("ARM", "SEED"), help="print the arm's run folders of a seed")
    parser.add_argument("--count", nargs=2, metavar=("ARM", "SEED"), help="print how many of them are finished")
    args = parser.parse_args(argv)
    if args.runs:
        print("\n".join(str(path.relative_to(ROOT)) for path in runs(args.runs[0], int(args.runs[1]))))
    elif args.count:
        print(count(args.count[0], int(args.count[1])))
    else:
        replace_block(NOTE, table())
        print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
