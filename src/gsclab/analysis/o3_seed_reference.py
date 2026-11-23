"""E039 tables: O3 (Orbit-T) with seeds 1 and 2 against seed 0 (E023) on the theme's development scenes, the null
differences the pilots' BD-rates are read against (descriptive; docs/experiments/E039_o3_seed_reference.md).

    python -m gsclab.analysis.o3_seed_reference
"""
from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .feature_slices import average_curve
from .heldout import LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E039_o3_seed_reference.md"
DATASET = "mipnerf360"
SCENES = ("counter", "kitchen", "bonsai")
SEEDS = (0, 1, 2)
PAIRS = ((1, 0), (2, 0), (2, 1))


def run_dir(scene: str, seed: int, lam: str):
    if seed == 0:
        return e023_dir(DATASET, scene, "O3", lam)
    return OUTPUTS / "E039" / DATASET / scene / f"orbit_lmb{lam}_rotsteps_seed{seed}"


def curves() -> dict:
    return {(seed, s): [point(run_dir(s, seed, lam)) for lam in LAMBDAS[DATASET]] for seed in SEEDS for s in SCENES}


def table() -> str:
    data = curves()
    done = {seed: sum(p is not None for s in SCENES for p in data[(seed, s)]) for seed in SEEDS[1:]}
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = [f"### 集計（`python -m gsclab.analysis.o3_seed_reference` が自動生成。O3 seed 1：{done[1]}/9 run、"
             f"seed 2：{done[2]}/9 run）", "",
             "| シーン | λ | seed 0：PSNR / MB | seed 1：PSNR / MB | seed 2：PSNR / MB | サイズ s1/s0 − 1 | ΔPSNR s1 − s0 dB "
             "| サイズ s2/s0 − 1 | ΔPSNR s2 − s0 dB |", "|---|---|---|---|---|---|---|---|---|"]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            a, b, c = (data[(seed, s)][j] for seed in SEEDS)
            diff = lambda x: (f"{100 * (x['bytes'] / a['bytes'] - 1):+.2f}% | {x['PSNR'] - a['PSNR']:+.3f}"  # noqa: E731
                              if a and x else "— | —")
            lines.append(f"| {s} | {lam} | {cell(a)} | {cell(b)} | {cell(c)} | {diff(b)} | {diff(c)} |")
    lines.append("")
    rows = []
    for test, ref in PAIRS:
        if not all(p is not None for seed in (test, ref) for s in SCENES for p in data[(seed, s)]):
            continue
        both = average_curve(data, ref, SCENES), average_curve(data, test, SCENES)
        rows.append(f"| seed {test} vs seed {ref}（3シーンの平均曲線） | "
                    + " | ".join(fmt(metric_bd(both[0], both[1], m)) for m in METRICS) + " |")
        for s in SCENES:
            one = average_curve(data, ref, [s]), average_curve(data, test, [s])
            rows.append(f"| 　{s} | " + " | ".join(fmt(metric_bd(one[0], one[1], m)) for m in METRICS) + " |")
    if rows:
        lines += ["| 比較（O3、seedだけが違う） | PSNR | SSIM | LPIPS |", "|---|---|---|---|", *rows]
    else:
        lines.append("- BD-rate：そのseedの9 runが揃ってから")
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
