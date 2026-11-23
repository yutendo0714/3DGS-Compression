"""E039 tables: O3 (Orbit-T) with seed 1 against seed 0 (E023) on the theme's development scenes, the null difference
the pilots' BD-rates and E043's two-seed reading are read against (descriptive; docs/experiments/E039_o3_seed_reference.md).
Also descriptive: per point, the latent channels' bytes of the two seeds and the feature stream's difference
(gsclab.analysis.latent_use).

    python -m gsclab.analysis.o3_seed_reference
"""
from ..paths import OUTPUTS, ROOT
from . import latent_use
from .baselines import NOTES, replace_block
from .feature_slices import average_curve
from .heldout import LAMBDAS, fmt, run_dir as e023_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E039_o3_seed_reference.md"
DATASET = "mipnerf360"
SCENES = ("counter", "kitchen", "bonsai")
SEEDS = (0, 1)
PAIRS = ((1, 0),)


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
    head = "、".join(f"seed {seed}：{n}/9 run" for seed, n in done.items())
    lines = [f"### 集計（`python -m gsclab.analysis.o3_seed_reference` が自動生成。O3 {head}）", "",
             "| シーン | λ | " + " | ".join(f"seed {seed}：PSNR / MB" for seed in SEEDS) + " | "
             + " | ".join(f"サイズ s{seed}/s0 − 1 | ΔPSNR s{seed} − s0 dB" for seed in SEEDS[1:]) + " |",
             "|---|---|" + "---|" * (len(SEEDS) + 2 * len(SEEDS[1:]))]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            points = [data[(seed, s)][j] for seed in SEEDS]
            a = points[0]
            diff = lambda x: (f"{100 * (x['bytes'] / a['bytes'] - 1):+.2f}% | {x['PSNR'] - a['PSNR']:+.3f}"  # noqa: E731
                              if a and x else "— | —")
            lines.append(f"| {s} | {lam} | " + " | ".join(cell(p) for p in points) + " | "
                         + " | ".join(diff(p) for p in points[1:]) + " |")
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
        lines.append("- BD-rate：seed 1の9 runが揃ってから")
    latent = []
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            a, b = data[(0, s)][j], data[(1, s)][j]
            if not (a and b):
                continue
            c0, c1 = (latent_use.channels(run_dir(s, seed, lam)) for seed in (0, 1))
            latent.append(f"| {s} | {lam} | {latent_use.kb(c0)} | {latent_use.kb(c1)} | "
                          f"{latent_use.collapsed(c0)} → {latent_use.collapsed(c1)} | {(b['feat'] - a['feat']) / 1000:+.1f} |")
    if latent:
        lines += ["", "latentのチャネル（記述。潰れたチャネル：1 KB未満）：", "",
                  "| シーン | λ | seed 0のlatent（KB、ch 0〜3） | seed 1 | 潰れたch s0 → s1 | 特徴の差 s1 − s0（KB） |",
                  "|---|---|---|---|---|---|", *latent]
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
