"""E039 tables: O3 (Orbit-T) with seed 1 against seed 0 (E023) on the theme's development scenes, the null difference
the pilots' BD-rates are read against (descriptive; docs/experiments/E039_o3_seed_reference.md).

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


def run_dir(scene: str, arm: str, lam: str):
    if arm == "O3s1":
        return OUTPUTS / "E039" / DATASET / scene / f"orbit_lmb{lam}_rotsteps_seed1"
    return e023_dir(DATASET, scene, "O3", lam)


def curves() -> dict:
    return {(arm, s): [point(run_dir(s, arm, lam)) for lam in LAMBDAS[DATASET]] for arm in ("O3", "O3s1") for s in SCENES}


def table() -> str:
    data = curves()
    done = sum(p is not None for s in SCENES for p in data[("O3s1", s)])
    lines = [f"### 集計（`python -m gsclab.analysis.o3_seed_reference` が自動生成。O3 seed 1：{done}/9 run）", "",
             "| シーン | λ | seed 0：PSNR / MB | seed 1：PSNR / MB | サイズ s1/s0 − 1 | ΔPSNR dB |", "|---|---|---|---|---|---|"]
    for s in SCENES:
        for j, lam in enumerate(LAMBDAS[DATASET]):
            a, b = data[("O3", s)][j], data[("O3s1", s)][j]
            cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
            diff = (f"{100 * (b['bytes'] / a['bytes'] - 1):+.2f}% | {b['PSNR'] - a['PSNR']:+.3f}" if a and b else "— | —")
            lines.append(f"| {s} | {lam} | {cell(a)} | {cell(b)} | {diff} |")
    lines.append("")
    if done == 9:
        both = average_curve(data, "O3", SCENES), average_curve(data, "O3s1", SCENES)
        lines += ["| 比較 | PSNR | SSIM | LPIPS |", "|---|---|---|---|",
                  "| O3 seed 1 vs seed 0（3シーンの平均曲線） | "
                  + " | ".join(fmt(metric_bd(both[0], both[1], m)) for m in METRICS) + " |"]
        for s in SCENES:
            one = average_curve(data, "O3", [s]), average_curve(data, "O3s1", [s])
            lines.append(f"| {s} | " + " | ".join(fmt(metric_bd(one[0], one[1], m)) for m in METRICS) + " |")
    else:
        lines.append("- BD-rate：9 runが揃ってから")
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
