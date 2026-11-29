"""E052 (docs/experiments/E052_end_of_training.md): O3's 18 development runs continued 2,500 iterations from their
final.pt with Adam's state (gsclab.models.warmstart, warm.optimizer=keep): at the final learning rates (C) and with
them annealed to 1/100 (A, warm.anneal=0.01), each also with the view-order seed + 10 (C', A'). Writes the note's
results block: the verdicts (H52-N, H52-G), the points, the descriptive comparisons.

Matched size: a difference of two runs from one source is dPSNR - k * ln(size ratio), k the local slope of the
source's O3 curve (its scene and seed, 30,000 iterations) at that point (`two_seeds.slopes`).

    python -m gsclab.analysis.end_of_training
"""
import json
import math

import numpy as np

from ..paths import OUTPUTS, ROOT
from . import two_seeds as ts
from .baselines import NOTES, link, replace_block, wandb_links
from .orbit_training import METRICS, metric_bd, point
from .rd import bd_psnr

NOTE = NOTES / "E052_end_of_training.md"
EXP = "E052"
START, K = 30000, 2500
VARIANTS = {"C": "_c", "A": "_a", "C′": "_c10", "A′": "_a10"}    # the run folder's suffix before _src<seed>
LAMBDAS = ts.LAMBDAS[ts.DATASET]
H52N_RATIO = 0.5
FLUCTUATION_DB = 0.03
COLLAPSED = ("counter", 2, 0)                                    # O3's late collapse: counter, lambda 0.008, seed 0
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "offset_mask", "geom")


def run_dir(variant: str, scene: str, lam: str, seed: int):
    """The run folder of a continuation; variant "O3" is the source itself."""
    if variant == "O3":
        return ts.run_dir("O3", scene, lam, seed)
    return OUTPUTS / EXP / ts.DATASET / scene / f"warm_lmb{lam}{VARIANTS[variant]}_src{seed}"


def curve(variant: str, scene: str, seed: int) -> list:
    return [point(run_dir(variant, scene, lam, seed)) for lam in LAMBDAS]


def sources() -> list:
    """(scene, rate index, source seed) of the 18 sources."""
    return [(scene, j, seed) for seed in ts.SEEDS for scene in ts.SCENES for j in range(len(LAMBDAS))]


def slope(scene: str, j: int, seed: int) -> float:
    return ts.slopes(ts.points("O3", scene, seed))[j]


def matched(test: dict, ref: dict, k: float) -> float:
    return (test["PSNR"] - ref["PSNR"]) - k * math.log(test["bytes"] / ref["bytes"])


def differences(test: str, ref: str, keep=None) -> list | None:
    """Per source (or the sources `keep` accepts): test minus ref at matched size; None while a run is missing."""
    out = []
    for scene, j, seed in sources():
        if keep and not keep(scene, j, seed):
            continue
        t, r = point(run_dir(test, scene, LAMBDAS[j], seed)), point(run_dir(ref, scene, LAMBDAS[j], seed))
        if t is None or r is None:
            return None
        out.append(matched(t, r, slope(scene, j, seed)))
    return out


def rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def count(variant: str) -> int:
    return sum((run_dir(variant, s, LAMBDAS[j], seed) / "results.json").exists() for s, j, seed in sources())


def mean_curve(variant: str) -> list | None:
    """The scenes' average of the two seeds' mean curves, or None while a run is missing."""
    curves = []
    for s in ts.SCENES:
        per_seed = [curve(variant, s, seed) for seed in ts.SEEDS]
        if any(p is None for c in per_seed for p in c):
            return None
        curves.append([{m: float(np.mean([c[j][m] for c in per_seed])) for m in ("bytes", *METRICS)}
                       for j in range(len(LAMBDAS))])
    return [{m: float(np.mean([c[j][m] for c in curves])) for m in ("bytes", *METRICS)} for j in range(len(LAMBDAS))]


def bd_cells(test: str, ref: str) -> str:
    t, r = mean_curve(test), mean_curve(ref)
    if t is None or r is None:
        return "— | — | — | —"
    bd = [metric_bd(r, t, m) for m in METRICS]
    bp = bd_psnr([p["bytes"] for p in r], [p["PSNR"] for p in r], [p["bytes"] for p in t], [p["PSNR"] for p in t])
    return " | ".join("—" if v is None else f"{v:+.2f}%" for v in bd) + (" | —" if bp is None else f" | {bp:+.3f}")


def summary_cell(values) -> str:
    if not values:
        return "—"
    s = ts.summarise(values)
    return (f"{s['mean']:+.3f} ± {s['se']:.3f} dB（t = {s['t']:.2f}、正 {s['positive']}/{s['n']}、"
            f"drop-oneの最小 {s['drop_one_min']:+.3f}）")


def verdicts() -> list:
    done = {v: count(v) for v in VARIANTS}
    lines = ["判定（runの数：" + "、".join(f"{v} {n}/18" for v, n in done.items()) + "）：", ""]
    if any(n < len(sources()) for n in done.values()):
        return lines + ["- 判定は、72 runが揃ってから。", ""]
    noise_c, noise_a = rms(differences("C′", "C")), rms(differences("A′", "A"))
    ratio = noise_a / noise_c
    gain = ts.summarise(differences("A", "C"))
    lines += [f"- **H52-N**（基準：A′ − AのRMS ≤ {H52N_RATIO} × C′ − CのRMS）：A′ − A {noise_a:.3f} dB、C′ − C "
              f"{noise_c:.3f} dB、比 {ratio:.2f} → **{'成立' if ratio <= H52N_RATIO else '不成立'}**",
              f"- **H52-G**（基準：A vs Cの対応のある比べで、平均 > 2 SE、かつdrop-oneの最小値 > 0）："
              f"{summary_cell(differences('A', 'C'))} → **{'成立' if ts.noise_aware(gain) else '不成立'}**", ""]
    return lines


def points_table() -> list:
    links = wandb_links()
    cell = lambda p: f"{p['PSNR']:.3f} / {p['bytes'] / 1e6:.3f}" if p else "—"  # noqa: E731
    lines = ["出発点ごと（PSNR / MB。差は同じサイズでの差 dB）：", "",
             "| シーン | λ | seed | O3（出発点） | C | A | C′ | A′ | A − C | C′ − C | A′ − A | W&B（C · A · C′ · A′） |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for scene, j, seed in sources():
        lam = LAMBDAS[j]
        p = {v: point(run_dir(v, scene, lam, seed)) for v in ("O3", *VARIANTS)}
        k = slope(scene, j, seed)
        diff = lambda a, b: f"{matched(p[a], p[b], k):+.3f}" if p[a] and p[b] else "—"  # noqa: E731
        runs = " · ".join(link(links.get(str(run_dir(v, scene, lam, seed).relative_to(ROOT)), "")) or "—"
                          for v in VARIANTS)
        lines.append(f"| {scene} | {lam} | {seed} | " + " | ".join(cell(p[v]) for v in ("O3", *VARIANTS))
                     + f" | {diff('A', 'C')} | {diff('C′', 'C')} | {diff('A′', 'A')} | {runs} |")
    return lines + [""]


def comparisons_table() -> list:
    not_collapsed = lambda s, j, seed: (s, j, seed) != COLLAPSED  # noqa: E731
    lines = ["比べ（記述。BD-rateは2 seedの平均曲線、PCHIP。対応のある比べは18点）：", "",
             "| 比べ | PSNR | SSIM | LPIPS | BD-PSNR dB | 対応のある比べ | O3の崩れた点を除く |",
             "|---|---|---|---|---|---|---|"]
    for test, ref in (("A", "C"), ("C", "O3"), ("A", "O3"), ("C′", "O3"), ("A′", "O3")):
        all_ = differences(test, ref)
        part = differences(test, ref, not_collapsed)
        lines.append(f"| {test} vs {ref} | {bd_cells(test, ref)} | {summary_cell(all_)} | {summary_cell(part)} |")
    lines += ["", "終わりの揺れ（同じ出発点から、視点の順だけが違う2本の差のRMS）と、seed 1 vs seed 0（同じ系、同じサイズでの差。"
              "kはseed 0のO3の曲線）のRMS：", "",
              "| 系 | 視点の順だけが違う2本の差のRMS dB | seed 1 vs seed 0のRMS dB | 同（O3の崩れた点を除く） |", "|---|---|---|---|"]
    for v, pair in (("O3", None), ("C", "C′"), ("A", "A′"), ("C′", None), ("A′", None)):
        noise = differences(pair, v) if pair else None
        seeds_all, seeds_part = seed_pairs(v), seed_pairs(v, skip_collapsed=True)
        lines.append(f"| {v} | {'—' if not noise else f'{rms(noise):.3f}'} | "
                     f"{'—' if not seeds_all else f'{rms(seeds_all):.3f}'} | {'—' if not seeds_part else f'{rms(seeds_part):.3f}'} |")
    return lines + [""]


def seed_pairs(variant: str, skip_collapsed: bool = False) -> list | None:
    """Seed 1 minus seed 0 of one variant at each scene and rate, matched along seed 0's O3 curve."""
    out = []
    for scene in ts.SCENES:
        for j, lam in enumerate(LAMBDAS):
            if skip_collapsed and (scene, j) == COLLAPSED[:2]:
                continue
            a, b = point(run_dir(variant, scene, lam, 0)), point(run_dir(variant, scene, lam, 1))
            if a is None or b is None:
                return None
            out.append(matched(b, a, slope(scene, j, 0)))
    return out


def trajectory(run, k: float) -> list:
    """(iteration, PSNR at the final size along slope k) of a continuation's evaluations after the source."""
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    tests = sorted((r["iteration"], r) for r in rows if "test_psnr" in r and r["iteration"] > START)
    if not tests:
        return []
    final = tests[-1][1]["actual_total_bytes"]
    return [(it, r["test_psnr"] - k * math.log(r["actual_total_bytes"] / final)) for it, r in tests]


def residual_sd(traj: list) -> float | None:
    """The standard deviation left after a straight line in the iteration (n - 2 degrees of freedom)."""
    if len(traj) < 3:
        return None
    x, y = np.array([t for t, _ in traj], float), np.array([v for _, v in traj], float)
    res = y - np.polyval(np.polyfit(x, y, 1), x)
    return float(np.sqrt(np.sum(res ** 2) / (len(x) - 2)))


def fluctuation_table() -> list:
    lines = ["1本の中の揺れ（CとAの評価、30,250〜32,500回の10回を最後のサイズにそろえ、直線を引いた残りの標準偏差 dB）：", "",
             "| シーン | λ | seed | C：評価の数 / 残りのSD | C：最初 → 最後 dB | A：評価の数 / 残りのSD | A：最初 → 最後 dB |",
             "|---|---|---|---|---|---|---|"]
    sd = {"C": [], "A": []}
    for scene, j, seed in sources():
        k = slope(scene, j, seed)
        cells = []
        for v in ("C", "A"):
            run = run_dir(v, scene, LAMBDAS[j], seed)
            traj = trajectory(run, k) if (run / "results.json").exists() else []
            r = residual_sd(traj)
            if r is not None:
                sd[v].append(r)
            cells += [f"{len(traj)} / {'—' if r is None else f'{r:.3f}'}",
                      f"{traj[0][1]:.3f} → {traj[-1][1]:.3f}" if traj else "—"]
        lines.append(f"| {scene} | {LAMBDAS[j]} | {seed} | " + " | ".join(cells) + " |")
    lines += [""] + [f"- {v}の残りのSDの中央値：{np.median(sd[v]):.3f} dB（{len(sd[v])}本）" if sd[v] else f"- {v}：—"
                     for v in ("C", "A")] + [""]
    return lines


def streams_table() -> list:
    lines = ["streamごとのバイトの差（18の出発点の平均、KB）：", "",
             "| 比べ | " + " | ".join(STREAMS) + " | ファイル全体 |", "|---|" + "---|" * (len(STREAMS) + 1)]
    for test, ref in (("A", "C"), ("C", "O3"), ("A", "O3")):
        rows = []
        for scene, j, seed in sources():
            a, b = (run_dir(v, scene, LAMBDAS[j], seed) / "ledger.json" for v in (test, ref))
            if not (a.exists() and b.exists()):
                rows = None
                break
            la, lb = json.loads(a.read_text()), json.loads(b.read_text())
            rows.append([la.get(s, 0) - lb.get(s, 0) for s in STREAMS] + [la["total"] - lb["total"]])
        cells = " | ".join(f"{v / 1000:+.1f}" for v in np.mean(rows, axis=0)) if rows else " | ".join("—" for _ in range(len(STREAMS) + 1))
        lines.append(f"| {test} vs {ref} | {cells} |")
    return lines + [""]


def main():
    body = [f"### 集計（`python -m gsclab.analysis.end_of_training` が自動生成。O3の18本から{K:,}回続けた72 run）", "",
            *verdicts(), *comparisons_table(), *points_table(), *fluctuation_table(), *streams_table()]
    replace_block(NOTE, "\n".join(body))


if __name__ == "__main__":
    main()
