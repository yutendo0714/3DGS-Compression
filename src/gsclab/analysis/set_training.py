"""E014 tables (Set-T): official float (O0, E012) vs slot-free renderer (S1) vs + canonical slot order (S2).

Seed-mean three-point curves on playroom, their BD-rates (PSNR, SSIM, LPIPS) with the seed
bootstrap of E012, the pre-registered rule H14 of docs/experiments/E014_set_training.md, and
descriptive mask / offset statistics per run.

    python -m gsclab.analysis.set_training
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, read_results, replace_block
from .orbit_replicates import run_dir as e012_dir
from .orbit_training import LAMBDAS, METRICS, SCENE, metric_bd, point

NOTE = NOTES / "E014_set_training.md"
ARMS = {"O0": None, "S1": "_render", "S2": "_canonical"}
SEEDS = {"O0": (0, 1, 2), "S1": (0, 1), "S2": (0, 1)}
H14_PCT, DRAWS = -5.0, 2000
SCAFFOLD = OUTPUTS / "scaffold15k_set" / SCENE[0] / SCENE[1]


def run_dir(arm: str, lam: str, seed: int):
    if arm == "O0":
        return e012_dir("O0", lam, seed)
    return OUTPUTS / "E014" / SCENE[0] / SCENE[1] / f"set_lmb{lam}{ARMS[arm]}_seed{seed}"


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS[arm]] for arm in ARMS for lam in LAMBDAS}


def mean_curve(data, arm, pick=None):
    curve = []
    for j, lam in enumerate(LAMBDAS):
        runs = data[(arm, lam)]
        chosen = [runs[i] for i in (pick[j] if pick is not None else range(len(runs)))]
        curve.append({k: float(np.mean([r[k] for r in chosen])) for k in ("bytes", *METRICS)})
    return curve


def mask_stats(run) -> dict:
    ledger = json.loads((run["dir"] / "ledger.json").read_text())
    return {"mask_bits_per_anchor": 8 * ledger["offset_mask"] / run["anchors"], "offset_share": 100 * ledger["offset"] / ledger["total"],
            "mask_share": 100 * (ledger["offset_mask"] + ledger["offset_mask_cdf"]) / ledger["total"]}


def table() -> str:
    data = cells()
    fmt = lambda v: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}%"
    lines = ["### 集計（`python -m gsclab.analysis.set_training` が自動生成）", ""]
    if (SCAFFOLD / "results.json").exists():
        s = read_results(SCAFFOLD / "results.json")
        lines += [f"slot無しのScaffold-GS 15K：PSNR {s['PSNR']:.3f}、SSIM {s['SSIM']:.4f}、LPIPS {s['LPIPS']:.4f}、"
                  f"{s['anchors']:,} anchors（公式：31.044、0.9110、0.2625、222,434）", ""]
    lines += ["| λ | 系 | 完了seed | PSNR 平均 | SSIM 平均 | LPIPS 平均 | 全体 B 平均 | anchors | mask bits/anchor | mask % | offset % |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        for arm in ARMS:
            runs = [r for r in data[(arm, lam)] if r]
            if not runs:
                lines.append(f"| {lam} | {arm} | 0/{len(SEEDS[arm])} |  |  |  |  |  |  |  |  |")
                continue
            st = [mask_stats(r) for r in runs]
            mean = lambda key, rows: np.mean([r[key] for r in rows])
            lines.append(f"| {lam} | {arm} | {len(runs)}/{len(SEEDS[arm])} | {mean('PSNR', runs):.3f} | {mean('SSIM', runs):.4f} "
                         f"| {mean('LPIPS', runs):.4f} | {mean('bytes', runs):,.0f} | {mean('anchors', runs):,.0f} "
                         f"| {mean('mask_bits_per_anchor', st):.2f} | {mean('mask_share', st):.2f} | {mean('offset_share', st):.2f} |")
    lines.append("")
    complete = all(all(r is not None for r in runs) for runs in data.values())
    if not complete:
        return "\n".join(lines + ["- 判定：S1・S2の12 runが揃ってから（事前規則）", ""]) + "\n"
    rng = np.random.default_rng(0)
    lines += ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    results = {}
    for test, ref in (("S2", "O0"), ("S1", "O0"), ("S2", "S1")):
        bd = {m: metric_bd(mean_curve(data, ref), mean_curve(data, test), m) for m in METRICS}
        draws = {m: [] for m in METRICS}
        for _ in range(DRAWS):
            pick = {arm: [rng.integers(0, len(SEEDS[arm]), len(SEEDS[arm])) for _ in LAMBDAS] for arm in (test, ref)}
            r, t = mean_curve(data, ref, pick[ref]), mean_curve(data, test, pick[test])
            for m in METRICS:
                v = metric_bd(r, t, m)
                if v is not None:
                    draws[m].append(v)
        q = {m: (np.percentile(v, (5, 95)) if v else (np.nan, np.nan)) for m, v in draws.items()}
        results[(test, ref)] = (bd, q)
        lines.append(f"| {test} vs {ref} | " + " | ".join(f"{fmt(bd[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |")
    bd, q = results[("S2", "O0")]
    ok = lambda v, bar: v is not None and not np.isnan(v) and v <= bar
    h14 = ok(bd["PSNR"], H14_PCT) and ok(q["PSNR"][1], -1e-12) and ok(bd["SSIM"], 0) and ok(bd["LPIPS"], 0)
    small = all(ok(bd[m], 0) for m in METRICS)
    lines += ["", f"- H14（S2 vs O0：PSNR BD ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：{'成立' if h14 else '不成立'}",
              "- 判定：" + ("**Set-TをG3へ**" if h14 else "**小さい改善**（Orbit-Tとの組み合わせを別ノートで設計）" if small else
                           "**この形のSet-Tはno-go**（原因の分解は上の表のS1 vs O0、S2 vs S1）"), ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
