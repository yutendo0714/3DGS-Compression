"""E006 table: sensitivity-aligned rotation with per-direction steps against COSA's coding.

Reads every `outputs/E006/**/orbit_rotation.json`, lists the BD-rates of each arm against
the baseline (U = I, single step) per metric, the high-rate reference values, and applies
the pre-registered H6 rule of docs/experiments/E006_orbit_sensitivity_rotation.md.

    python -m gsclab.analysis.orbit_rotation
"""
import json

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links
from .encode_steps import POPULATION

H6_PSNR, MAJORITY = -2.0, 3
JOINT_ARMS = ("sensitivity_a0.5", "sensitivity_a1")
METRICS = ("PSNR", "SSIM", "LPIPS")


def reports() -> dict[str, dict]:
    return {json.loads(p.read_text())["run"]: {**json.loads(p.read_text()), "path": p}
            for p in sorted(OUTPUTS.glob("E006/*/*/*/orbit_rotation.json"))}


def baseline_ok(r: dict) -> bool:
    check = r["baseline_check"]
    return (abs(check["feat_bits"] - check["original_feat_bits"]) <= 1e-6 * check["original_feat_bits"]
            and abs(check["psnr"] - check["stored_psnr"]) < 1e-3)


def best_joint(r: dict) -> str:
    return min(JOINT_ARMS, key=lambda a: r["arms"][a]["bd_rate_pct"]["PSNR"] if r["arms"][a]["bd_rate_pct"]["PSNR"]
               is not None else float("inf"))


def passes(r: dict) -> bool:
    bd = r["arms"][best_joint(r)]["bd_rate_pct"]
    return (all(bd[m] is not None for m in METRICS) and bd["PSNR"] <= H6_PSNR
            and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0)


def fmt(value) -> str:
    return "—" if value is None else f"{value:+.2f}%"


def table() -> str:
    links, data = wandb_links(), reports()
    lines = ["### 集計（`python -m gsclab.analysis.orbit_rotation` が自動生成）", "",
             "BD-rateは基準（U = I、単一ステップ、βで振った5点）の曲線に対する全体ビットの変化（負なら得）。", "",
             "| run | 系 | 追加ビット | BD-rate PSNR | BD-rate SSIM | BD-rate LPIPS | W&B |", "|---|---|---|---|---|---|---|"]
    for run, r in data.items():
        url = link(links.get(str(r["path"].relative_to(ROOT)), ""))
        for arm, v in r["arms"].items():
            if arm == "baseline":
                continue
            bd = v["bd_rate_pct"]
            lines.append(f"| {run} | {arm} | {v['side_bits']:,} | {fmt(bd['PSNR'])} | {fmt(bd['SSIM'])} | {fmt(bd['LPIPS'])} | {url} |")
    lines += ["", "高レート理論の参考値（全体比%、判定に使わない）と前提の確認：", "",
              "| run | 感度の固有値 max/min | 対角 max/min | 配分利得（固有基底） | 配分利得（対角） | 混合コスト（感度基底） | 混合コスト（KLT） | 基準系の一致 |",
              "|---|---|---|---|---|---|---|---|"]
    for run, r in data.items():
        h, s = r["high_rate"], r["sensitivity"]
        pct = h["bits_per_anchor_to_pct_of_total"]
        lines.append(f"| {run} | {s['eigen_max_over_min']:.1f} | {s['diag_max_over_min']:.1f} "
                     f"| {pct * h['allocation_gain_eigen_bits_per_anchor']:.2f} | {pct * h['allocation_gain_diag_bits_per_anchor']:.2f} "
                     f"| {pct * h['mixing_cost_sensitivity_bits_per_anchor']:.2f} | {pct * h['mixing_cost_klt_bits_per_anchor']:.2f} "
                     f"| {'yes' if baseline_ok(r) else '**no**'} |")
    lines += ["", *judgement(data)]
    return "\n".join(lines) + "\n"


def judgement(data: dict) -> list[str]:
    missing = [run for run in POPULATION if run not in data]
    if missing:
        return [f"- 判定：対象4 runが揃ってから（未完了：{', '.join(missing)}）"]
    if not all(baseline_ok(data[run]) for run in POPULATION):
        return ["- 判定保留：基準系がE002のmodel bits・元のPSNRと一致しないrunがある（事前規則）"]
    ok = [run for run in POPULATION if passes(data[run])]
    best = "、".join(f"{run.split('/')[2]}/{run.split('/')[3]} {best_joint(data[run])}" for run in POPULATION)
    return [f"- 最良系（PSNR BD-rate最小）：{best}",
            f"- H6（PSNR BD-rate ≤ {H6_PSNR:g}%、SSIM・LPIPS ≤ 0 が{MAJORITY}/4 run以上）："
            f"{'成立' if len(ok) >= MAJORITY else '不成立'}（{len(ok)}/4）"]


def main():
    replace_block(NOTES / "E006_orbit_sensitivity_rotation.md", table())
    print("updated E006 table")


if __name__ == "__main__":
    main()
