"""E006/E009 tables: Orbit's coding bases against COSA's coding, metric by metric.

E006: one sensitivity-aligned rotation for all anchors, with per-direction steps.
E009: each anchor's own sensitivity-whitened basis. Lists the BD-rates of every arm
against the baseline (U = I, single step) per metric, the high-rate reference values, and
applies the pre-registered H6/H9 rule of the experiment's note.

    python -m gsclab.analysis.orbit_rotation
"""
import json

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links
from .encode_steps import POPULATION

PSNR_BAR, MAJORITY = -2.0, 3
METRICS = ("PSNR", "SSIM", "LPIPS")
EXPERIMENTS = {
    "E006": {"note": "E006_orbit_sensitivity_rotation.md", "file": "orbit_rotation.json",
             "joint": ("sensitivity_a0.5", "sensitivity_a1"), "hypothesis": "H6"},
    "E009": {"note": "E009_orbit_adaptive_basis.md", "file": "orbit_adaptive.json",
             "joint": ("adaptive_g0.5", "adaptive_g1"), "hypothesis": "H9"},
}


def reports(exp: str) -> dict[str, dict]:
    return {json.loads(p.read_text())["run"]: {**json.loads(p.read_text()), "path": p}
            for p in sorted(OUTPUTS.glob(f"{exp}/*/*/*/{EXPERIMENTS[exp]['file']}"))}


def baseline_ok(r: dict) -> bool:
    check = r["baseline_check"]
    return (abs(check["feat_bits"] - check["original_feat_bits"]) <= 1e-6 * check["original_feat_bits"]
            and abs(check["psnr"] - check["stored_psnr"]) < 1e-3)


def best_joint(r: dict, joint) -> str:
    psnr = lambda a: r["arms"][a]["bd_rate_pct"]["PSNR"]
    return min(joint, key=lambda a: psnr(a) if psnr(a) is not None else float("inf"))


def passes(r: dict, joint) -> bool:
    bd = r["arms"][best_joint(r, joint)]["bd_rate_pct"]
    return all(bd[m] is not None for m in METRICS) and bd["PSNR"] <= PSNR_BAR and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0


def fmt(value) -> str:
    return "—" if value is None else f"{value:+.2f}%"


def reference_lines(exp: str, data: dict) -> list[str]:
    if exp == "E006":
        lines = ["高レート理論の参考値（全体比%、判定に使わない）と前提の確認：", "",
                 "| run | 感度の固有値 max/min | 対角 max/min | 配分利得（固有基底） | 配分利得（対角） | 混合コスト（感度基底） | 混合コスト（KLT） | 基準系の一致 |",
                 "|---|---|---|---|---|---|---|---|"]
        for run, r in data.items():
            h, s = r["high_rate"], r["sensitivity"]
            pct = h["bits_per_anchor_to_pct_of_total"]
            lines.append(f"| {run} | {s['eigen_max_over_min']:.1f} | {s['diag_max_over_min']:.1f} "
                         f"| {pct * h['allocation_gain_eigen_bits_per_anchor']:.2f} | {pct * h['allocation_gain_diag_bits_per_anchor']:.2f} "
                         f"| {pct * h['mixing_cost_sensitivity_bits_per_anchor']:.2f} | {pct * h['mixing_cost_klt_bits_per_anchor']:.2f} "
                         f"| {'yes' if baseline_ok(r) else '**no**'} |")
        return lines
    joint = EXPERIMENTS[exp]["joint"]
    lines = ["高レート理論の利得（全体比%、判定に使わない）と前提の確認：", "",
             "| run | " + " | ".join(joint) + " | 基準系の一致 |", "|---|" + "---|" * (len(joint) + 1)]
    for run, r in data.items():
        lines.append(f"| {run} | " + " | ".join(f"{r['arms'][a]['high_rate_gain_pct_of_total']:.2f}" for a in joint)
                     + f" | {'yes' if baseline_ok(r) else '**no**'} |")
    return lines


def judgement(exp: str, data: dict) -> list[str]:
    joint, name = EXPERIMENTS[exp]["joint"], EXPERIMENTS[exp]["hypothesis"]
    missing = [run for run in POPULATION if run not in data]
    if missing:
        return [f"- 判定：対象4 runが揃ってから（未完了：{', '.join(missing)}）"]
    if not all(baseline_ok(data[run]) for run in POPULATION):
        return ["- 判定保留：基準系がE002のmodel bits・元のPSNRと一致しないrunがある（事前規則）"]
    ok = [run for run in POPULATION if passes(data[run], joint)]
    best = "、".join(f"{run.split('/')[2]}/{run.split('/')[3]} {best_joint(data[run], joint)}" for run in POPULATION)
    return [f"- 最良系（PSNR BD-rate最小）：{best}",
            f"- {name}（PSNR BD-rate ≤ {PSNR_BAR:g}%、SSIM・LPIPS ≤ 0 が{MAJORITY}/4 run以上）："
            f"{'成立' if len(ok) >= MAJORITY else '不成立'}（{len(ok)}/4）"]


STAGE_B = {"arm": "adaptive_g0.5", "min_runs": 6, "share": 0.75, "mean_psnr": -1.0}


def stage_b_lines(data: dict) -> list[str]:
    """E009 Stage B: the verdict is taken on the first unseen runs (in completion order) that
    number at least six and include a Mip-NeRF 360 run; later runs are listed for reference."""
    arm = STAGE_B["arm"]
    held_out = sorted((r for run, r in data.items() if run not in POPULATION), key=lambda r: r["path"].stat().st_mtime)
    if not held_out:
        return ["- Stage B：未見のrunはまだない"]
    bd = lambda r: r["arms"][arm]["bd_rate_pct"]
    all_le0 = lambda r: all(bd(r)[m] is not None and bd(r)[m] <= 0 for m in METRICS)
    cut = next((i + 1 for i in range(len(held_out)) if i + 1 >= STAGE_B["min_runs"]
                and any(r["run"].split("/")[1] == "mipnerf360" for r in held_out[: i + 1])), None)
    lines = ["- Stage B（γ=0.5、未見のrun、完了順）：" + "、".join(
        f"{r['run'].split('/')[2]}/{r['run'].split('/')[3]}（PSNR {fmt(bd(r)['PSNR'])}・SSIM {fmt(bd(r)['SSIM'])}・LPIPS {fmt(bd(r)['LPIPS'])}）"
        for r in held_out)]
    if cut is None:
        return lines + [f"- H9B：未見のrunが{STAGE_B['min_runs']}本以上（Mip-NeRF 360を1本以上）そろってから（現在{len(held_out)}本）"]
    judged = held_out[:cut]
    share = sum(map(all_le0, judged)) / len(judged)
    psnr = [bd(r)["PSNR"] for r in judged if bd(r)["PSNR"] is not None]
    mean = sum(psnr) / len(psnr) if psnr else float("inf")
    ok = share >= STAGE_B["share"] and mean <= STAGE_B["mean_psnr"]
    lines.append(f"- H9B（{len(judged)}本で判定。3指標とも ≤ 0 のrunの割合 {100 * share:.0f}%（基準75%以上）、"
                 f"PSNR BD-rateの平均 {mean:+.2f}%（基準 −1%以下））：**{'成立' if ok else '不成立'}**")
    if len(held_out) > cut:
        lines.append(f"- 判定後の追加run（参考、判定は変えない）：{len(held_out) - cut}本")
    return lines


def table(exp: str) -> str:
    links, data = wandb_links(), reports(exp)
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
    lines += ["", *reference_lines(exp, data), "", *judgement(exp, data)]
    if exp == "E009":
        lines += stage_b_lines(data)
    return "\n".join(lines) + "\n"


def main():
    for exp, spec in EXPERIMENTS.items():
        replace_block(NOTES / spec["note"], table(exp))
    print("updated E006 and E009 tables")


if __name__ == "__main__":
    main()
