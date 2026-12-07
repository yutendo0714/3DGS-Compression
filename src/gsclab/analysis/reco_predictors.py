"""E063 (docs/experiments/E063_reco_predictors.md): P4's stack (gsclab.stack_recode --head p4, outputs/E063/) against
E062's P0 stack on the 18 runs, as the note's results block, with the verdict:
  H63: matched size (k: the P0 stack's curve of the scene and seed), noise-aware (mean > 2 SE, the mean stays > 0
    without any one point), on all 18 and on the 9 seed-1 runs; the PSNR BD-rate of the average curves <= -0.5 %,
    SSIM's and LPIPS's <= 0; every decode check passing.

    python -m gsclab.analysis.reco_predictors
    python -m gsclab.analysis.reco_predictors --jobs      # the runs, in the probe's order
"""
import argparse
import json

import numpy as np

from ..paths import OUTPUTS
from . import snap_anchors as e059
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd
from .rd import bd_psnr

NOTE = NOTES / "E063_reco_predictors.md"
EXP = "E063"
LABEL, FORM = "H63", "P4"
CONFIGS = {"E063": (NOTES / "E063_reco_predictors.md", "H63", "P4"),
           "E065": (NOTES / "E065_reco_small_heads.md", "H65", "P3(8)")}
SCENES, LAMBDAS = ts.SCENES, ts.LAMBDAS[ts.DATASET]
THRESHOLD = -0.5
source, jobs = e059.source, e059.jobs


def report_of(run) -> dict | None:
    path = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "stack_recode.json"
    return json.loads(path.read_text()) if path.exists() else None


def point(r: dict, which: str) -> dict:
    entry = r["stack"] if which == "p4" else r["p0"]
    return {"bytes": entry["bytes"], **{m: entry[m] for m in METRICS}}


def curves(seeds=ts.SEEDS):
    out = {}
    for scene in SCENES:
        for seed in seeds:
            rs = [report_of(source(scene, lam, seed)) for lam in LAMBDAS]
            if all(r is not None for r in rs):
                out[(scene, seed)] = ([point(r, "p0") for r in rs], [point(r, "p4") for r in rs])
    return out


def paired(seeds=ts.SEEDS) -> dict | None:
    c = curves(seeds)
    if len(c) < len(SCENES) * len(seeds):
        return None
    values = []
    for ref, test in c.values():
        values += ts.matched_differences(test, ref)
    return {**ts.summarise(values), "values": values}


def average(which: int) -> list | None:
    c = curves()
    if len(c) < len(SCENES) * len(ts.SEEDS):
        return None
    cs = [p[which] for p in c.values()]
    return [{k: float(np.mean([cv[j][k] for cv in cs])) for k in ("bytes", *METRICS)} for j in range(len(LAMBDAS))]


def checks() -> bool:
    rs = [report_of(r) for r in jobs()]
    return all(r is not None and r["all_ok"] for r in rs)


def verdict() -> dict | None:
    p_all, p_one = paired(), paired((1,))
    ref, test = average(0), average(1)
    if p_all is None or p_one is None or ref is None:
        return None
    bd = {m: metric_bd(ref, test, m) for m in METRICS}
    db = bd_psnr([q["bytes"] for q in ref], [q["PSNR"] for q in ref], [q["bytes"] for q in test], [q["PSNR"] for q in test])
    holds = (ts.noise_aware(p_all) and ts.noise_aware(p_one) and bd["PSNR"] is not None and bd["PSNR"] <= THRESHOLD
             and all(bd[m] is not None and bd[m] <= 0 for m in ("SSIM", "LPIPS")) and checks())
    return {"paired": p_all, "paired_seed1": p_one, "bd": bd, "bd_psnr": db, "holds": holds}


def run_rows() -> list[str]:
    lines = [f"| シーン | λ | seed | P0のstack（E062）：PSNR / B | {FORM}のstack：PSNR / B（サイズの差） | PSNRの差 | head B | "
             f"同じビット：{FORM} / P0（どちらも学習済みの点に対して） | 確認 | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for seed in ts.SEEDS:
        for scene in SCENES:
            for lam in LAMBDAS:
                r = report_of(source(scene, lam, seed))
                if r is None:
                    continue
                p0, p4, eq = r["p0"], r["stack"], r["equal_bits"]
                link = f"[run]({r['wandb']['url']})" if "wandb" in r else ""
                lines.append(
                    f"| {scene} | {lam} | {seed} | {p0['PSNR']:.3f} / {p0['bytes']:,} | {p4['PSNR']:.3f} / {p4['bytes']:,}"
                    f"（{100 * (p4['bytes'] / p0['bytes'] - 1):+.3f}%） | {p4['PSNR'] - p0['PSNR']:+.4f} | {p4['head_bytes']:,} | "
                    f"{eq['psnr_stack'] - eq['psnr_zero']:+.4f} / {eq['psnr_p0'] - eq['psnr_zero']:+.4f} | "
                    f"{'OK' if r['all_ok'] else '失敗'} | {link} |")
    return lines


def block() -> str:
    rs = [r for r in (report_of(j) for j in jobs()) if r is not None]
    lines = ["### 集計（`python -m gsclab.analysis.reco_predictors` が自動生成）", "", f"runの数：{len(rs)}/18", ""]
    lines += run_rows()
    v = verdict()
    if v is None:
        lines += ["", f"- {LABEL}：18本が揃ってから判定する。"]
    else:
        p, q = v["paired"], v["paired_seed1"]
        bd = "、".join(f"{m} {v['bd'][m]:+.2f}%" for m in METRICS)
        lines += ["", f"- **{LABEL}：{'成立' if v['holds'] else '不成立'}**（同じサイズでの差：18点 {p['mean']:+.4f} ± {p['se']:.4f} dB"
                  f"（{p['positive']}/{p['n']}が正、drop-oneの最小 {p['drop_one_min']:+.4f}）、seed 1の9点 {q['mean']:+.4f} ± "
                  f"{q['se']:.4f} dB（drop-oneの最小 {q['drop_one_min']:+.4f}）。平均の曲線のBD-rate：{bd}。BD-PSNR "
                  f"{v['bd_psnr']:+.4f} dB。基準：PSNRのBD-rate ≤ {THRESHOLD}%、SSIM・LPIPS ≤ 0、雑音を見る条件、全runの確認）"]
    if rs:
        lines.append(f"- 記述（{len(rs)}本）：同じビットでの差の平均は、{FORM} "
                     f"{np.mean([r['equal_bits']['psnr_stack'] - r['equal_bits']['psnr_zero'] for r in rs]):+.4f} dB、P0（同じ処理の中で）"
                     f"{np.mean([r['equal_bits']['psnr_p0'] - r['equal_bits']['psnr_zero'] for r in rs]):+.4f} dB、理想w(0.5) "
                     f"{np.mean([r['equal_bits']['psnr_oracle'] - r['equal_bits']['psnr_zero'] for r in rs]):+.4f} dB。headのバイトの平均 "
                     f"{np.mean([r['stack']['head_bytes'] for r in rs]):,.0f} B（P0は424 B）。SSIMの差の平均 "
                     f"{np.mean([r['stack']['SSIM'] - r['p0']['SSIM'] for r in rs]):+.5f}、LPIPSの差の平均 "
                     f"{np.mean([r['stack']['LPIPS'] - r['p0']['LPIPS'] for r in rs]):+.5f}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true")
    parser.add_argument("--exp", choices=tuple(CONFIGS), default="E063", help="E063 (P4) or E065 (P3(8))")
    args = parser.parse_args(argv)
    global EXP, NOTE, LABEL, FORM
    EXP = args.exp
    NOTE, LABEL, FORM = CONFIGS[EXP]
    if args.jobs:
        for run in jobs():
            print(run.relative_to(OUTPUTS.parent))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
