"""E062 (docs/experiments/E062_stack.md, descriptive): every training-free coder in one container
(gsclab.stack_recode reports in outputs/E062/) as the note's results block:
  - stack vs side (E059's chosen L with E056 and E057): matched size (k: the side curve of the scene and seed),
    over 18 points and over the 9 seed-1 points; the average curves' BD-rates;
  - additivity: per run, stack vs side beside E060's ReCo-P vs O3 (both matched size);
  - the total: stack vs the run's O3 file.

    python -m gsclab.analysis.stack
    python -m gsclab.analysis.stack --jobs      # the runs, in the probe's order
"""
import argparse
import json

import numpy as np

from ..paths import OUTPUTS
from . import reco_posthoc as e060
from . import snap_anchors as e059
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd
from .rd import bd_psnr

NOTE = NOTES / "E062_stack.md"
EXP = "E062"
SCENES, LAMBDAS = ts.SCENES, ts.LAMBDAS[ts.DATASET]
source, jobs = e059.source, e059.jobs


def report_of(run) -> dict | None:
    path = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "stack_recode.json"
    return json.loads(path.read_text()) if path.exists() else None


def point(r: dict, which: str) -> dict:
    return {"bytes": r[which]["bytes"], **{m: r[which][m] for m in METRICS}}


def curves(pair=("side", "stack"), seeds=ts.SEEDS, reader=report_of):
    out = {}
    for scene in SCENES:
        for seed in seeds:
            rs = [reader(source(scene, lam, seed)) for lam in LAMBDAS]
            if all(r is not None for r in rs):
                out[(scene, seed)] = ([point(r, pair[0]) for r in rs], [point(r, pair[1]) for r in rs])
    return out


def paired(pair=("side", "stack"), seeds=ts.SEEDS, reader=report_of) -> dict | None:
    c = curves(pair, seeds, reader)
    if len(c) < len(SCENES) * len(seeds):
        return None
    values = []
    for ref, test in c.values():
        values += ts.matched_differences(test, ref)
    return {**ts.summarise(values), "values": values}


def average(which: int, pair=("side", "stack")) -> list | None:
    c = curves(pair)
    if len(c) < len(SCENES) * len(ts.SEEDS):
        return None
    cs = [p[which] for p in c.values()]
    return [{k: float(np.mean([cv[j][k] for cv in cs])) for k in ("bytes", *METRICS)} for j in range(len(LAMBDAS))]


def bd_line(pair) -> str:
    ref, test = average(0, pair), average(1, pair)
    bd = {m: metric_bd(ref, test, m) for m in METRICS}
    db = bd_psnr([q["bytes"] for q in ref], [q["PSNR"] for q in ref], [q["bytes"] for q in test], [q["PSNR"] for q in test])
    return "、".join(f"{m} {bd[m]:+.2f}%" for m in METRICS) + f"、BD-PSNR {db:+.4f} dB"


def summary_line(name, p, q) -> str:
    return (f"{name}：18点 {p['mean']:+.4f} ± {p['se']:.4f} dB（{p['positive']}/{p['n']}が正、drop-oneの最小 "
            f"{p['drop_one_min']:+.4f}）、seed 1の9点 {q['mean']:+.4f} ± {q['se']:.4f} dB（drop-oneの最小 {q['drop_one_min']:+.4f}）")


def run_rows() -> list[str]:
    lines = ["| シーン | λ | seed | L | mask | O3：PSNR / B | side：PSNR / B | stack：PSNR / B | stack − side：PSNR / サイズ "
             "| E060：ReCo-P − O3：PSNR / サイズ | 同じビット：ReCo-P/s / 特徴も数を読む形 | 確認 | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for seed in ts.SEEDS:
        for scene in SCENES:
            for lam in LAMBDAS:
                run = source(scene, lam, seed)
                r = report_of(run)
                if r is None:
                    continue
                o3, side, stack, eq = r["o3"], r["side"], r["stack"], r["equal_bits"]
                p = e060.report_of(run)
                e060_cell = (f"{p['recop']['PSNR'] - p['reference']['PSNR']:+.4f} / "
                             f"{100 * (p['recop']['bytes'] / p['reference']['bytes'] - 1):+.3f}%") if p else "—"
                link = f"[run]({r['wandb']['url']})" if "wandb" in r else ""
                lines.append(
                    f"| {scene} | {lam} | {seed} | {r['levels']} | {r['mask_form']} | {o3['PSNR']:.3f} / {o3['bytes']:,} | "
                    f"{side['PSNR']:.3f} / {side['bytes']:,} | {stack['PSNR']:.3f} / {stack['bytes']:,} | "
                    f"{stack['PSNR'] - side['PSNR']:+.4f} / {100 * (stack['bytes'] / side['bytes'] - 1):+.3f}% | {e060_cell} | "
                    f"{eq['psnr_stack'] - eq['psnr_zero']:+.4f} / {eq['psnr_full'] - eq['psnr_zero']:+.4f} | "
                    f"{'OK' if r['all_ok'] else '失敗'} | {link} |")
    return lines


def block() -> str:
    rs = [(j, report_of(j)) for j in jobs()]
    done = [(j, r) for j, r in rs if r is not None]
    lines = ["### 集計（`python -m gsclab.analysis.stack` が自動生成。記述）", "", f"runの数：{len(done)}/18", ""]
    lines += run_rows()
    p, q = paired(), paired(seeds=(1,))
    if p is None or q is None:
        lines += ["", "- 読み：18本が揃ってから。"]
        return "\n".join(lines) + "\n"
    lines += ["", "- " + summary_line("stack vs side（同じサイズでの差）", p, q) + "。平均の曲線のBD-rate：" + bd_line(("side", "stack"))]
    # additivity: per run, stack vs side beside E060's ReCo-P vs O3 (matched size, each on its own reference curve)
    e = paired(("reference", "recop"), reader=e060.report_of)
    if e is not None:
        gap = np.asarray(p["values"]) - np.asarray(e["values"])
        lines.append(f"- 足し合わせ：E060のReCo-P vs O3は同じ18本で{e['mean']:+.4f} ± {e['se']:.4f} dB。stack vs sideとの差"
                     f"（runごと）は平均{gap.mean():+.4f} dB（標準偏差{gap.std(ddof=1):.4f}）")
    total = paired(("o3", "stack"))
    lines.append("- 合計（stack vs 元のO3）：" + summary_line("同じサイズでの差", total, paired(("o3", "stack"), seeds=(1,)))
                 + "。平均の曲線のBD-rate：" + bd_line(("o3", "stack")))
    rs_ = [r for _, r in done]
    lines.append(f"- 記述：同じビットでの差の平均は、ReCo-P/s {np.mean([r['equal_bits']['psnr_stack'] - r['equal_bits']['psnr_zero'] for r in rs_]):+.4f} dB、"
                 f"特徴の行も数を読む形 {np.mean([r['equal_bits']['psnr_full'] - r['equal_bits']['psnr_zero'] for r in rs_]):+.4f} dB、理想w(0.5) "
                 f"{np.mean([r['equal_bits']['psnr_oracle'] - r['equal_bits']['psnr_zero'] for r in rs_]):+.4f} dB。sideの評価がE059の値と同じrun："
                 f"{sum(abs(r['side']['PSNR'] - r['side']['e059']['PSNR']) < 1e-9 for r in rs_)}/{len(rs_)}。全runの確認："
                 f"{'OK' if all(r['all_ok'] for r in rs_) else '失敗あり'}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs:
        for run in jobs():
            print(run.relative_to(OUTPUTS.parent))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
