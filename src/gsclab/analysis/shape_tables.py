"""E036 tables: the shape-table probe on the theme's nine development runs (rules: docs/experiments/E036_shape_tables.md).

Saving of a pricing = (G_ideal - its bits) / the file's bits, per run and stream group (outputs/E036/shape_tables.json
from gsclab.probes.shape_tables). H36 on the mean over the nine runs: T_loso >= 1 %.

    python -m gsclab.analysis.shape_tables
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block

NOTE = NOTES / "E036_shape_tables.md"
REPORT = OUTPUTS / "E036" / "shape_tables.json"
PRICINGS = ("T_in", "T_loso", "G_loso")
GROUPS = ("feat", "offset", "gaussian_scaling", "position_scaling", "latent")
H36_PCT = 1.0


def savings(run: dict) -> dict:
    """{pricing: {group or 'all': saving in % of the file}}; B0 - G_ideal as 'coder'."""
    out = {p: {} for p in (*PRICINGS, "coder")}
    for group, g in run["groups"].items():
        for p in PRICINGS:
            out[p][group] = 100 * (g["G_ideal"] - g[p]) / run["file_bits"]
        out["coder"][group] = 100 * (g["G_ideal"] - g["B0"]) / run["file_bits"]
    for p in out:
        out[p]["all"] = sum(out[p].values())
    return out


def name_of(run: dict) -> str:
    parts = run["run"].split("/")
    return f"{parts[-2]} λ{parts[-1].split('_')[1][3:]}"


def table() -> str:
    if not REPORT.exists():
        return "（調査の結果がまだない）\n"
    runs = json.loads(REPORT.read_text())["runs"]
    rows = [savings(r) for r in runs]
    lines = [f"### 集計（`python -m gsclab.analysis.shape_tables` が自動生成。{len(runs)}/9 run）", "",
             "節約（COSAのガウスを同じように数えたG_idealに対する、ファイル全体の%。正が得）：", "",
             "| run | T_in（上限） | T_loso | G_loso | 符号器 − 理想（B0 − G_ideal の符号を変えたもの） | 0の割合（特徴） |",
             "|---|---|---|---|---|---|"]
    for r, s in zip(runs, rows):
        zero = r["groups"].get("feat", {}).get("zero_share", float("nan"))
        lines.append(f"| {name_of(r)} | {s['T_in']['all']:+.2f} | {s['T_loso']['all']:+.2f} | {s['G_loso']['all']:+.2f} | "
                     f"{s['coder']['all']:+.2f} | {zero:.3f} |")
    mean = {p: {g: float(np.mean([s[p].get(g, 0.0) for s in rows])) for g in ("all", *GROUPS)} for p in rows[0]}
    lines += ["", f"streamの群ごと（{len(runs)} runの平均、ファイル全体の%）：", "",
              "| | 全体 | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]
    for p in (*PRICINGS, "coder"):
        lines.append(f"| {p} | {mean[p]['all']:+.2f} | " + " | ".join(f"{mean[p][g]:+.2f}" for g in GROUPS) + " |")
    lines.append("")
    if len(runs) == 9:
        verdict = mean["T_loso"]["all"] >= H36_PCT
        lines.append(f"- H36（T_lossoの節約 ≥ 1%）：{'**成立**' if verdict else '**不成立**'}（{mean['T_loso']['all']:+.2f}%）")
    else:
        lines.append("- H36：9 runが揃ってから（事前規則）")
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
