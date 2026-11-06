"""E010 tables: the three proposals' Pilot 0 headroom at every rate point.

Reads every `outputs/E010/**/pilot0.json` (same probe and bound definitions as E002), applies
the pre-registered rule of docs/experiments/E010_headroom_vs_rate.md and rewrites the note's
results block. Orbit's bound here is the rotation TC only (the step-allocation bound is
recorded but excluded, E002 additional analyses 3 and 4).

    python -m gsclab.analysis.rate_sweep
"""
import json
from collections import defaultdict

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links
from .pilot0_summary import headroom

NOTE = NOTES / "E010_headroom_vs_rate.md"
SCENES = {"deep_blending": ("playroom", "drjohnson"),
          "mipnerf360": ("bicycle", "garden", "room", "bonsai", "counter", "flowers")}
LAMBDAS = {"deep_blending": ("0.001", "0.002", "0.004", "0.008", "0.016"),
           "mipnerf360": ("0.0006", "0.001", "0.002", "0.004", "0.008")}
GO_PCT, MIN_SCENES = 5.0, 4
PROPOSALS = (("set", "Set"), ("reco", "ReCo-A"), ("orbit_rotation", "Orbit（TC）"))


def rows() -> list[dict]:
    out = []
    for path in sorted(OUTPUTS.glob("E010/*/*/*/pilot0.json")):
        dataset, scene, run = path.parts[-4], path.parts[-3], path.parts[-2]
        p = json.loads(path.read_text())
        source = p["run"].split("/")[0]
        lam = run.split("_lmb")[1].split("_")[0]
        share = {k: 100 * p["ledger"][k] / p["ledger"]["total"] for k in ("offset_mask", "offset", "feat")}
        out.append({"dataset": dataset, "scene": scene, "run": run, "source": source, "lambda": lam, "path": path,
                    "population": source == "E001" and run.startswith("int_") and scene in SCENES.get(dataset, ()),
                    "total": p["ledger"]["total"], **share, **headroom(p)})
    return out


def rule(data: list[dict]) -> tuple[dict, bool]:
    """{proposal: [scenes with bound ≥ 5% at rate rank j = 1..5]}, and whether the population is complete."""
    population = {(r["dataset"], r["scene"], r["lambda"]): r for r in data if r["population"]}
    complete = all((d, s, lam) in population for d, scenes in SCENES.items() for s in scenes for lam in LAMBDAS[d])
    counts = {key: [0] * 5 for key, _ in PROPOSALS}
    for d, scenes in SCENES.items():
        for s in scenes:
            for j, lam in enumerate(LAMBDAS[d]):
                r = population.get((d, s, lam))
                for key, _ in PROPOSALS:
                    counts[key][j] += bool(r and r[key] >= GO_PCT)
    return counts, complete


def table(data: list[dict]) -> str:
    links = wandb_links()
    lines = ["### 集計（`python -m gsclab.analysis.rate_sweep` が自動生成。値は全体ビットに対する上限%）", "",
             "λは左ほど高レート（j = 1）。Setはラベル＋順序、ReCo-Aは最良の正味節約、OrbitはTCのみ。", ""]
    groups = defaultdict(dict)
    for r in data:
        groups[(r["source"], r["dataset"], r["scene"])][r["lambda"]] = r
    for (source, dataset, scene), points in sorted(groups.items(), key=lambda kv: (kv[0][0] != "E001", kv[0])):
        lams = [lam for lam in LAMBDAS[dataset] if lam in points]
        lines += [f"**{source} {dataset}/{scene}**" + ("（参考、判定に使わない）" if source != "E001" else ""), "",
                  "| λ | 全体 B | mask % | offset % | 特徴 % | latent % | **Set** | **ReCo-A** | **Orbit TC** | （ステップ上限、除外） | W&B |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for lam in lams:
            r = points[lam]
            url = links.get(str(r["path"].relative_to(ROOT)), "")
            lines.append(f"| {lam} | {r['total']:,} | {r['offset_mask']:.1f} | {r['offset']:.1f} | {r['feat']:.1f} | {r['latent_share']:.1f} "
                         f"| {r['set_label']:.2f}+{r['set_order']:.2f} = **{r['set']:.2f}** | **{r['reco']:.2f}**（{r['reco_where']}） "
                         f"| **{r['orbit_rotation']:.2f}** | {r['orbit_steps']:.2f} | {link(url)} |")
        lines.append("")
    counts, complete = rule(data)
    lines += ["### 判定（事前規則：どれかのレート順位で4/8シーン以上が上限 ≥ 5%）", "",
              "| 案 | j=1（最高レート） | j=2 | j=3 | j=4 | j=5（最低レート） | 判定 |", "|---|---|---|---|---|---|---|"]
    for key, name in PROPOSALS:
        c = counts[key]
        best = max(range(5), key=lambda j: c[j])
        verdict = ("（母集団の40 runが揃ってから）" if not complete else
                   f"**レート域でGo**（j={best + 1}付近）" if c[best] >= MIN_SCENES else "どのレートでも基準に届かない")
        lines.append(f"| {name} | " + " | ".join(f"{v}/8" for v in c) + f" | {verdict} |")
    if complete:
        population = [r for r in data if r["population"]]
        lines += [""] + [f"- {name}の上限の最大値：{max(population, key=lambda r: r[key])[key]:.2f}%"
                         f"（{max(population, key=lambda r: r[key])['scene']} λ={max(population, key=lambda r: r[key])['lambda']}）"
                         for key, name in PROPOSALS]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table(rows()))
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
