"""G1 table for E002 (Pilot 0 headroom) from every `outputs/E002/**/pilot0.json`.

Applies the pre-registered rules in docs/experiments/E002_pilot0_headroom.md and rewrites
the note's `<!-- results:start -->` block.

    python -m gsclab.analysis.pilot0_summary
"""
import json

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links

GO_THRESHOLD_PCT = 5.0
G1_SCENES = ("playroom", "bicycle", "garden")


def headroom(p: dict) -> dict:
    """Upper bounds as % of the whole bitstream, as defined in the E002 note."""
    total_bits = 8 * p["ledger"]["total"]
    n = p["anchors"]
    orbit = p["orbit"]
    rotation = 100 * n * orbit["tc_standardised_residual_bits_per_anchor"] / total_bits
    steps = 100 * n * orbit["high_rate_step_allocation_gain_bits_per_anchor"] / total_bits
    reco_best, reco_where = float("-inf"), ""
    for m, entry in p["reco"]["prototypes"].items():
        for key, where in (("net_saving_pct_of_total_per_anchor_assignment", "anchor"),
                           ("block8_net_saving_pct_of_total", "8³"),
                           ("block16_net_saving_pct_of_total", "16³")):
            if entry[key] > reco_best:
                reco_best, reco_where = entry[key], f"{where}, M={m}"
    label = p["set"]["label_information_pct_of_total"]
    order = p["set"]["log2_k_factorial_pct_of_total"]
    spatial = max(v["net_saving_pct_of_total"] for v in p["exploratory"]["spatial"].values()
                  if isinstance(v, dict))
    return {
        "orbit_rotation": rotation, "orbit_steps": steps, "orbit": rotation + steps,
        "reco": reco_best, "reco_where": reco_where,
        "set_label": label, "set_order": order, "set": label + order,
        "spatial": spatial,
        "latent_share": 100 * p["ledger"]["anchor_latent"] / p["ledger"]["total"],
    }


def rows():
    """Every probe; `g1` marks the pre-registered population (official int runs of E001)."""
    out = []
    for path in sorted(OUTPUTS.glob("E002/*/*/*/pilot0.json")):
        dataset, scene, run = path.parts[-4], path.parts[-3], path.parts[-2]
        p = json.loads(path.read_text())
        source = p["run"].split("/")[0]
        out.append({"dataset": dataset, "scene": scene, "run": run, "path": path, "source": source,
                    "g1": source == "E001" and run.startswith("int_"),
                    "total": p["ledger"]["total"], "anchors": p["anchors"], **headroom(p)})
    return out


def verdict(value: float) -> str:
    return "no-go" if value < GO_THRESHOLD_PCT else "上限は基準以上"


HEADER = ["| dataset | scene | run | 全体 B | anchors | latent % | Orbit 回転+ステップ | ReCo-A 最良 | Set ラベル+順序 | 空間文脈（探索） | W&B |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]


def table_rows(data, links) -> list[str]:
    lines = []
    for r in data:
        url = links.get(str(r["path"].relative_to(ROOT)), "")
        lines.append(
            f"| {r['dataset']} | {r['scene']} | {r['source']}/{r['run']} | {r['total']:,} | {r['anchors']:,} | {r['latent_share']:.1f} "
            f"| {r['orbit_rotation']:.2f}+{r['orbit_steps']:.2f} = **{r['orbit']:.2f}** "
            f"| **{r['reco']:.2f}**（{r['reco_where']}） "
            f"| {r['set_label']:.2f}+{r['set_order']:.2f} = **{r['set']:.2f}** "
            f"| {r['spatial']:.2f} | {link(url)} |")
    return lines


def table() -> str:
    links = wandb_links()
    everything = rows()
    data = [r for r in everything if r["g1"]]
    lines = ["### G1集計（`python -m gsclab.analysis.pilot0_summary` が自動生成。値は全体ビットに対する上限%）", "",
             *HEADER, *table_rows(data, links)]
    present = {r["scene"] for r in data}
    missing = [s for s in G1_SCENES if s not in present]
    lines += ["", "判定（事前固定の規則：上限 < 5% → no-go）："]
    for key, name in (("orbit", "Orbit"), ("reco", "ReCo-A"), ("set", "Set")):
        per_scene = ", ".join(f"{r['scene']} {verdict(r[key])}" for r in data)
        lines.append(f"- **{name}**：{per_scene}")
    if missing:
        lines.append(f"- G1の必須シーンのうち未完了：{', '.join(missing)}（揃うまで最終判定はしない）")
    extra = [r for r in everything if not r["g1"]]
    if extra:
        lines += ["", "#### 参考：G1対象外のrun（事前登録の母集団＝E001の公式int版ではない。判定には使わない）", "",
                  *HEADER, *table_rows(extra, links)]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTES / "E002_pilot0_headroom.md", table())
    print("updated E002 G1 table")


if __name__ == "__main__":
    main()
