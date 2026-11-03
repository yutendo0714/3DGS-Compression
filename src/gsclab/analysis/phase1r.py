"""Phase 1R tables: E007 (Set-R, intra-anchor offsets) and E008 (ReCo-R, shared structure).

Applies the pre-registered rules of docs/experiments/E007_set_offset_geometry.md and
E008_reco_attributes.md and rewrites each note's results block.

    python -m gsclab.analysis.phase1r
"""
import json

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links
from .encode_steps import POPULATION

COMPONENT_PCT, GO_PCT, MAJORITY = 1.0, 5.0, 3


def load(exp: str, filename: str) -> dict[str, dict]:
    return {json.loads(p.read_text())["run"]: {**json.loads(p.read_text()), "path": p}
            for p in sorted(OUTPUTS.glob(f"{exp}/*/*/*/{filename}"))}


def missing(data: dict) -> list[str]:
    return [run for run in POPULATION if run not in data]


def e007_table() -> str:
    links, data = wandb_links(), load("E007", "set_offsets.json")
    lines = ["### 集計（`python -m gsclab.analysis.phase1r` が自動生成）", "",
             "| run | active slot | 先行slotあり | offset stream（全体比） | 線形：R² / stream削減 / 正味（全体比） "
             "| MLP：R² / stream削減 / 正味（全体比） | W&B |", "|---|---|---|---|---|---|---|"]
    for run, r in data.items():
        cells = [f"{r[k]['r2_per_coordinate_mean']:.3f} / {r[k]['stream_bits_reduction_pct']:.2f}% / "
                 f"{r[k]['net_saving_pct_of_total']:+.2f}%" for k in ("linear", "mlp")]
        lines.append(f"| {run} | {r['active_slots']:,} | {100 * r['fraction_with_earlier_slot']:.1f}% "
                     f"| {100 * r['offset_stream_share_of_total']:.1f}% | {cells[0]} | {cells[1]} "
                     f"| {link(links.get(str(r['path'].relative_to(ROOT)), ''))} |")
    lines.append("")
    if missing(data):
        lines.append(f"- 判定：対象4 runが揃ってから（未完了：{', '.join(missing(data))}）")
    else:
        best = {run: max(data[run][k]["net_saving_pct_of_total"] for k in ("linear", "mlp")) for run in POPULATION}
        ok = [run for run in POPULATION if best[run] >= COMPONENT_PCT]
        lines += ["- 正味の削減（線形・MLPの良い方）：" + "、".join(f"{run.split('/')[2]} {v:+.2f}%" for run, v in best.items()),
                  f"- H7（{COMPONENT_PCT:g}%以上が{MAJORITY}/4 run以上）：{'成立' if len(ok) >= MAJORITY else '不成立'}（{len(ok)}/4）"]
    return "\n".join(lines) + "\n"


def e008_table() -> str:
    links, data = wandb_links(), load("E008", "reco_attributes.json")
    streams = ("anchor_latent", "offset", "gaussian_scaling")
    lines = ["### Stage A 集計（`python -m gsclab.analysis.phase1r` が自動生成。値は全体ビットに対する正味の削減%）", "",
             "| run | stream | 全体比 | prototype 要素ごと（M=16/64/256） | 8³ブロック | 16³ブロック | 2パス空間文脈（k=1/4/8） | 最良 | W&B |",
             "|---|---|---|---|---|---|---|---|---|"]
    for run, r in data.items():
        url = link(links.get(str(r["path"].relative_to(ROOT)), ""))
        for name in streams:
            s = r["streams"][name]
            proto = {m: s["prototype"][m] for m in ("16", "64", "256")}
            cell = lambda key: " / ".join(f"{proto[m][key]:+.2f}" for m in proto)
            spatial = " / ".join(f"{s['spatial'][k]['net_saving_pct_of_total']:+.2f}" for k in ("k1", "k4", "k8")) if "spatial" in s else "—"
            lines.append(f"| {run} | {name} | {s['share_of_total']:.1f}% | {cell('per_element')} | {cell('block8')} "
                         f"| {cell('block16')} | {spatial} | **{s['best_net_saving_pct_of_total']:+.2f}** | {url} |")
    lines.append("")
    if missing(data):
        lines.append(f"- 判定：対象4 runが揃ってから（未完了：{', '.join(missing(data))}）")
        return "\n".join(lines) + "\n"
    candidates = [name for name in streams
                  if sum(data[run]["streams"][name]["best_net_saving_pct_of_total"] >= COMPONENT_PCT for run in POPULATION) >= MAJORITY]
    totals = {run: sum(data[run]["streams"][name]["best_net_saving_pct_of_total"] for name in candidates) for run in POPULATION}
    h8 = bool(candidates) and sum(v >= GO_PCT for v in totals.values()) >= MAJORITY
    lines += [f"- 候補stream（{COMPONENT_PCT:g}%以上が{MAJORITY}/4 run以上）：{', '.join(candidates) or 'なし'}",
              "- 候補streamの合計：" + ("、".join(f"{run.split('/')[2]} {v:+.2f}%" for run, v in totals.items()) if candidates else "—"),
              f"- H8（合計 ≥ {GO_PCT:g}% が{MAJORITY}/4 run以上）：{'成立' if h8 else '不成立'}"]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTES / "E007_set_offset_geometry.md", e007_table())
    replace_block(NOTES / "E008_reco_attributes.md", e008_table())
    print("updated E007 and E008 tables")


if __name__ == "__main__":
    main()
