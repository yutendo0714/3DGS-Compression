"""E092 (docs/experiments/E092_fcgs_combined_head.md): the head that reads E084's memory with everything the decoder has (EPA: the
errors kept beside the symbols, the source inferred from the row's symbols decoded before, FM's errors on them as a context) against
M and against itself without one of these parts, each trained and measured beside it in the same runs.

  outputs/E092/stage1/seed<s>/results.json   gsclab.fcgs_combined_train mode=train: "dev_rows", as E091's stage 1
  outputs/E092/stage2/seed<s>/results.json   mode=scenes on heldout100f: per scene and stream "ideal" and "coded" bits of FM, M and
                                              every arm on every row

The criteria are E084-E091's (fcgs_posterior_source.criteria) on the main symbols' coder's bits: per scene s_i = 100 (B_ref - B_EPA) /
B_ref, the two seeds averaged; 1. mean(s) > 2 SE(s); 2. every leave-one-out mean > 0; 3. each seed's mean > 0; 4. mean(s) >= 0.5 %
(1-3 alone: "a small effect").

    python -m gsclab.analysis.fcgs_combined_head            # the note's block
"""
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_error_readers import SEEDS, STREAMS, arms_of, dev_runs, dev_savings, savings, total
from .fcgs_posterior_source import cell, criteria, stats

NOTE = NOTES / "E092_fcgs_combined_head.md"
ROOT = OUTPUTS / "E092"
FULL = "EPA"
HYPOTHESES = (("H92-T", "M"), ("H92-F", "FA"), ("H92-P", "EA"), ("H92-E", "VPA"), ("H92-C", "CPA"))        # the full head against


def named(arms: list, kind: str) -> str:
    """The run's arm of a kind ("EPA" -> "EPA.net"); the memory itself is "M"."""
    return kind if kind == "M" else next(a for a in arms if a.split(".")[0] == kind)


def stage1_lines(folder: Path = ROOT / "stage1") -> list[str]:
    lines = ["### 第1段（dev、引いた行の理想のビット。記述）", ""]
    runs = dev_runs(folder)
    if not runs:
        return lines + ["- まだない。", ""]
    arms, sets = arms_of(runs), (STREAMS, *((s,) for s in STREAMS))
    lines += [f"- seed：{'、'.join(str(s) for s in runs)}。数字は、FMの主な記号のビットに対するポイント（streamの列は、そのstreamのFMのビットに対する%）。"
              "seedを平均し、シーンの平均 ± SE（正のシーン）。", "", "| 比べ | 主な記号 | fea | feq | geo |", "|---|---|---|---|---|"]
    pairs = [("FM", "M"), *(("M", a) for a in arms), *((named(arms, k), named(arms, FULL)) for _, k in HYPOTHESES[1:])]
    lines += [f"| {arm} vs {ref} | " + " | ".join(cell(stats(list(dev_savings(runs, ref, arm, "FM", ss).values()))) for ss in sets) + " |"
              for ref, arm in pairs]
    lines += ["", "段ごと（主な記号。その段のFMのビットに対する%）："]
    for ref in ("M", named(arms, "FA")):
        lines.append(f"- {named(arms, FULL)} vs {ref}：" + "、".join(
            f"段{t} {cell(stats(list(dev_savings(runs, ref, named(arms, FULL), 'FM', STREAMS, [t]).values())))}" for t in (1, 2, 3)) + "。")
    return lines + [""]


def stage2_lines(folder: Path = ROOT / "stage2") -> list[str]:
    lines = ["### 第2段（heldout100f。判定）", ""]
    runs = {seed: json.loads((folder / f"seed{seed}" / "results.json").read_text())["fcgs"] for seed in SEEDS
            if (folder / f"seed{seed}" / "results.json").exists()}
    if len(runs) < len(SEEDS):
        return lines + ["- seed 0と1の2本が揃ってから。", ""]
    arms = runs[0]["arms"]
    assert arms == runs[1]["arms"], (arms, runs[1]["arms"])
    full, scenes = named(arms, FULL), {seed: r["scenes"] for seed, r in runs.items()}
    lines += ["| 仮説 | 比べ（実バイト） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|---|---|"]
    for name, kind in HYPOTHESES:
        ref = named(arms, kind)
        r = criteria({seed: savings(sc, ref, full) for seed, sc in scenes.items()})
        marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
        means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values()).replace("-", "−")
        lines.append(f"| {name} | {full} vs {ref} | {cell(r['stats'])} | {means} | " + " | ".join(marks) + f" | **{r['verdict']}** |")
    lines += ["", "記述（読み方には使わない。seed 0と1のそれぞれ）：", ""]
    for seed, sc in scenes.items():
        lines.append(f"- seed {seed}（{len(sc)}シーン）：")
        rows = [(f"{full} vs {named(arms, k)}（実バイト、{s}）", named(arms, k), full, "coded", (s,)) for k in ("M", "FA") for s in STREAMS]
        rows += [(f"{a} vs M（実バイト）", "M", a, "coded", STREAMS) for a in arms if a != full]
        rows += [("M vs FM（理想のビット）", "FM", "M", "ideal", STREAMS)] + [(f"{a} vs FM（理想のビット）", "FM", a, "ideal", STREAMS) for a in arms]
        lines += [f"  - {label}：{cell(stats(list(savings(sc, ref, arm, kind, streams).values())))}%。" for label, ref, arm, kind, streams in rows]
        ratio = {a: sum(total(v, "coded", a) for v in sc.values()) / sum(total(v, "ideal", a) for v in sc.values()) for a in ("M", *arms)}
        lines.append("  - 実バイト / 理想のビット：" + "、".join(f"{a} {x:.4f}" for a, x in ratio.items()) + "。")
    return lines + [""]


def block() -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_combined_head` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    return "\n".join(head + stage1_lines() + stage2_lines()) + "\n"


def main() -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
