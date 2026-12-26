"""E091 (docs/experiments/E091_fcgs_error_memory.md): stage 1's choice of the form (dev) and stage 2's verdict (heldout100f):
E084's M, read as it is, against readers of its memory that also use what FM predicted at every remembered row (E.<form>),
and against their control whose memory holds the symbols only (V.<form>).

  outputs/E091/stage1/seed<s>/results.json   gsclab.fcgs_error_train mode=train: "dev_rows", per dev scene the parts' drawn
                                              rows: ideal bits of FM, M and every arm on the channels that move, by stage
  outputs/E091/stage2/seed<s>/results.json   mode=scenes on heldout100f: per scene and stream "ideal" and "coded" bits of
                                              FM, M, E.<form> and V.<form> on every row

The note's rules (fixed before any run). The form: the mean over dev's scenes and the seeds of E.<form>'s saving over M, in %
of M's main bits; the simplest form (const, net, att) within TIE points of the best one. The verdict: per scene s_i = 100
(B_ref - B_arm) / B_ref on the main symbols' coder's bits (fea + feq + geo), the two seeds averaged; 1. mean(s) > 2 SE(s);
2. every leave-one-out mean > 0; 3. each seed's mean > 0; 4. mean(s) >= 0.5 % (1-3 alone: "a small effect"). H91-T: E vs M;
H91-E: E vs V.

    python -m gsclab.analysis.fcgs_error_readers            # the note's block
    python -m gsclab.analysis.fcgs_error_readers --form     # the chosen form alone (the queue reads it)
"""
import json
import sys
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_posterior_source import cell, criteria, stats

NOTE = NOTES / "E091_fcgs_error_memory.md"
ROOT = OUTPUTS / "E091"
STREAMS = ("fea", "feq", "geo")
SEEDS = (0, 1)
FORMS = ("const", "net", "att")          # from the simplest
TIE = 0.05


# ---------------------------------------------------------------- stage 1

def rows_bits(parts: list[dict], arm: str, streams=STREAMS, stages=range(4)) -> float:
    """A dev scene's bits under an arm, each part's drawn rows scaled to its rows (stage 0 has no memory: FM's bits)."""
    out = 0.0
    for part in parts:
        for s in streams:
            v = part[s]
            out += (sum(v["bits"][arm][t] for t in stages) + (v["fm0"] if 0 in stages else 0)) * v["part_rows"] / v["drawn"]
    return out


def dev_savings(runs: dict, ref: str, arm: str, base: str, streams=STREAMS, stages=range(4)) -> dict:
    """{scene: 100 (B_ref - B_arm) / B_base}, the seeds averaged."""
    scenes = sorted(set.intersection(*(set(r) for r in runs.values())))
    b = {name: {(k, sid): rows_bits(r[sid], name, streams, stages) for k, r in runs.items() for sid in scenes}
         for name in {ref, arm, base}}
    return {sid: sum(100.0 * (b[ref][k, sid] - b[arm][k, sid]) / b[base][k, sid] for k in runs) / len(runs) for sid in scenes}


def dev_runs(folder: Path = ROOT / "stage1") -> dict:
    out = {}
    for seed in SEEDS:
        f = folder / f"seed{seed}" / "results.json"
        if f.exists():
            out[seed] = json.loads(f.read_text())["fcgs"]["dev_rows"]
    return out


def arms_of(runs: dict) -> list[str]:
    first = next(iter(next(iter(runs.values())).values()))[0]
    return [a for a in first[STREAMS[0]]["bits"] if a not in ("FM", "M")]


def choose(runs: dict) -> tuple[str, dict]:
    """(the form, {form: E.<form>'s mean dev saving over M in % of M's main bits})."""
    means = {f: stats(list(dev_savings(runs, "M", f"E.{f}", "M").values()))["mean"] for f in FORMS if f"E.{f}" in arms_of(runs)}
    best = max(means.values())
    return next(f for f in FORMS if f in means and means[f] >= best - TIE), means


def stage1_lines(folder: Path = ROOT / "stage1") -> list[str]:
    lines = ["### 第1段（dev、引いた行の理想のビット。形を選ぶ）", ""]
    runs = dev_runs(folder)
    if not runs:
        return lines + ["- まだない。", ""]
    lines += [f"- seed：{'、'.join(str(s) for s in runs)}。数字は、Mの主な記号のビットに対する節約（%。streamの列は、そのstreamのMのビットに対する%）。"
              "seedを平均し、シーンの平均 ± SE（正のシーン）。", "",
              "| 腕 | 主な記号 | fea | feq | geo |", "|---|---|---|---|---|"]
    arms = arms_of(runs)
    for a in arms:
        lines.append(f"| {a} vs M | " + " | ".join(cell(stats(list(dev_savings(runs, "M", a, "M", ss).values())))
                                                    for ss in (STREAMS, *((s,) for s in STREAMS))) + " |")
    for f in FORMS:
        if f"E.{f}" in arms and f"V.{f}" in arms:
            lines.append(f"| E.{f} vs V.{f} | " + " | ".join(cell(stats(list(dev_savings(runs, f"V.{f}", f"E.{f}", "M", ss).values())))
                                                              for ss in (STREAMS, *((s,) for s in STREAMS))) + " |")
    lines += ["", "段ごと（主な記号。その段のMのビットに対する%）："]
    for a in arms:
        lines.append(f"- {a} vs M：" + "、".join(f"段{t} {cell(stats(list(dev_savings(runs, 'M', a, 'M', STREAMS, [t]).values())))}"
                                                for t in (1, 2, 3)) + "。")
    lines.append(f"- M vs FM（FMのビットに対する%）：{cell(stats(list(dev_savings(runs, 'FM', 'M', 'FM').values())))}。")
    if len(runs) == len(SEEDS):
        form, means = choose(runs)
        lines += ["", "- 形ごとのEの節約の平均：" + "、".join(f"{f} {m:+.3f}" for f, m in means.items()).replace("-", "−")
                  + f"。規則（最も良い形から{TIE}ポイント以内の、最も簡単な形）で選ばれた形：**{form}**。"]
    return lines + [""]


# ---------------------------------------------------------------- stage 2

def total(scene: dict, kind: str, arm: str, streams=STREAMS) -> float:
    return sum(scene[s][kind][arm] for s in streams)


def savings(scenes: dict, ref: str, arm: str, kind: str = "coded", streams=STREAMS) -> dict:
    return {sid: 100.0 * (total(v, kind, ref, streams) - total(v, kind, arm, streams)) / total(v, kind, ref, streams)
            for sid, v in scenes.items() if total(v, kind, ref, streams) > 0}


def stage2_lines(folder: Path = ROOT / "stage2") -> list[str]:
    lines = ["### 第2段（heldout100f。判定）", ""]
    runs = {}
    for seed in SEEDS:
        f = folder / f"seed{seed}" / "results.json"
        if f.exists():
            runs[seed] = json.loads(f.read_text())["fcgs"]
    if len(runs) < len(SEEDS):
        return lines + ["- seed 0と1の2本が揃ってから。", ""]
    arms = runs[0]["arms"]
    assert arms == runs[1]["arms"], (arms, runs[1]["arms"])
    e, v = next(a for a in arms if a.startswith("E.")), next(a for a in arms if a.startswith("V."))
    scenes = {seed: r["scenes"] for seed, r in runs.items()}
    lines += ["| 仮説 | 比べ（実バイト） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, ref in (("H91-T", "M"), ("H91-E", v)):
        r = criteria({seed: savings(sc, ref, e) for seed, sc in scenes.items()})
        marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
        means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values()).replace("-", "−")
        lines.append(f"| {name} | {e} vs {ref} | {cell(r['stats'])} | {means} | " + " | ".join(marks) + f" | **{r['verdict']}** |")
    lines += ["", "記述（読み方には使わない。seed 0と1のそれぞれ）：", ""]
    for seed, sc in scenes.items():
        lines.append(f"- seed {seed}（{len(sc)}シーン）：")
        for label, ref, arm, kind, streams in (
                [(f"{e} vs M（理想のビット）", "M", e, "ideal", STREAMS), (f"{e} vs {v}（理想のビット）", v, e, "ideal", STREAMS),
                 (f"{v} vs M（実バイト）", "M", v, "coded", STREAMS)]
                + [(f"{e} vs {ref}（実バイト、{s}）", ref, e, "coded", (s,)) for ref in ("M", v) for s in STREAMS]
                + [("M vs FM（理想のビット）", "FM", "M", "ideal", STREAMS), (f"{e} vs FM（理想のビット）", "FM", e, "ideal", STREAMS)]):
            lines.append(f"  - {label}：{cell(stats(list(savings(sc, ref, arm, kind, streams).values())))}%。")
        ratio = {a: sum(total(v_, "coded", a) for v_ in sc.values()) / sum(total(v_, "ideal", a) for v_ in sc.values()) for a in ("M", e, v)}
        lines.append("  - 実バイト / 理想のビット：" + "、".join(f"{a} {x:.4f}" for a, x in ratio.items()) + "。")
    return lines + [""]


def block() -> str:
    head = ["### 集計（`python -m gsclab.analysis.fcgs_error_readers` が自動生成。事前に固定した規則と基準をそのまま当てる）", ""]
    return "\n".join(head + stage1_lines() + stage2_lines()) + "\n"


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if "--form" in argv:
        runs = dev_runs()
        assert len(runs) == len(SEEDS), f"stage 1 has {len(runs)} of {len(SEEDS)} seeds"
        print(choose(runs)[0])
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
