"""E092 (docs/experiments/E092_fcgs_combined_head.md): the head that reads the rows decoded before with everything the decoder has, over
the memory R (everything decoded before: the scene's earlier parts, the row's own stage up to its sub-stage), against E084's M and
against itself without one of its parts, each trained and measured beside it.

  outputs/E092/stage1/<R|M>/seed<s>/results.json   gsclab.fcgs_combined_train mode=train over the memory: "dev_rows", per dev scene the
                                                    parts' drawn rows: ideal bits of FM, the memory's own mixture and every arm by stage
  outputs/E092/stage2/<R|M>/seed<s>/results.json   mode=scenes on heldout100f: per scene and stream "ideal" and "coded" bits on every
                                                    row (FM, the memory's own mixture, the full head) and, "on_share", on one file in
                                                    four (every arm; the same files in both runs and for both seeds)

The criteria are E084-E091's (fcgs_posterior_source.criteria) on the main symbols' coder's bits: per scene s_i = 100 (B_ref - B_full) /
B_ref, the two seeds averaged; 1. mean(s) > 2 SE(s); 2. every leave-one-out mean > 0; 3. each seed's mean > 0; 4. mean(s) >= 0.5 %
(1-3 alone: "a small effect"). H92-D asks the reverse, whether the head without M's own loses less than LOSS: mean + 2 SE < LOSS.

    python -m gsclab.analysis.fcgs_combined_head            # the note's block
"""
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_error_readers import SEEDS, STREAMS, rows_bits
from .fcgs_posterior_source import cell, criteria, stats

NOTE = NOTES / "E092_fcgs_combined_head.md"
ROOT = OUTPUTS / "E092"
FULL = ("R", "EPADK.att")
# name, (run, arm) the full head is compared with, whether every row was measured for both, what it asks
HYPOTHESES = (("H92-T", ("M", "M"), True, "E084の記憶と頭"), ("H92-F", ("R", "FAK.att"), False, "記憶を隠す"),
              ("H92-R", ("M", "EPADK.att"), False, "記憶の範囲をMの候補に戻す"), ("H92-P", ("R", "EADK.att"), False, "写し元の推定を抜く"),
              ("H92-E", ("R", "VPADK.att"), False, "外れを抜く"), ("H92-C", ("R", "CPADK.att"), False, "写しの山を抜く"),
              ("H92-K", ("R", "EPAD.att"), False, "復号した色を抜く"), ("H92-A", ("R", "EPDK.att"), False, "行の中の文脈を抜く"),
              ("H92-N", ("R", "EPADK.net"), False, "注意を抜く"))
WITH_HEAD, WITHOUT_HEAD, LOSS = ("M", "EPAK.att"), ("M", "EPADK.att"), 0.2                       # H92-D, over M's candidates


def label(which: tuple) -> str:
    return "M" if which == ("M", "M") else f"{which[0]}.{which[1]}"


# ---------------------------------------------------------------- stage 1

def dev_runs(folder: Path = ROOT / "stage1") -> dict:
    """{seed: {memory: dev_rows}} of the seeds whose two runs are there."""
    out = {}
    for seed in SEEDS:
        files = {m: folder / m / f"seed{seed}" / "results.json" for m in ("R", "M")}
        if all(f.exists() for f in files.values()):
            out[seed] = {m: json.loads(f.read_text())["fcgs"]["dev_rows"] for m, f in files.items()}
    return out


def dev_savings(runs: dict, ref: tuple, arm: tuple, streams=STREAMS, stages=range(4)) -> list:
    """Per scene 100 (B_ref - B_arm) / B_FM on the drawn rows (the same ones for both memories), the seeds averaged."""
    scenes = sorted(set.intersection(*(set(r[m]) for r in runs.values() for m in r)))

    def bits(seed: int, sid: str, which: tuple) -> float:
        return rows_bits(runs[seed][which[0]][sid], which[1], streams, stages)

    return [sum(100.0 * (bits(k, sid, ref) - bits(k, sid, arm)) / bits(k, sid, ("M", "FM")) for k in runs) / len(runs) for sid in scenes]


def stage1_lines(folder: Path = ROOT / "stage1") -> list[str]:
    lines = ["### 第1段（dev、引いた行の理想のビット。記述）", ""]
    runs = dev_runs(folder)
    if not runs:
        return lines + ["- まだない。", ""]
    for seed, per in runs.items():                                      # both memories' files hold the same rows
        for sid, parts in per["M"].items():
            a, b = rows_bits(parts, "FM"), rows_bits(per["R"][sid], "FM")
            assert abs(a - b) < 1e-5 * a, (seed, sid, a, b)
    lines += [f"- seed：{'、'.join(str(s) for s in runs)}。数字は、FMの主な記号のビットに対するポイント（streamの列は、そのstreamのFMのビットに対する%）。"
              "seedを平均し、シーンの平均 ± SE（正のシーン）。", "", "| 比べ | 主な記号 | fea | feq | geo |", "|---|---|---|---|---|"]
    pairs = [(FULL, ("M", "FM")), (("M", "M"), ("M", "FM")), *((FULL, ref) for _, ref, _, _ in HYPOTHESES), (WITH_HEAD, WITHOUT_HEAD)]
    lines += [f"| {label(arm)} vs {'FM' if ref[1] == 'FM' else label(ref)} | "
              + " | ".join(cell(stats(dev_savings(runs, ref, arm, ss))) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |" for arm, ref in pairs]
    lines += ["", "段ごと（主な記号。その段のFMのビットに対する%）："]
    for ref in (("M", "M"), ("M", "EPADK.att"), ("R", "FAK.att")):
        lines.append(f"- {label(FULL)} vs {label(ref)}：" + "、".join(f"段{t} {cell(stats(dev_savings(runs, ref, FULL, STREAMS, [t])))}" for t in range(4)) + "。")
    return lines + [""]


# ---------------------------------------------------------------- stage 2

def held_runs(folder: Path = ROOT / "stage2") -> dict:
    out = {}
    for seed in SEEDS:
        files = {m: folder / m / f"seed{seed}" / "results.json" for m in ("R", "M")}
        if all(f.exists() for f in files.values()):
            out[seed] = {m: json.loads(f.read_text())["fcgs"]["scenes"] for m, f in files.items()}
    return out


def total(record: dict, name: str, kind: str, shared: bool, streams=STREAMS) -> float:
    return sum((record[s]["on_share"] if shared else record[s])[kind][name] for s in streams)


def savings(run: dict, ref: tuple, arm: tuple, shared: bool, kind: str = "coded", streams=STREAMS) -> dict:
    """{scene: 100 (B_ref - B_arm) / B_ref} of one seed's two runs."""
    assert set(run["R"]) == set(run["M"]), "the runs' scenes differ"
    out = {}
    for sid in run["R"]:
        if shared:
            assert all(run["R"][sid][s]["on_share"]["rows"] == run["M"][sid][s]["on_share"]["rows"] for s in STREAMS), sid
        a, b = (total(run[m][sid], name, kind, shared, streams) for m, name in (ref, arm))
        if a > 0:
            out[sid] = 100.0 * (a - b) / a
    return out


def stage2_lines(folder: Path = ROOT / "stage2") -> list[str]:
    lines = ["### 第2段（heldout100f。判定）", ""]
    runs = held_runs(folder)
    if len(runs) < len(SEEDS):
        return lines + ["- seed 0と1の、RとMの4本が揃ってから。", ""]
    full = label(FULL)
    lines += ["| 仮説 | 比べ（実バイト） | 測った行 | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, ref, every, asks in HYPOTHESES:
        r = criteria({seed: savings(run, ref, FULL, not every) for seed, run in runs.items()})
        marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
        means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values()).replace("-", "−")
        lines.append(f"| {name} | {full} vs {label(ref)}（{asks}） | {'全部' if every else '1/4'} | {cell(r['stats'])} | {means} | " + " | ".join(marks) + f" | **{r['verdict']}** |")
    per_seed = {seed: savings(run, WITHOUT_HEAD, WITH_HEAD, True) for seed, run in runs.items()}
    scenes = sorted(set.intersection(*(set(v) for v in per_seed.values())))
    st = stats([sum(v[sid] for v in per_seed.values()) / len(per_seed) for sid in scenes])
    most = st["mean"] + 2 * st["se"]
    lines += ["", f"- H92-D（Mの頭を使わない損）：{label(WITH_HEAD)} vs {label(WITHOUT_HEAD)} {cell(st)}%。平均 + 2 SE = " + f"{most:+.3f}".replace("-", "−")
              + f"%、限り{LOSS}% → **{'使わなくてよい' if most < LOSS else '損がある'}**。"]
    lines += ["", "記述（読み方には使わない。seed 0と1のそれぞれ）：", ""]
    for seed, run in runs.items():
        lines.append(f"- seed {seed}（{len(run['R'])}シーン）：")
        rows = [(f"{full} vs M（実バイト、{s}）", ("M", "M"), FULL, False, "coded", (s,)) for s in STREAMS]
        rows += [(f"{full} vs FM（実バイト）", ("R", "R"), FULL, False, "coded", STREAMS), (f"{full} vs FM（理想のビット）", ("R", "FM"), FULL, False, "ideal", STREAMS),
                 ("M vs FM（理想のビット）", ("M", "FM"), ("M", "M"), False, "ideal", STREAMS)]
        rows += [(f"{full} vs {label(ref)}（理想のビット、1/4）", ref, FULL, True, "ideal", STREAMS) for _, ref, every, _ in HYPOTHESES if not every]
        lines += [f"  - {text}：{cell(stats(list(savings(run, ref, arm, shared, kind, streams).values())))}%。" for text, ref, arm, shared, kind, streams in rows]
        ratio = {label(w): sum(total(v, w[1], "coded", False) for v in run[w[0]].values()) / sum(total(v, w[1], "ideal", False) for v in run[w[0]].values())
                 for w in (("M", "M"), FULL)}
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
