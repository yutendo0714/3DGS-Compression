"""E089 (docs/experiments/E089_fcgs_center_offset.md): phase 1's description (dev) and phase 2's verdict
(heldout100f): MO (gsclab.fcgs_center_offset: E084's M frozen, each copied centre corrected by a learnt shared
network) against M (E084's M at 40,000 steps, evaluated on heldout100f by E088).

  outputs/E089/phase1/lmb0.0004/MO_seed<s>/results.json        MO's training; "dev": every part of the dev scenes;
                                                                metrics.jsonl: the curve (test_dev_saving per 5,000)
  outputs/E084/phase1/lmb0.0004/M_seed<s>_40k/results.json      M's dev evaluation (the same code)
  outputs/E089/phase2/lmb0.0004/MO_seed<s>/results.json        heldout100f, every part, with the coder ("scenes")
  outputs/E088/phase2/lmb0.0004/M_seed<s>/results.json         E088's evaluation of M on heldout100f (the same code)

The note's rule (fixed before any run): per scene s_i = 100 (B_M - B_MO) / B_M on the main symbols' coder's bits
(fea + feq + geo), the two seeds averaged; 1. mean(s) > 2 SE(s); 2. every leave-one-out mean > 0; 3. each seed's
mean > 0; 4. mean(s) >= 0.5 % (1-3 alone: "a small effect"). H89-O: MO vs M meets 1-4. "Copying suffices" (the
equivalence reading): mean(s) + 2 SE(s) < 0.25 % and each seed's mean < 0.25 %. Phase 1 is descriptive; its curve
check: MO's dev saving rose by >= 0.05 points over its last 5,000 steps -> "possibly under-trained" (recorded only).

    python -m gsclab.analysis.fcgs_center_offset        # the note's block
"""
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_copy_context import fm_agreement, load, paired
from .fcgs_posterior_source import cell, criteria, stats

NOTE = NOTES / "E089_fcgs_center_offset.md"
ROOT = OUTPUTS / "E089"
E084 = OUTPUTS / "E084" / "phase1" / "lmb0.0004"
E088 = OUTPUTS / "E088" / "phase2" / "lmb0.0004"
STREAMS = ("fea", "feq", "geo")
SEEDS = (0, 1)
EQUIVALENT = 0.25      # % of M's bytes: below it with 2 SE, learnt centres add nothing worth a network
CURVE_RISE = 0.05      # points of dev saving over the last 5,000 steps: "possibly under-trained"


def equivalence(r: dict) -> bool:
    """The note's equivalence reading on criteria()'s result: mean + 2 SE < EQUIVALENT and each seed below it."""
    st = r["stats"]
    return st["mean"] + 2 * st["se"] < EQUIVALENT and all(m < EQUIVALENT for m in r["seed_means"].values())


def curve_rise(metrics: Path) -> float | None:
    """MO's dev saving (test_dev_saving, %) at its last curve point minus 5,000 steps earlier, or None."""
    if not metrics.exists():
        return None
    points = {}
    for line in metrics.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "test_dev_saving" in r:
                points[r["iteration"]] = r["test_dev_saving"]
    if not points:
        return None
    last = max(points)
    return points[last] - points[last - 5000] if last - 5000 in points else None


def phase1_lines(folder: Path = ROOT / "phase1" / "lmb0.0004", e084: Path = E084) -> list[str]:
    lines = ["### 第1段（dev、理想のビット。記述、判定に使わない）", ""]
    any_run = False
    for seed in SEEDS:
        mo = load(folder / f"MO_seed{seed}" / "results.json", "dev")
        m = load(e084 / f"M_seed{seed}_40k" / "results.json", "dev")
        if mo is None:
            continue
        any_run = True
        lines.append(f"- seed {seed}（{len(mo)}シーン）：")
        rows = [("MO vs FM", mo, mo, "fm", "ideal")]
        if m is not None:
            rows.append(("MO vs M（中心を学ぶこと）", m, mo, "ideal", "ideal"))
        for label, ref, arm, rk, ak in rows:
            lines.append(f"  - {label}：{cell(stats(list(paired(ref, arm, rk, ak).values())))}%。streamごと："
                         + "、".join(f"{s} {cell(stats(list(paired(ref, arm, rk, ak, (s,)).values())))}"
                                    for s in STREAMS) + "。")
        rise = curve_rise(folder / f"MO_seed{seed}" / "metrics.jsonl")
        if rise is not None:
            lines.append(f"  - 学びの曲線（devの5シーンの最初の部分）：最後の5,000回の減りの伸び {rise:+.3f}ポイント"
                         + ("（0.05以上：学びが足りない可能性）" if rise >= CURVE_RISE else "（0.05未満）") + "。")
    if not any_run:
        lines.append("- まだない。")
    return lines + [""]


def phase2_lines(folder: Path = ROOT / "phase2" / "lmb0.0004", e088: Path = E088) -> list[str]:
    lines = ["### 第2段（heldout100f。判定）", ""]
    runs = {}
    for seed in SEEDS:
        runs[("MO", seed)] = load(folder / f"MO_seed{seed}" / "results.json", "scenes")
        runs[("M", seed)] = load(e088 / f"M_seed{seed}" / "results.json", "scenes")
    if not all(v is not None for v in runs.values()):
        return lines + ["- MOとM（E088の評価）の、seed 0と1の4本が揃ってから。", ""]
    per_seed = {seed: paired(runs[("M", seed)], runs[("MO", seed)], "coded", "coded") for seed in SEEDS}
    r = criteria(per_seed)
    marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
    means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values())
    eq = equivalence(r)
    lines += ["| 仮説 | 比べ（実バイト） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |",
              "|---|---|---|---|---|---|---|---|---|",
              f"| H89-O | MO vs M | {cell(r['stats'])} | {means} | " + " | ".join(marks) + f" | **{r['verdict']}** |",
              "", f"- 同等の読み（平均 + 2 SE < {EQUIVALENT}%、seedごとの平均も{EQUIVALENT}%未満）："
              + ("**成り立つ（写すことで足りる）**" if eq else "成り立たない") + "。", "",
              "記述（読み方には使わない。seed 0と1のそれぞれ）：", ""]
    for seed in SEEDS:
        m, mo = runs[("M", seed)], runs[("MO", seed)]
        lines.append(f"- seed {seed}（{len(set(m) & set(mo))}シーン。2つの評価のFMの理想のビットの差は最大"
                     f"{fm_agreement(mo, m):.1e}）：")
        rows = [("MO vs M（理想のビット）", m, mo, "ideal", "ideal", STREAMS),
                ("MO vs FM（理想のビット）", mo, mo, "fm", "ideal", STREAMS)]
        if all("coded_fm" in mo[sid][s] for sid in mo for s in STREAMS):
            rows.append(("MO vs FM（実バイト。FMの混合を同じ塊で符号化）", mo, mo, "coded_fm", "coded", STREAMS))
        rows += [(f"MO vs M（実バイト、{s}）", m, mo, "coded", "coded", (s,)) for s in STREAMS]
        for label, ref, arm, rk, ak, streams in rows:
            lines.append(f"  - {label}：{cell(stats(list(paired(ref, arm, rk, ak, streams).values())))}%。")
    return lines + [""]


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_center_offset` が自動生成。事前に固定した基準をそのまま当てる）",
             ""]
    return "\n".join(lines + phase1_lines() + phase2_lines()) + "\n"


def main(argv=None) -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
