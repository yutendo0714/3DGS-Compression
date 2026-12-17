"""E087 (docs/experiments/E087_fcgs_window_memory.md): phase 1's description (dev) and phase 2's verdicts (heldout100e)
from gsclab.fcgs_window_memory's results and E085's (the references S and M: the same checkpoints, scenes and code):

  outputs/E087/phase1/lmb0.0004/W_seed<s><suffix>/results.json      W trained; "dev": every part of the 20 dev scenes
  outputs/E087/phase1/lmb0.0004/W_seed<s><suffix>_dev/results.json  W and WP (E086's posterior on W) on dev, ideal
  outputs/E087/phase2/lmb0.0004/W_seed<s>/results.json              W and WP on heldout100e, the coder's bits
  outputs/E085/phase1/lmb0.0004/S_seed<s><suffix>, M_seed<s><suffix>_dev    E085's S and M on dev
  outputs/E085/phase2/lmb0.0004/{S,M}_seed<s>/results.json          E085's S and M on heldout100e, the coder's bits

(<suffix> "_40k" when E084's budget check chose 40,000 steps.) The note's rules (fixed before any run): per scene
s_i = 100 (B_ref - B_X) / B_ref on the main symbols (the three streams), the two seeds averaged; phase 2 on the
coder's bits; criteria 1-4 as E085's (gsclab.analysis.fcgs_scene_memory.criteria). H87-W: W vs S; H87-P: WP vs W.
Phase 1 is descriptive (it does not decide phase 2).

    python -m gsclab.analysis.fcgs_window_memory        # the note's block
"""
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_scene_memory import SEEDS, bits, cell, criteria, load, savings, scene_parts, stats

NOTE = NOTES / "E087_fcgs_window_memory.md"
ROOT = OUTPUTS / "E087"
E085 = OUTPUTS / "E085"


def suffix_of(phase1: Path) -> str | None:
    for suffix in ("_40k", ""):
        if (phase1 / f"W_seed0{suffix}").exists():
            return suffix
    return None


def fm_agreement(a: dict, b: dict) -> tuple[float, int]:
    """(largest relative difference, scenes compared) of FM's bits per scene and seed between two experiments' runs
    {seed: info}: the same scenes, parts and symbols give the same FM bits."""
    worst, n = 0.0, 0
    for seed in SEEDS:
        pa, pb = scene_parts(a[seed]), scene_parts(b[seed])
        for sid in set(pa) & set(pb):
            x, y = bits(pa[sid], "fm"), bits(pb[sid], "fm")
            worst, n = max(worst, abs(x - y) / y), n + 1
    return worst, n


def averaged(per_seed: dict) -> list[float]:
    scenes = sorted(set.intersection(*(set(v) for v in per_seed.values()))) if per_seed else []
    return [sum(per_seed[s][sid] for s in per_seed) / len(per_seed) for sid in scenes]


def phase1_lines(phase1: Path = ROOT / "phase1" / "lmb0.0004",
                 e085: Path = E085 / "phase1" / "lmb0.0004") -> list[str]:
    lines = ["### 第1段（dev。記述。第2段を回すかどうかは決めない）", ""]
    suffix = suffix_of(phase1)
    if suffix is None:
        return lines + ["- Wの2本と、そのdevの評価（WとWP）が揃ってから。", ""]
    w = {seed: load(phase1 / f"W_seed{seed}{suffix}") for seed in SEEDS}
    wd = {seed: load(phase1 / f"W_seed{seed}{suffix}_dev") for seed in SEEDS}
    s = {seed: load(e085 / f"S_seed{seed}{suffix}") for seed in SEEDS}
    m = {seed: load(e085 / f"M_seed{seed}{suffix}_dev") for seed in SEEDS}
    if not all(w.values()) or not all(wd.values()):
        return lines + ["- Wの2本と、そのdevの評価（WとWP）が揃ってから。", ""]
    lines += ["シーンごとの主な記号の理想のビットの節約（%、2つのseedの平均 ± SE、正のシーンの数）：", "",
              "| 比べ | 全部分 | 部分0 | 部分1以降 |", "|---|---|---|---|"]
    runs = {"w": w, "wd": wd, "s": s, "m": m}
    pairs = [("W vs FM", "w", "fm", "w", "W"), ("WP vs W", "wd", "W", "wd", "WP"), ("WP vs FM", "wd", "fm", "wd", "WP")]
    if all(s.values()):
        pairs.insert(0, ("W vs S", "s", "S", "w", "W"))
    if all(m.values()):
        pairs.insert(1 if all(s.values()) else 0, ("W vs M", "m", "M", "w", "W"))
    for label, src_b, kb, src_a, ka in pairs:
        row = [label]
        for which in (None, lambda k: k == 0, lambda k: k >= 1):
            per_seed = {seed: savings(scene_parts(runs[src_b][seed]), scene_parts(runs[src_a][seed]), kb, ka, which)
                        for seed in SEEDS}
            vals = averaged(per_seed)
            row.append(cell(stats(vals)) if len(vals) > 1 else "—")
        lines.append("| " + " | ".join(row) + " |")
    if not all(s.values()) or not all(m.values()):
        lines.append("")
        lines.append("- E085のSとMのdevの結果が揃うと、W vs SとW vs Mも出る。")
    lines.append("")
    if all(s.values()):
        worst, n = fm_agreement(w, s)
        lines.append(f"- FMのビットの一致（同じシーン・部分・記号の確かめ）：WとE085のSの学びの最後の評価で、{n}組の"
                     f"シーンとseedの最大の相対差 {worst:.1e}。")
    for seed in SEEDS:
        info = w[seed]
        lines.append(f"- W・seed {seed}：学びの時間 {info.get('train_seconds', 0):,}秒、頭のパラメータ "
                     f"{sum(info['head_parameters'].values()):,}。")
    return lines + [""]


def phase2_lines(phase2: Path = ROOT / "phase2" / "lmb0.0004",
                 e085: Path = E085 / "phase2" / "lmb0.0004") -> list[str]:
    lines = ["### 第2段（heldout100e。判定）", ""]
    w = {seed: load(phase2 / f"W_seed{seed}") for seed in SEEDS}
    s = {seed: load(e085 / f"S_seed{seed}") for seed in SEEDS}
    m = {seed: load(e085 / f"M_seed{seed}") for seed in SEEDS}
    if not all(w.values()) or not all(s.values()):
        return lines + ["- Wの2本（WとWP）と、E085のSの2本が揃ってから。", ""]
    lines += ["| 仮説 | 比べ（実バイト） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, label, ref, kb, ka in (("H87-W", "W vs S", s, "S_coded", "W_coded"),
                                     ("H87-P", "WP vs W", w, "W_coded", "WP_coded")):
        per_seed = {seed: savings(scene_parts(ref[seed]), scene_parts(w[seed]), kb, ka) for seed in SEEDS}
        r = criteria(per_seed)
        marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
        means = " / ".join(f"{v:+.3f}" for v in r["seed_means"].values())
        lines.append(f"| {name} | {label} | {cell(r['stats'])} | {means} | " + " | ".join(marks)
                     + f" | **{r['verdict']}** |")
    worst, n = fm_agreement(w, s)
    lines += ["", f"- FMのビットの一致（同じシーン・部分・記号の確かめ）：WとE085のSの評価で、{n}組のシーンとseedの"
              f"最大の相対差 {worst:.1e}。"]
    lines += ["", "記述（読み方には使わない）：", ""]
    desc = [("W vs S（実バイト、部分1以降）", s, "S_coded", w, "W_coded", lambda k: k >= 1),
            ("W vs S（実バイト、部分0）", s, "S_coded", w, "W_coded", lambda k: k == 0),
            ("W vs FM（理想のビット）", w, "fm", w, "W", None),
            ("WP vs FM（理想のビット）", w, "fm", w, "WP", None)]
    if all(m.values()):
        desc[:0] = [("W vs M（実バイト）", m, "M_coded", w, "W_coded", None),
                    ("WP vs M（実バイト）", m, "M_coded", w, "WP_coded", None)]
    for label, ref, kb, arm, ka, which in desc:
        per_seed = {seed: savings(scene_parts(ref[seed]), scene_parts(arm[seed]), kb, ka, which) for seed in SEEDS}
        vals = averaged(per_seed)
        if len(vals) > 1:
            lines.append(f"- {label}：{cell(stats(vals))}%。")
    return lines + [""]


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_window_memory` が自動生成。事前に固定した基準をそのまま当てる）",
             ""]
    lines += phase1_lines()
    lines += phase2_lines()
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
