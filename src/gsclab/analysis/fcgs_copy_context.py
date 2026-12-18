"""E088 (docs/experiments/E088_fcgs_copy_vs_context.md): phase 1's description (dev) and phase 2's verdict
(heldout100f): E084's M (copies the decoded neighbours' symbols) against N (gsclab.fcgs_neighbor_context: the same
candidates and features read by a parametric head of M's size), with E084's L as the description's control.

  outputs/E088/phase1/lmb0.0004/N_seed<s>_40k/results.json   N's training; "dev": every part of the dev scenes
  outputs/E084/phase1/lmb0.0004/<M|L>_seed<s>_40k/...         E084's runs (the same dev evaluation)
  outputs/E088/phase2/lmb0.0004/<M|N>_seed<s>/results.json   heldout100f, every part, with the coder ("scenes")

Each holds, per scene and stream, the arm's ideal bits ("ideal"), FM's ideal bits on the same symbols ("fm"),
"rows", and in phase 2 the bits FCGS's arithmetic coder writes for the arm's mixture ("coded").
The note's rule (fixed before any run): per scene s_i = 100 (B_N - B_M) / B_N on the main symbols' coder's bits
(fea + feq + geo), the two seeds averaged; 1. mean(s) > 2 SE(s); 2. every leave-one-out mean > 0; 3. each seed's
mean > 0; 4. mean(s) >= 0.5 % (1-3 alone: "a small effect"). H88-C: M vs N meets 1-4. Phase 1 is descriptive.

    python -m gsclab.analysis.fcgs_copy_context        # the note's block
"""
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_posterior_source import cell, criteria, stats

NOTE = NOTES / "E088_fcgs_copy_vs_context.md"
ROOT = OUTPUTS / "E088"
E084 = OUTPUTS / "E084" / "phase1" / "lmb0.0004"
STREAMS = ("fea", "feq", "geo")
SEEDS = (0, 1)


def load(path: Path, key: str) -> dict | None:
    """results.json's per-scene record under `key` ("dev" for a training run, "scenes" for phase 2), or None."""
    if not path.exists():
        return None
    return json.loads(path.read_text())["fcgs"].get(key)


def total(scene: dict, key: str, streams=STREAMS) -> float:
    return sum(scene[s][key] for s in streams)


def paired(ref: dict, arm: dict, ref_key: str, arm_key: str, streams=STREAMS) -> dict:
    """{scene: 100 (B_ref - B_arm) / B_ref} over the scenes both hold."""
    return {sid: 100.0 * (total(ref[sid], ref_key, streams) - total(arm[sid], arm_key, streams))
            / total(ref[sid], ref_key, streams) for sid in sorted(set(ref) & set(arm))}


def fm_agreement(a: dict, b: dict) -> float:
    """The largest relative difference of FM's ideal bits between two evaluations of the same scenes (the same base,
    the same symbols: 0 up to rounding)."""
    return max(abs(a[sid][s]["fm"] - b[sid][s]["fm"]) / b[sid][s]["fm"] for sid in set(a) & set(b) for s in STREAMS)


def phase1_lines(folder: Path = ROOT / "phase1" / "lmb0.0004", e084: Path = E084) -> list[str]:
    lines = ["### 第1段（dev、理想のビット。記述、判定に使わない）", ""]
    any_run = False
    for seed in SEEDS:
        n = load(folder / f"N_seed{seed}_40k" / "results.json", "dev")
        m = load(e084 / f"M_seed{seed}_40k" / "results.json", "dev")
        l_ = load(e084 / f"L_seed{seed}_40k" / "results.json", "dev")
        if n is None:
            continue
        any_run = True
        lines.append(f"- seed {seed}（{len(n)}シーン）：")
        rows = [("N vs FM", n, n, "fm", "ideal")]
        if l_ is not None:
            rows.append(("N vs L（近くの記号の情報。パラメトリックな頭で）", l_, n, "ideal", "ideal"))
        if m is not None:
            rows.append(("M vs N（写す形）", n, m, "ideal", "ideal"))
        if m is not None and l_ is not None:
            rows.append(("M vs L", l_, m, "ideal", "ideal"))
        for label, ref, arm, rk, ak in rows:
            lines.append(f"  - {label}：{cell(stats(list(paired(ref, arm, rk, ak).values())))}%。streamごと："
                         + "、".join(f"{s} {cell(stats(list(paired(ref, arm, rk, ak, (s,)).values())))}"
                                    for s in STREAMS) + "。")
    if not any_run:
        lines.append("- まだない。")
    return lines + [""]


def phase2_lines(folder: Path = ROOT / "phase2" / "lmb0.0004") -> list[str]:
    lines = ["### 第2段（heldout100f。判定）", ""]
    runs = {(arm, seed): load(folder / f"{arm}_seed{seed}" / "results.json", "scenes") for arm in ("M", "N")
            for seed in SEEDS}
    if not all(v is not None for v in runs.values()):
        return lines + ["- MとNの、seed 0と1の4本が揃ってから。", ""]
    per_seed = {seed: paired(runs[("N", seed)], runs[("M", seed)], "coded", "coded") for seed in SEEDS}
    r = criteria(per_seed)
    marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
    means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values())
    lines += ["| 仮説 | 比べ（実バイト） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |",
              "|---|---|---|---|---|---|---|---|---|",
              f"| H88-C | M vs N | {cell(r['stats'])} | {means} | " + " | ".join(marks) + f" | **{r['verdict']}** |",
              "", "記述（読み方には使わない。seed 0と1のそれぞれ）：", ""]
    for seed in SEEDS:
        m, n = runs[("M", seed)], runs[("N", seed)]
        lines.append(f"- seed {seed}（{len(set(m) & set(n))}シーン。2つの評価のFMの理想のビットの差は最大"
                     f"{fm_agreement(m, n):.1e}）：")
        rows = [("M vs N（理想のビット）", n, m, "ideal", "ideal", STREAMS),
                ("M vs FM（理想のビット）", m, m, "fm", "ideal", STREAMS),
                ("N vs FM（理想のビット）", n, n, "fm", "ideal", STREAMS)]
        rows += [(f"M vs N（実バイト、{s}）", n, m, "coded", "coded", (s,)) for s in STREAMS]
        for label, ref, arm, rk, ak, streams in rows:
            lines.append(f"  - {label}：{cell(stats(list(paired(ref, arm, rk, ak, streams).values())))}%。")
    return lines + [""]


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_copy_context` が自動生成。事前に固定した基準をそのまま当てる）",
             ""]
    return "\n".join(lines + phase1_lines() + phase2_lines()) + "\n"


def main(argv=None) -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
