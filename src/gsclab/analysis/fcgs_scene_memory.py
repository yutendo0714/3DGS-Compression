"""E085 (docs/experiments/E085_fcgs_scene_memory.md): phase 1's description (dev) and phase 2's verdicts (heldout100e)
from gsclab.fcgs_scene_memory's results:

  outputs/E085/phase1/lmb0.0004/S_seed<s><suffix>/results.json      S trained; "dev": every part of the 20 dev scenes
  outputs/E085/phase1/lmb0.0004/M_seed<s><suffix>_dev/results.json  E084's M (variants M, MS) on the same parts
  outputs/E085/phase2/lmb0.0004/{S,M}_seed<s>/results.json          heldout100e, every part, the coder's bits

(<suffix> "_40k" when E084's budget check chose 40,000 steps). Per part, stream and stage the results hold FM's ideal
bits ("fm"), each variant's ideal bits and (phase 2) its coder's bits ("<variant>_coded").

The note's rules (fixed before any run): per scene s_i = 100 (B_M - B_X) / B_M on the main symbols (the three
streams), the two seeds averaged; phase 2 on the coder's bits: 1. mean(s) > 2 SE(s); 2. every leave-one-out mean
> 0; 3. each seed's mean > 0; 4. mean(s) >= 0.5 % (1-3 alone: a small effect). H85-S: S vs M; H85-E: MS vs M.
Phase 1 is descriptive (it does not decide phase 2).

    python -m gsclab.analysis.fcgs_scene_memory        # the note's block
"""
import json
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E085_fcgs_scene_memory.md"
ROOT = OUTPUTS / "E085"
STREAMS = ("fea", "feq", "geo")
SEEDS = (0, 1)
SMALL = 0.5


def load(path: Path) -> dict | None:
    f = path / "results.json"
    return json.loads(f.read_text())["fcgs"] if f.exists() else None


def scene_parts(info: dict) -> dict:
    """{scene: {part: record}} of a training run ("dev") or an evaluation ("scenes")."""
    return info["dev"] if "dev" in info else info["scenes"]


def bits(parts: dict, key: str, which=None) -> float:
    """A key's bits summed over a scene's parts (those `which` accepts: part index -> bool), streams and stages."""
    return sum(st[key] for k, rec in parts.items() if which is None or which(int(k))
               for s in STREAMS for st in rec[s]["stages"])


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("nan")
    loo = min((sum(values) - v) / (n - 1) for v in values) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "positive": sum(v > 0 for v in values), "loo_min": loo,
            "min": min(values), "max": max(values)}


def savings(base: dict, arm: dict, kb: str, ka: str, which=None) -> dict:
    """{scene: 100 (B_base - B_arm) / B_base} over the scenes both runs hold."""
    out = {}
    for sid in base:
        if sid in arm:
            b = bits(base[sid], kb, which)
            if b > 0:
                out[sid] = 100.0 * (b - bits(arm[sid], ka, which)) / b
    return out


def criteria(per_seed: dict) -> dict:
    """The note's 1-4 on {seed: {scene: s}} (the scenes every seed holds; the seeds averaged per scene)."""
    scenes = sorted(set.intersection(*(set(v) for v in per_seed.values())))
    mean_s = [sum(per_seed[seed][sid] for seed in per_seed) / len(per_seed) for sid in scenes]
    st = stats(mean_s)
    seed_means = {seed: sum(v[sid] for sid in scenes) / len(scenes) for seed, v in per_seed.items()}
    c = {"1": st["mean"] > 2 * st["se"], "2": st["loo_min"] > 0, "3": all(m > 0 for m in seed_means.values()),
         "4": st["mean"] >= SMALL}
    verdict = "成り立つ" if all(c.values()) else ("小さな効き目" if c["1"] and c["2"] and c["3"] else "成り立たない")
    return {"stats": st, "seed_means": seed_means, "criteria": c, "verdict": verdict}


def cell(st: dict) -> str:
    return f"{st['mean']:+.3f} ± {st['se']:.3f}（{st['positive']}/{st['n']}）"


def suffix_of(phase1: Path) -> str | None:
    for suffix in ("_40k", ""):
        if (phase1 / f"S_seed0{suffix}").exists() or (phase1 / f"M_seed0{suffix}_dev").exists():
            return suffix
    return None


def phase1_lines(phase1: Path = ROOT / "phase1" / "lmb0.0004") -> list[str]:
    lines = ["### 第1段（dev。記述。第2段を回すかどうかは決めない）", ""]
    suffix = suffix_of(phase1)
    s_runs = {seed: load(phase1 / f"S_seed{seed}{suffix}") for seed in SEEDS} if suffix is not None else {}
    m_runs = {seed: load(phase1 / f"M_seed{seed}{suffix}_dev") for seed in SEEDS} if suffix is not None else {}
    if not all(s_runs.values()) or not all(m_runs.values()) or len(s_runs) < 2:
        return lines + ["- Sの2本とMのdevの評価2本が揃ってから。", ""]
    lines += ["シーンごとの主な記号の理想のビットの節約（%、2つのseedの平均 ± SE、正のシーンの数）：", "",
              "| 比べ | 全部分 | 部分0 | 部分1以降 |", "|---|---|---|---|"]
    later = lambda k: k >= 1          # noqa: E731
    first = lambda k: k == 0          # noqa: E731
    pairs = (("S vs M", "m", "M", "s", "S"), ("MS vs M", "m", "M", "m", "MS"), ("S vs MS", "m", "MS", "s", "S"),
             ("M vs FM", "m", "fm", "m", "M"), ("S vs FM", "s", "fm", "s", "S"))
    for label, src_b, kb, src_a, ka in pairs:
        row = [label]
        for which in (None, first, later):
            per_seed = {}
            for seed in SEEDS:
                base = scene_parts((m_runs if src_b == "m" else s_runs)[seed])
                arm = scene_parts((m_runs if src_a == "m" else s_runs)[seed])
                per_seed[seed] = savings(base, arm, kb, ka, which)
            scenes = sorted(set.intersection(*(set(v) for v in per_seed.values())))
            row.append(cell(stats([sum(per_seed[s][sid] for s in SEEDS) / len(SEEDS) for sid in scenes]))
                       if scenes else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    for seed in SEEDS:
        info = s_runs[seed]
        lines.append(f"- S・seed {seed}：学びの時間 {info.get('train_seconds', 0):,}秒、頭のパラメータ "
                     f"{sum(info['head_parameters'].values()):,}。")
    return lines + [""]


def phase2_lines(phase2: Path = ROOT / "phase2" / "lmb0.0004") -> list[str]:
    lines = ["### 第2段（heldout100e。判定）", ""]
    runs = {(arm, seed): load(phase2 / f"{arm}_seed{seed}") for arm in ("S", "M") for seed in SEEDS}
    if not all(runs.values()):
        return lines + ["- Sの2本とMの2本（MとMS）が揃ってから。", ""]
    lines += ["| 仮説 | 比べ（実バイト） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |",
              "|---|---|---|---|---|---|---|---|---|"]
    for name, arm, key in (("H85-S", "S", "S_coded"), ("H85-E", "M", "MS_coded")):
        per_seed = {seed: savings(scene_parts(runs[("M", seed)]), scene_parts(runs[(arm, seed)]), "M_coded", key)
                    for seed in SEEDS}
        r = criteria(per_seed)
        marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
        means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values())
        lines.append(f"| {name} | {key[:-6]} vs M | {cell(r['stats'])} | {means} | " + " | ".join(marks)
                     + f" | **{r['verdict']}** |")
    lines += ["", "記述（読み方には使わない）：", ""]
    for label, arm_b, kb, arm_a, ka in (("S vs MS（実バイト）", "M", "MS_coded", "S", "S_coded"),
                                        ("M vs FM（理想のビット）", "M", "fm", "M", "M"),
                                        ("S vs M（理想のビット、部分1以降）", "M", "M", "S", "S")):
        which = (lambda k: k >= 1) if "部分1以降" in label else None
        per_seed = {seed: savings(scene_parts(runs[(arm_b, seed)]), scene_parts(runs[(arm_a, seed)]), kb, ka, which)
                    for seed in SEEDS}
        scenes = sorted(set.intersection(*(set(v) for v in per_seed.values())))
        if scenes:
            lines.append(f"- {label}：{cell(stats([sum(per_seed[s][sid] for s in SEEDS) / 2 for sid in scenes]))}%。")
    return lines + [""]


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_scene_memory` が自動生成。事前に固定した基準をそのまま当てる）",
             ""]
    lines += phase1_lines()
    lines += phase2_lines()
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
