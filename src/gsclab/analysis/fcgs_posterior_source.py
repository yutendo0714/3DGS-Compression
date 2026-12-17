"""E086 (docs/experiments/E086_fcgs_posterior_source.md): phase 1's description (dev) and phase 2's verdict
(heldout100f) from gsclab.fcgs_posterior's evaluations, each of which holds, per scene and stream, the posterior's
ideal bits ("ideal") and coder's bits ("coded"), E084's mixture's ("m", "coded_m") and FM's ideal bits ("fm") on the
same symbols of the same run:

  outputs/E086/phase1/lmb0.0004/P_seed0<suffix>/results.json     dev, every part (E084's M seed 0)
  outputs/E086/phase2/lmb0.0004/P_seed<s><suffix>/results.json   heldout100f, every part (E084's M seeds 0 and 1)

(<suffix>: "_40k" when E084's budget check chose 40,000 steps, as the run directories are named).
The note's rule (fixed before any run): per scene s_i = 100 (B_M - B_P) / B_M on the main symbols' coder's bits
(fea + feq + geo), the two seeds averaged; 1. mean(s) > 2 SE(s); 2. every leave-one-out mean > 0; 3. each seed's
mean > 0; 4. mean(s) >= 0.5 % (1-3 alone: "a small effect"). H86-P: P vs M meets 1-4. Phase 1 is descriptive.

    python -m gsclab.analysis.fcgs_posterior_source        # the note's block
"""
import json
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E086_fcgs_posterior_source.md"
ROOT = OUTPUTS / "E086"
STREAMS = ("fea", "feq", "geo")
SEEDS = (0, 1)
SMALL = 0.5


def find_run(folder: Path, seed: int) -> dict | None:
    """The scenes of the run P_seed<seed> (any suffix) in `folder`, or None."""
    for d in sorted(folder.glob(f"P_seed{seed}*")):
        f = d / "results.json"
        if f.exists():
            return json.loads(f.read_text())["fcgs"]["scenes"]
    return None


def total(scene: dict, key: str, streams=STREAMS) -> float:
    return sum(scene[s][key] for s in streams)


def savings(scenes: dict, ref: str, arm: str, streams=STREAMS) -> dict:
    """{scene: 100 (B_ref - B_arm) / B_ref} with B the streams' sum of a key."""
    return {sid: 100.0 * (total(v, ref, streams) - total(v, arm, streams)) / total(v, ref, streams)
            for sid, v in scenes.items() if total(v, ref, streams) > 0}


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("nan")
    loo = min((sum(values) - v) / (n - 1) for v in values) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "positive": sum(v > 0 for v in values), "loo_min": loo}


def criteria(per_seed: dict) -> dict:
    """The note's 1-4 on {seed: {scene: s}} (the scenes every seed holds; the seeds averaged per scene)."""
    scenes = sorted(set.intersection(*(set(v) for v in per_seed.values())))
    st = stats([sum(per_seed[seed][sid] for seed in per_seed) / len(per_seed) for sid in scenes])
    seed_means = {seed: sum(v[sid] for sid in scenes) / len(scenes) for seed, v in per_seed.items()}
    c = {"1": st["mean"] > 2 * st["se"], "2": st["loo_min"] > 0, "3": all(m > 0 for m in seed_means.values()),
         "4": st["mean"] >= SMALL}
    verdict = "成り立つ" if all(c.values()) else ("小さな効き目" if c["1"] and c["2"] and c["3"] else "成り立たない")
    return {"stats": st, "seed_means": seed_means, "criteria": c, "verdict": verdict}


def cell(st: dict) -> str:
    return f"{st['mean']:+.3f} ± {st['se']:.3f} ({st['positive']}/{st['n']})".replace("-", "−")


def describe(scenes: dict) -> list[str]:
    rows = [("P vs M（実バイト、主な記号）", "coded_m", "coded", STREAMS),
            ("P vs M（理想のビット、主な記号）", "m", "ideal", STREAMS)]
    rows += [(f"P vs M（実バイト、{s}）", "coded_m", "coded", (s,)) for s in STREAMS]
    rows += [(f"P vs M（理想のビット、{s}）", "m", "ideal", (s,)) for s in STREAMS]
    rows += [("M vs FM（理想のビット）", "fm", "m", STREAMS), ("P vs FM（理想のビット）", "fm", "ideal", STREAMS)]
    out = []
    for label, ref, arm, streams in rows:
        if all(ref in v[s] and arm in v[s] for v in scenes.values() for s in streams):
            out.append(f"- {label}：{cell(stats(list(savings(scenes, ref, arm, streams).values())))}%。")
    for key, ideal in (("coded", "ideal"), ("coded_m", "m")):
        if all(key in v[s] for v in scenes.values() for s in STREAMS):
            r = {s: sum(v[s][key] for v in scenes.values()) / sum(v[s][ideal] for v in scenes.values())
                 for s in STREAMS}
            out.append(f"- 実バイト / 理想のビット（{'P' if key == 'coded' else 'M'}）：" +
                       "、".join(f"{s} {r[s]:.4f}" for s in STREAMS) + "。")
    return out


def phase1_lines(folder: Path = ROOT / "phase1" / "lmb0.0004") -> list[str]:
    lines = ["### 第1段（dev、Mのseed 0。記述、判定に使わない）", ""]
    scenes = find_run(folder, 0)
    if scenes is None:
        return lines + ["- まだない。", ""]
    return lines + [f"- シーン：{len(scenes)}。"] + describe(scenes) + [""]


def phase2_lines(folder: Path = ROOT / "phase2" / "lmb0.0004") -> list[str]:
    lines = ["### 第2段（heldout100f。判定）", ""]
    runs = {seed: find_run(folder, seed) for seed in SEEDS}
    if not all(runs.values()):
        return lines + ["- seed 0と1の2本が揃ってから。", ""]
    per_seed = {seed: savings(runs[seed], "coded_m", "coded") for seed in SEEDS}
    r = criteria(per_seed)
    marks = ["○" if r["criteria"][c] else "×" for c in ("1", "2", "3", "4")]
    means = " / ".join(f"{m:+.3f}" for m in r["seed_means"].values())
    lines += ["| 仮説 | 比べ（実バイト） | シーンごとの節約（%） | seedごとの平均 | 1 | 2 | 3 | 4 | 読み |",
              "|---|---|---|---|---|---|---|---|---|",
              f"| H86-P | P vs M | {cell(r['stats'])} | {means} | " + " | ".join(marks) + f" | **{r['verdict']}** |",
              "", "記述（読み方には使わない。seed 0と1のそれぞれ）：", ""]
    for seed in SEEDS:
        lines += [f"- seed {seed}："] + ["  " + x for x in describe(runs[seed])]
    return lines + [""]


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_posterior_source` が自動生成。事前に固定した基準をそのまま当てる）",
             ""]
    return "\n".join(lines + phase1_lines() + phase2_lines()) + "\n"


def main(argv=None) -> int:
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
