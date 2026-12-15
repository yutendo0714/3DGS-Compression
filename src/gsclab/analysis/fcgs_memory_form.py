"""E084 (docs/experiments/E084_fcgs_memory_form.md): the budget check and phase 1's block from
gsclab.fcgs_memory_train's dev results (outputs/E084/phase1/lmb0.0004/<arm>_seed<s>[_40k]/results.json: every
part of the 20 dev scenes, ideal bits per stream with the head ("ideal") and FM's own on the same rows ("fm")).

The note's rules (fixed before any run):
- budget: M, seed 0, at 40,000 steps against 20,000: the dev main symbols' ideal bits >= 0.1 % fewer -> every arm at
  40,000 steps;
- phase 1 (savings per scene s_i = 100 (B_c - B_arm) / B_c on the main symbols' ideal bits, the two seeds averaged):
  the memory form F is MC if MC vs M >= 0.2 % and > 2 SE, otherwise M; phase 2 runs if F vs L >= 0.2 % and > 2 SE.
Descriptive: F vs R, R vs L, each arm vs FM, per stream, the seeds' difference, training time.

    python -m gsclab.analysis.fcgs_memory_form              # the note's block
    python -m gsclab.analysis.fcgs_memory_form --budget     # prints the other runs' steps (exit 1 until both are in)
"""
import argparse
import json
import math
import sys
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E084_fcgs_memory_form.md"
PHASE1 = OUTPUTS / "E084" / "phase1" / "lmb0.0004"
STREAMS = ("fea", "feq", "geo")
ARMS = ("M", "MC", "R", "L")
SEEDS = (0, 1)
BUDGET = 0.1
THRESHOLD = 0.2
SCENES = 20


def load(path: Path) -> dict | None:
    f = path / "results.json"
    return json.loads(f.read_text())["fcgs"] if f.exists() else None


def main_bits(info: dict, key: str = "ideal") -> dict:
    """{scene: the main symbols' bits (the three streams)} of a run's dev evaluation."""
    return {sid: sum(v[s][key] for s in STREAMS) for sid, v in info["dev"].items()}


def budget(phase1: Path = PHASE1) -> int | None:
    short, long = load(phase1 / "M_seed0"), load(phase1 / "M_seed0_40k")
    if short is None or long is None:
        return None
    b20, b40 = sum(main_bits(short).values()), sum(main_bits(long).values())
    return 40000 if 100.0 * (b20 - b40) / b20 >= BUDGET else 20000


def runs(phase1: Path = PHASE1, steps: int | None = None) -> dict:
    """{(arm, seed): results} at the budget's steps (M seed 0's run is the one of those steps)."""
    steps = steps or budget(phase1)
    if steps is None:
        return {}
    suffix = "_40k" if steps == 40000 else ""
    out = {}
    for arm in ARMS:
        for seed in SEEDS:
            info = load(phase1 / f"{arm}_seed{seed}{suffix}")
            if info is not None and "dev" in info:
                out[(arm, seed)] = info
    return out


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "positive": sum(v > 0 for v in values)}


def per_scene(r: dict, arm: str, base: str | None, stream: str | None = None) -> list[float] | None:
    """Per scene, the saving of `arm` against `base` (an arm, or None: FM's own bits in the same run), the seeds
    averaged; None until both seeds of both are in."""
    pick = (lambda v: sum(v[s]["ideal"] for s in STREAMS)) if stream is None else (lambda v: v[stream]["ideal"])
    pick_fm = (lambda v: sum(v[s]["fm"] for s in STREAMS)) if stream is None else (lambda v: v[stream]["fm"])
    if any((arm, s) not in r for s in SEEDS) or (base is not None and any((base, s) not in r for s in SEEDS)):
        return None
    scenes = sorted(r[(arm, SEEDS[0])]["dev"])
    out = []
    for sid in scenes:
        vals = []
        for s in SEEDS:
            a = pick(r[(arm, s)]["dev"][sid])
            b = pick(r[(base, s)]["dev"][sid]) if base is not None else pick_fm(r[(arm, s)]["dev"][sid])
            vals.append(100.0 * (b - a) / b)
        out.append(sum(vals) / len(vals))
    return out


def reading(r: dict) -> dict:
    """The note's phase-1 rule, once both seeds of every arm are in (20 scenes)."""
    mc_m = per_scene(r, "MC", "M")
    if mc_m is None or len(mc_m) < SCENES or any(per_scene(r, a, None) is None for a in ARMS):
        return {}
    st = stats(mc_m)
    form = "MC" if st["mean"] >= THRESHOLD and st["mean"] > 2 * st["se"] else "M"
    fl = stats(per_scene(r, form, "L"))
    return {"form": form, "mc_m": st, "f_l": fl, "phase2": fl["mean"] >= THRESHOLD and fl["mean"] > 2 * fl["se"]}


def num(v, digits=3, sign=False) -> str:
    if v is None or v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def cell(st: dict | None) -> str:
    return "—" if st is None else f"{num(st['mean'], 3, True)} ± {num(st['se'], 3)}"


def block(phase1: Path = PHASE1) -> str:
    lines = ["### 第1段の集計（`python -m gsclab.analysis.fcgs_memory_form` が自動生成。devの20シーンの全部分。"
             "主な記号の理想のビット、%）", ""]
    b = budget(phase1)
    if b is None:
        return "\n".join(lines + ["予算の確かめ（Mのseed 0の20,000回と40,000回）が、まだ揃っていない。", ""]) + "\n"
    short, long = load(phase1 / "M_seed0"), load(phase1 / "M_seed0_40k")
    b20, b40 = sum(main_bits(short).values()), sum(main_bits(long).values())
    lines.append(f"- 予算の確かめ：40,000回は20,000回より {num(100 * (b20 - b40) / b20, 3, True)}%（0.1%以上なら40,000回）"
                 f" → {b:,}回で読む。")
    r = runs(phase1, b)
    lines += ["", "シーンごとの節約（2つのseedの平均、シーンの平均 ± SE、正のシーンの数）：", "",
              "| 比べ | fea | feq | geo | 主な記号 | 正のシーン |", "|---|---|---|---|---|---|"]
    pairs = [(a, None, f"{a} vs FM") for a in ARMS] + [("M", "L", "M vs L"), ("M", "R", "M vs R"),
                                                       ("MC", "M", "MC vs M（読み方）"), ("MC", "L", "MC vs L"),
                                                       ("R", "L", "R vs L")]
    for a, base, label in pairs:
        main = per_scene(r, a, base)
        if main is None:
            lines.append(f"| {label} | — | — | — | まだ | — |")
            continue
        st = stats(main)
        lines.append(f"| {label} | " + " | ".join(cell(stats(per_scene(r, a, base, s))) for s in STREAMS)
                     + f" | {cell(st)} | {st['positive']}/{st['n']} |")
    out = reading(r)
    lines.append("")
    if not out:
        lines.append("- 読み方：8本（4つのarm × 2つのseed）が揃ってから。")
    else:
        lines.append(f"- 読み方（事前に固定）：MC vs M {cell(out['mc_m'])}% → 第2段の記憶の形は{out['form']}。"
                     f"{out['form']} vs L {cell(out['f_l'])}% → "
                     + ("第2段を回す（0.2%以上で、2 SEより大きい）。" if out["phase2"] else
                        "第2段は回さない（先に復号した近くの行への学ぶ注意は、devで、同じ大きさのMLPに0.2%勝たない）。"))
    lines += ["", "記述（読み方には使わない）：", ""]
    for (arm, seed), info in sorted(r.items()):
        own = stats([100.0 * (v["fm"] - v["ideal"]) / v["fm"]
                     for v in ({"ideal": sum(x[s]["ideal"] for s in STREAMS), "fm": sum(x[s]["fm"] for s in STREAMS)}
                               for x in info["dev"].values())])
        lines.append(f"- {arm}・seed {seed}：FMからの節約 {cell(own)}%、学びの時間 {info.get('train_seconds', 0):,}秒、"
                     f"頭のパラメータ {sum(info['head_parameters'].values()):,}。")
    return "\n".join(lines + [""]) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budget", action="store_true")
    args = parser.parse_args(argv)
    if args.budget:
        b = budget()
        if b is None:
            print("the budget check's two runs are not both in", file=sys.stderr)
            return 1
        print(b)
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
