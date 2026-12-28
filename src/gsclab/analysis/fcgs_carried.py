"""E102 (docs/experiments/E102_carried_reader.md): what a head is worth that goes from scene to scene without being set back (gsclab.fcgs_carried), scene by scene of its experience, on real files.

  outputs/E102/rapid/lmb0.0004/<carried | onward>_seed<s>/{encode,decode}/results.json      its files, the scenes in the order in which the run met them (seed 1: the opposite order of seed 0)
  outputs/E093/rapid/lmb0.0004/<still | learning | fresh>_seed<s>/encode/results.json       the same scenes with a head that begins every scene anew

d = 100 (1 - B_arm / B_ref) of the main symbols' bytes, as E094 counts them. H102-N asks from which ten scenes on `carried` stays within 0.5 of `learning`; H102-A and H102-L are read on the scenes
after the 50th of either order: every scene once.

    python -m gsclab.analysis.fcgs_carried            # the note's block
"""
from __future__ import annotations

import json
from pathlib import Path

from ..paths import ROOT
from .baselines import replace_block
from .fcgs_posterior_source import SEEDS, SMALL, STREAMS, cell, stats
from .fcgs_rapid_rates import MAIN, size

LAM, NOTE = "0.0004", ROOT / "docs/experiments/E102_carried_reader.md"
HERE, THERE = ROOT / "outputs/E102/rapid", ROOT / "outputs/E093/rapid"
ARMS, REFERENCES = ("carried", "onward"), ("still", "learning", "fresh")
NAMES = {"carried": "まっさらから、戻さずに（`carried`）", "onward": "学んだ頭から、戻さずに（`onward`）", "still": "`still`", "learning": "`learning`", "fresh": "`fresh`"}
WINDOW, LATE, NEAR = 10, 50, 0.5


def read(path: Path) -> dict | None:
    return json.loads(path.read_text())["fcgs"] if path.exists() else None


def load(here: Path = HERE, there: Path = THERE, mode: str = "encode") -> dict:
    """{arm: {seed: the run's summary}}, "scenes" in the run's own order."""
    got = {a: {s: read(root / f"lmb{LAM}" / f"{a}_seed{s}" / mode / "results.json") for s in SEEDS} for root, arms in ((here, ARMS), (there, REFERENCES)) for a in arms}
    return {a: {s: v for s, v in per.items() if v} for a, per in got.items()}


def against(runs: dict, arm: str, ref: str, keys: tuple = MAIN) -> dict:
    """{seed: [d of the scene met first, second, ...]}, of the seeds that both have."""
    out = {}
    for s, run in runs[arm].items():
        others = runs[ref].get(s, {}).get("scenes", {})
        if set(run["scenes"]) <= set(others):
            out[s] = [(sid, 100.0 * (1 - size(r, keys) / size(others[sid], keys))) for sid, r in run["scenes"].items()]
    return out


def windows(per_seed: dict) -> list[dict]:
    """The statistics of ten scenes after ten, the seeds' values side by side."""
    most = max(map(len, per_seed.values()), default=0)
    return [stats([d for v in per_seed.values() for _, d in v[a: a + WINDOW]]) for a in range(0, most, WINDOW)]


def late(per_seed: dict) -> dict:
    """{seed: {scene: d}} after LATE scenes. In two opposite orders of 2 LATE scenes every scene stands here once."""
    out = {s: dict(v[LATE:]) for s, v in per_seed.items()}
    assert len(out) < 2 or not set.intersection(*(set(v) for v in out.values())), "the two orders are not each other's opposite"
    return out


def enough(gaps: list[float]) -> int | None:
    """The first window (from 1) from which on every gap is above -NEAR."""
    good = [k for k in range(len(gaps)) if all(g > -NEAR for g in gaps[k:])]
    return good[0] + 1 if good else None


def reading_of_n(first: int | None) -> str:
    return "100シーンの経験では足りない" if first is None else "読み方の知識は、十数シーンの経験で足りる" if first <= 2 else f"数十シーンの経験で足りる（{first}番目の窓から）"


def reading_of_a(st: dict) -> str:
    low, high = st["mean"] - 2 * st["se"], st["mean"] + 2 * st["se"]
    return ("経験だけで育った頭のほうが、はっきり小さく書ける" if low > NEAR else "外で学習した頭には、届かない" if high < -NEAR
            else "外で学習した頭と、同じところまで来る" if -NEAR < low and high < NEAR else "境目にある")


def reading_of_l(per_seed: dict) -> tuple[dict, str]:
    st = stats([d for v in per_seed.values() for d in v.values()])
    holds = st["mean"] > 2 * st["se"] and st["loo_min"] > 0 and all(sum(v.values()) > 0 for v in per_seed.values())
    return st, "学んだ頭は、まだ伸びる" if holds and st["mean"] >= SMALL else "少し伸びる" if holds else "いまの学習で足りている"


def lines(runs: dict, back: dict | None = None) -> list[str]:
    out = ["## E102の表（実ファイルの、主な記号のバイト。`python -m gsclab.analysis.fcgs_carried`）", ""]
    whole = {a: set(runs[a]) >= set(SEEDS) for a in ARMS}
    if not any(runs[a] for a in ARMS):
        return [*out, "- まだない。", ""]
    for a in (a for a in ARMS if runs[a]):
        per = {ref: against(runs, a, ref) for ref in REFERENCES}
        there = [ref for ref in REFERENCES if per[ref]]
        out += [f"### {NAMES[a]}：経験の順に10シーンずつ（2 seedの値を並べて。%）", "", "| 経験したシーン | " + " | ".join(f"vs {NAMES[ref]}" for ref in there) + " |", "|---" * (1 + len(there)) + "|"]
        tables = {ref: windows(per[ref]) for ref in there}
        for k in range(max(map(len, tables.values()), default=0)):
            out.append(f"| {k * WINDOW}〜{(k + 1) * WINDOW - 1} | " + " | ".join(cell(tables[ref][k]) if k < len(tables[ref]) else "" for ref in there) + " |")
        out.append("")
    if whole["carried"] and set(against(runs, "carried", "learning")) >= set(SEEDS):
        per = against(runs, "carried", "learning")
        gaps, st = [w["mean"] for w in windows(per)], stats([d for v in late(per).values() for d in v.values()])
        out += [f"- **H102-N**（`carried` vs `learning`、その窓から後がすべて −{NEAR}%より上）：**{reading_of_n(enough(gaps))}**。",
                f"- **H102-A**（{LATE + 1}番目から後、シーンごとに1回）：{cell(st)}%。**{reading_of_a(st)}**。"]
        out.append("  - 記号の種類ごと：" + "、".join(f"{s} {cell(stats([d for v in late(against(runs, 'carried', 'learning', (s,))).values() for d in v.values()]))}" for s in STREAMS) + "。")
    if whole["onward"] and set(against(runs, "onward", "learning")) >= set(SEEDS):
        st, word = reading_of_l(late(against(runs, "onward", "learning")))
        out.append(f"- **H102-L**（`onward` vs `learning`、{LATE + 1}番目から後）：{cell(st)}%。**{word}**。")
        out.append("  - 記号の種類ごと：" + "、".join(f"{s} {cell(stats([d for v in late(against(runs, 'onward', 'learning', (s,))).values() for d in v.values()]))}" for s in STREAMS) + "。")
    both = [s for s in runs["carried"] if s in runs["fresh"]]
    if both:                                                            # (nothing lies behind the first scene: the two begin it alike)
        first = {s: next(iter(runs["carried"][s]["scenes"])) for s in both}
        same = [size(runs["carried"][s]["scenes"][sid], MAIN) == size(runs["fresh"][s]["scenes"][sid], MAIN) for s, sid in first.items()]
        out.append(f"- 1番目のシーンの主な記号のバイトが、`fresh`と同じ：{sum(same)}/{len(same)}。")
    for a in ARMS:
        for s, r in sorted((back or {}).get(a, {}).items()):
            out.append(f"- 復号（{NAMES[a]}、seed {s}、別のプロセス、順に{len(r['scenes'])}シーン）：符号器の写しと全部同じ {r['all_equal']}、FCGSの記号と全部同じ {r['fcgs_equal']}。")
    return [*out, ""]


def main() -> None:
    text = "\n".join(lines(load(), load(mode="decode")))
    replace_block(NOTE, text)
    print(text)


if __name__ == "__main__":
    main()
