"""E078 (docs/experiments/E078_fcgs_extra_scaling.md): the scaling arms' dev bits against E069's FM, as the note's
results block, with the note's readings (fixed before any run).

Per arm (W128 width 128, D240 the first 240 training scenes, S160 160,000 steps; seeds 0 and 1, lambda 4e-4) against
E069's FM (80,000 steps, outputs/E069/lmb0.0004/FM_seed<s>_80k): the increase 100 (B_arm - B_FM) / B_FM of the main
symbols' ideal bits (fea + feq + geo) on the 20 dev scenes, paired by seed and averaged over the two seeds, on the
scenes' total and per scene (mean, SE over the 20 scenes of the seed-averaged increase).
Readings: W128 and D240 "limited" when the total increase is >= 0.5 % and the scene mean > 2 SE, "saturated" when the
total increase < 0.2 %, "weak" otherwise; S160 "headroom" when the total decrease is >= 0.5 % and the scene mean
decrease > 2 SE, "none" when the total decrease < 0.2 %, "small" otherwise.

    python -m gsclab.analysis.fcgs_scaling
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links

NOTE = NOTES / "E078_fcgs_extra_scaling.md"
RUNS = OUTPUTS / "E078" / "lmb0.0004"
E069 = OUTPUTS / "E069" / "lmb0.0004"
ARMS = ("W128", "D240", "S160")
SEEDS = (0, 1)
STREAMS = ("fea", "feq", "geo")
DESCRIPTION = {"W128": "幅128（容量）", "D240": "学ぶシーン240（データ）", "S160": "160,000回（回数）"}
LIMIT, FLAT = 0.5, 0.2


def dev(path: Path) -> dict[str, dict[str, float]] | None:
    """scene -> {stream: ideal bits} of a run's final dev evaluation."""
    if not (path / "results.json").exists():
        return None
    d = json.loads((path / "results.json").read_text())["fcgs"].get("dev")
    return {scene: {s: v[s]["ideal"] for s in STREAMS} for scene, v in d.items()} if d else None


def curve(path: Path) -> dict[int, float]:
    m = path / "metrics.jsonl"
    if not m.exists():
        return {}
    rows = [json.loads(line) for line in m.read_text().splitlines() if line.strip()]
    return {r["iteration"]: r["test_dev_bits"] for r in rows if "test_dev_bits" in r}


def runs(folder: Path = RUNS, e069: Path = E069) -> dict:
    out = {}
    for s in SEEDS:
        d = dev(e069 / f"FM_seed{s}_80k")
        if d:
            out[("FM", s)] = {"dev": d, "curve": curve(e069 / f"FM_seed{s}_80k"), "path": e069 / f"FM_seed{s}_80k"}
        for arm in ARMS:
            d = dev(folder / f"{arm}_seed{s}")
            if d:
                out[(arm, s)] = {"dev": d, "curve": curve(folder / f"{arm}_seed{s}"), "path": folder / f"{arm}_seed{s}"}
    return out


def increase(rs: dict, arm: str, streams=STREAMS) -> dict | None:
    """Seed-paired increase of `arm` over FM (both seeds needed)."""
    if any((a, s) not in rs for a in ("FM", arm) for s in SEEDS):
        return None
    scenes = sorted(set.intersection(*(set(rs[(a, s)]["dev"]) for a in ("FM", arm) for s in SEEDS)))
    bits = lambda a, s, scene: sum(rs[(a, s)]["dev"][scene][k] for k in streams)          # noqa: E731
    totals = [100.0 * (sum(bits(arm, s, c) for c in scenes) - sum(bits("FM", s, c) for c in scenes))
              / sum(bits("FM", s, c) for c in scenes) for s in SEEDS]
    per = [sum(100.0 * (bits(arm, s, c) - bits("FM", s, c)) / bits("FM", s, c) for s in SEEDS) / len(SEEDS)
           for c in scenes]
    mean = sum(per) / len(per)
    sd = math.sqrt(sum((x - mean) ** 2 for x in per) / (len(per) - 1))
    return {"scenes": len(scenes), "total": sum(totals) / len(totals), "by_seed": totals, "mean": mean,
            "se": sd / math.sqrt(len(per)), "up": sum(x > 0 for x in per)}


def reading(arm: str, r: dict | None) -> str | None:
    if r is None:
        return None
    if arm == "S160":
        down, mean = -r["total"], -r["mean"]
        if down >= LIMIT and mean > 2 * r["se"]:
            return "回数の余地がある"
        return "回数の余地はない" if down < FLAT else "小さい"
    if r["total"] >= LIMIT and r["mean"] > 2 * r["se"]:
        return "容量で制限されている" if arm == "W128" else "学ぶシーンの数で制限されている"
    if r["total"] < FLAT:
        return "容量は飽和している" if arm == "W128" else "シーンの数は飽和している"
    return "弱い"


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    return "—" if v != v else (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def block(rs: dict) -> str:
    links = wandb_links()
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_scaling` が自動生成。devの20シーン、全部分、主な記号の理想のビット）", "",
             "| arm | seed | ビット/個 | fea | feq | geo | W&B |", "|---|---|---|---|---|---|---|"]
    for arm in ("FM", *ARMS):
        for s in SEEDS:
            if (arm, s) not in rs:
                continue
            r = rs[(arm, s)]
            n = None
            res = json.loads((r["path"] / "results.json").read_text())["fcgs"]["dev"]
            n = sum(v["gaussians"] for v in res.values())
            per = {k: sum(v[k] for v in r["dev"].values()) / n for k in STREAMS}
            rel = str(r["path"].relative_to(ROOT)) if r["path"].is_relative_to(ROOT) else ""
            name = "FM（E069）" if arm == "FM" else f"{arm}（{DESCRIPTION[arm]}）"
            lines.append(f"| {name} | {s} | {num(sum(per.values()))} | {num(per['fea'])} | {num(per['feq'])} | "
                         f"{num(per['geo'])} | {link(links.get(rel, ''))} |")
    lines += ["", "FMに対する増え（seedで組にし、2つのseedで平均。正はFMより多い）：", "",
              "| arm | 全体の増え | seed 0 / seed 1 | シーンごとの平均 ± SE | 増えたシーン | fea | feq | geo | 読み |",
              "|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        r = increase(rs, arm)
        if r is None:
            lines.append(f"| {arm} | 2つのseedが揃ってから | | | | | | | |")
            continue
        parts = {k: increase(rs, arm, (k,))["total"] for k in STREAMS}
        lines.append(f"| {arm} | {num(r['total'], 3, True)}% | {num(r['by_seed'][0], 3, True)}% / "
                     f"{num(r['by_seed'][1], 3, True)}% | {num(r['mean'], 3, True)} ± {num(r['se'])} | "
                     f"{r['up']}/{r['scenes']} | {num(parts['fea'], 2, True)}% | {num(parts['feq'], 2, True)}% | "
                     f"{num(parts['geo'], 2, True)}% | {reading(arm, r)} |")
    steps = sorted({k for r in rs.values() for k in r["curve"]})
    if steps:
        lines += ["", "学ぶ曲線（devの5シーンの最初の部分、主な記号のビット、百万）：", "",
                  "| arm | seed | " + " | ".join(f"{k // 1000}k" for k in steps) + " |",
                  "|---|---|" + "---|" * len(steps)]
        for (arm, s), r in sorted(rs.items(), key=lambda kv: (("FM", *ARMS).index(kv[0][0]), kv[0][1])):
            lines.append(f"| {arm} | {s} | " + " | ".join(num(r['curve'][k] / 1e6, 2) if k in r["curve"] else ""
                                                       for k in steps) + " |")
    lines += ["", "読み方（事前に固定）は、ノートの「読み方」の表のとおり。", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(runs()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
