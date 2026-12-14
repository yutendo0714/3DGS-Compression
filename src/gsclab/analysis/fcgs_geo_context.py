"""E074 (docs/experiments/E074_fcgs_geo_context.md), phase 1: the six geo arms' dev bits (gsclab.fcgs_geo_train,
outputs/E074/explore/lmb0.0004/<arm>_seed0/results.json) as the note's results block, with the note's rule for
phase 2. References: E069's F0 and FM (lambda 4e-4, seed 0, 80,000 steps) geo bits on the same dev scenes.
Reduction of an arm against G0: 100 (B_G0 - B_arm) / B_G0 on the 20 scenes' total, and per scene (mean, SE over
scenes). The rule (fixed before any E074 run):
  V* = the context arm (G1 G1e G2 G3 G3e) with the largest total reduction;
  phase 2 when V*'s total reduction >= 0.5 % and its scene-wise mean > 2 SE;
  otherwise, if the gap V* - G0 on the curve (5 dev scenes' first parts) is wider at 80,000 steps than at 40,000,
  one 4x longer pair (V* and G0); otherwise stop (recorded).

    python -m gsclab.analysis.fcgs_geo_context
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, replace_block, wandb_links

NOTE = NOTES / "E074_fcgs_geo_context.md"
RUNS = OUTPUTS / "E074" / "explore" / "lmb0.0004"
E069 = OUTPUTS / "E069" / "lmb0.0004"
ARMS = ("G0", "G1", "G1e", "G2", "G3", "G3e")
CONTEXT = ("G1", "G1e", "G2", "G3", "G3e")
DESCRIPTION = {"G0": "E069のFMのgeo", "G1": "CC3", "G1e": "CC8", "G2": "位置の特徴", "G3": "CC3＋位置の特徴",
               "G3e": "CC8＋位置の特徴"}
MIN_TOTAL = 0.5
CURVE_STEPS = (40000, 80000)
CHANNEL_REPORTS = OUTPUTS / "E074" / "explore" / "channels"   # gsclab.probes.fcgs_geo_channels (description)
CHANNEL_GROUPS = {"不透明度": [0], "スケール": [1, 2, 3], "回転": [4, 5, 6, 7]}


def dev_geo(path: Path, key: str = "fcgs_geo") -> dict[str, tuple[float, int]] | None:
    """scene -> (geo ideal bits, Gaussians) of a run's final dev evaluation (E069's runs: key "fcgs")."""
    if not (path / "results.json").exists():
        return None
    dev = json.loads((path / "results.json").read_text())[key].get("dev")
    if not dev:
        return None
    return {scene: (v["geo"]["ideal"], v["gaussians"]) for scene, v in dev.items()}


def curve(path: Path) -> dict[int, float]:
    metrics = path / "metrics.jsonl"
    if not metrics.exists():
        return {}
    records = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
    return {r["iteration"]: r["test_dev_geo_bits"] for r in records if "test_dev_geo_bits" in r}


def runs(folder: Path = RUNS) -> dict[str, dict]:
    out = {}
    for arm in ARMS:
        dev = dev_geo(folder / f"{arm}_seed0")
        if dev is not None:
            out[arm] = {"dev": dev, "curve": curve(folder / f"{arm}_seed0")}
    return out


def reduction(ref: dict, arm: dict) -> dict:
    """Total and scene-wise reduction (%) of `arm` against `ref` on their common scenes."""
    scenes = sorted(set(ref) & set(arm))
    total = 100.0 * (sum(ref[s][0] for s in scenes) - sum(arm[s][0] for s in scenes)) / sum(ref[s][0] for s in scenes)
    per = [100.0 * (ref[s][0] - arm[s][0]) / ref[s][0] for s in scenes]
    mean = sum(per) / len(per)
    sd = math.sqrt(sum((x - mean) ** 2 for x in per) / (len(per) - 1)) if len(per) > 1 else float("nan")
    return {"scenes": len(scenes), "total": total, "mean": mean, "se": sd / math.sqrt(len(per)),
            "positive": sum(x > 0 for x in per)}


def readings(rs: dict) -> dict:
    """The note's rule, once the six arms are in."""
    if any(a not in rs for a in ARMS):
        return {}
    red = {a: reduction(rs["G0"]["dev"], rs[a]["dev"]) for a in CONTEXT}
    best = max(CONTEXT, key=lambda a: red[a]["total"])
    r = red[best]
    proceed = r["total"] >= MIN_TOTAL and r["mean"] > 2 * r["se"]
    gaps = {}
    for step in CURVE_STEPS:
        g0, v = rs["G0"]["curve"].get(step), rs[best]["curve"].get(step)
        gaps[step] = (g0 - v) / g0 * 100.0 if g0 and v else float("nan")
    longer = (not proceed) and gaps[CURVE_STEPS[1]] > gaps[CURVE_STEPS[0]]
    return {"reductions": red, "best": best, "phase2": proceed, "longer_pair": longer, "gaps": gaps}


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    if v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def table(rs: dict, refs: dict) -> list[str]:
    links = wandb_links()
    lines = ["| arm | 中身 | devのgeo（ビット/個） | G0に対する減り：合計 | シーンごとの平均 ± SE | 減ったシーン | F0に対する減り | W&B |",
             "|---|---|---|---|---|---|---|---|"]
    for name, dev in (("F0（E069）", refs.get("F0")), ("FM（E069、80,000回）", refs.get("FM"))):
        if dev:
            bits, n = sum(v[0] for v in dev.values()), sum(v[1] for v in dev.values())
            lines.append(f"| {name} | 参考 | {num(bits / n)} | — | — | — | "
                         f"{num(reduction(refs['F0'], dev)['total'], 2, sign=True)}% | |")
    for arm in ARMS:
        if arm not in rs:
            continue
        dev = rs[arm]["dev"]
        bits, n = sum(v[0] for v in dev.values()), sum(v[1] for v in dev.values())
        r = reduction(rs["G0"]["dev"], dev) if "G0" in rs else None
        f0 = reduction(refs["F0"], dev)["total"] if refs.get("F0") else float("nan")
        path = RUNS / f"{arm}_seed0"
        url = links.get(str(path.relative_to(ROOT)), "") if path.is_relative_to(ROOT) else ""
        cells = (f"{num(r['total'], 3, sign=True)}% | {num(r['mean'], 3, sign=True)} ± {num(r['se'], 3)} | "
                 f"{r['positive']}/{r['scenes']}") if r and arm != "G0" else "— | — | —"
        lines.append(f"| {arm} | {DESCRIPTION[arm]} | {num(bits / n)} | {cells} | {num(f0, 2, sign=True)}% | {link(url)} |")
    return lines


def curve_table(rs: dict) -> list[str]:
    steps = sorted({s for r in rs.values() for s in r["curve"]})
    if not steps:
        return []
    lines = ["| arm | " + " | ".join(f"{s:,}回" for s in steps) + " |", "|---|" + "---|" * len(steps)]
    for arm in ARMS:
        if arm in rs:
            lines.append(f"| {arm} | " + " | ".join(num(rs[arm]["curve"].get(s, float("nan")) / 1e6, 4)
                                                     for s in steps) + " |")
    return lines


def readings_lines(rs: dict) -> list[str]:
    out = readings(rs)
    done = "、".join(a for a in ARMS if a in rs)
    head = f"読み方（事前に固定。揃ったarm：{done or 'なし'}）"
    if not out:
        return [head + "。6つのarmが揃ってから読む。"]
    r = out["reductions"][out["best"]]
    lines = [head + "。", "",
             f"- V* = {out['best']}（{DESCRIPTION[out['best']]}）：合計の減り {num(r['total'], 3, sign=True)}%、"
             f"シーンごとの平均 {num(r['mean'], 3, sign=True)} ± {num(r['se'], 3)}（2 SE = {num(2 * r['se'], 3)}）",
             f"- 曲線の差（V* − G0、devの5シーン）：40,000回 {num(out['gaps'][40000], 3, sign=True)}%、"
             f"80,000回 {num(out['gaps'][80000], 3, sign=True)}%"]
    if out["phase2"]:
        nxt = f"第2段に進む：{out['best']}の問い合わせで、MLP・学んだ辞書・乱数で固定した辞書とG0（3λ × 2 seed）を事前登録する"
    elif out["longer_pair"]:
        nxt = f"第2段には進まない。差が広がっているので、{out['best']}とG0を4倍の回数（320,000回）で1回ずつ回して読む"
    else:
        nxt = "第2段には進まない。「復号器が持つチャネルと位置の情報は、共有の学習では、この形でgeoのビットを減らさない」と記録する"
    lines.append(f"- その後：{nxt}")
    return lines


def channel_reports(folder: Path = CHANNEL_REPORTS) -> dict[str, dict]:
    out = {}
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        out[r["name"]] = r
    return out


def channel_table(cr: dict) -> list[str]:
    """Description: per channel group, the share of G0's geo bits and each subject's reduction against G0 (%)."""
    if "G0" not in cr:
        return []
    group = lambda r, cols: sum(sum(v[c] for c in cols) for v in r["dev"].values())       # noqa: E731
    g0 = {name: group(cr["G0"], cols) for name, cols in CHANNEL_GROUPS.items()}
    total = sum(g0.values())
    lines = ["| 対象 | " + " | ".join(f"{name}（G0の{100 * g0[name] / total:.1f}%）" for name in CHANNEL_GROUPS) + " |",
             "|---|" + "---|" * len(CHANNEL_GROUPS)]
    for name in ("F0", "E069_FM") + ARMS:
        if name in cr and name != "G0":
            lines.append(f"| {name} | " + " | ".join(
                f"{num(100 * (g0[g] - group(cr[name], cols)) / g0[g], 2, sign=True)}%"
                for g, cols in CHANNEL_GROUPS.items()) + " |")
    return lines


def block(rs: dict, refs: dict, cr: dict | None = None) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_geo_context` が自動生成。devの20シーン、全部分、geoの理想のビット）", ""]
    if not rs:
        return "\n".join(lines + ["runがまだない。", ""]) + "\n"
    lines += table(rs, refs)
    ct = curve_table(rs)
    if ct:
        lines += ["", "学習の曲線（devの5シーンの最初の部分、geoのビット、百万）：", ""] + ct
    chan = channel_table(cr or {})
    if chan:
        lines += ["", "記述：チャネルの群ごとの、G0に対する減り（devの20シーン、全部分。gsclab.probes.fcgs_geo_channels）：", ""] + chan
    lines += [""] + readings_lines(rs) + [""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    refs = {"F0": dev_geo(E069 / "F0", "fcgs"), "FM": dev_geo(E069 / "FM_seed0_80k", "fcgs")}
    replace_block(NOTE, block(runs(), refs, channel_reports()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
