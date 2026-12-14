"""E075 (docs/experiments/E075_fcgs_scene_adaptation_room.md): the results block from gsclab.probes.fcgs_scene_adapt's
reports (outputs/E075/<base>_<scene 12>.json). Per base, adjustment and stream: the saving on A (the rows it was
fitted on: what a sent adjustment gets), on B (other rows of the part: how much it fitted the rows themselves), the
side information's share (8 bits a number, of the part's stream bits as estimated) and the net saving (A - share);
mean +- SE over scenes and the scenes with a net saving; the same summed over the main symbols (fea + feq + geo).
The note's reading (fixed before the probe ran), on FM: S or T with a net saving >= 0.5 % of a stream (mean over
scenes) -> room a small sent adjustment takes; otherwise C's saving on B (the better of its two learning rates)
>= 0.5 % of a stream -> room, but not for one vector or the statistics; otherwise little room.

    python -m gsclab.analysis.fcgs_scene_adapt
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E075_fcgs_scene_adaptation_room.md"
REPORTS = OUTPUTS / "E075"
STREAMS = ("fea", "feq", "geo")
ADJUSTMENTS = {"F0": ("S",), "FM": ("S", "T", "C0.0001", "C0.001")}
LINE = 0.5
BITS_PER_NUMBER = 8


def reports(folder: Path = REPORTS) -> dict[tuple[str, str], dict]:
    out = {}
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        out[(r["base"], r["scene"])] = r
    return out


def saving(stream: dict, adj: str, which: str) -> float:
    return 100.0 * (stream["base"][which] - stream[adj][which]) / stream["base"][which]


def share(stream: dict, adj: str) -> float:
    return 100.0 * stream[adj]["params"] * BITS_PER_NUMBER / stream["part_bits_estimate"]


def main_net(report: dict, adj: str) -> float:
    """Net saving over the main symbols (% of the part's fea + feq + geo bits, as estimated)."""
    saved = total = 0.0
    for s in STREAMS:
        st = report["streams"][s]
        part = st["part_bits_estimate"]
        saved += saving(st, adj, "A") / 100.0 * part - st[adj]["params"] * BITS_PER_NUMBER
        total += part
    return 100.0 * saved / total


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "positive": sum(v > 0 for v in values)}


def summary(rs: dict) -> dict:
    """{(base, adj, stream or "main"): {"A", "B", "share", "net": stats}}."""
    out = {}
    for base, adjs in ADJUSTMENTS.items():
        scenes = [r for (b, _), r in rs.items() if b == base]
        if not scenes:
            continue
        for adj in adjs:
            for s in STREAMS:
                sts = [r["streams"][s] for r in scenes]
                out[(base, adj, s)] = {"A": stats([saving(st, adj, "A") for st in sts]),
                                       "B": stats([saving(st, adj, "B") for st in sts]),
                                       "share": stats([share(st, adj) for st in sts]),
                                       "net": stats([saving(st, adj, "A") - share(st, adj) for st in sts])}
            out[(base, adj, "main")] = {"net": stats([main_net(r, adj) for r in scenes])}
    return out


def reading(sm: dict, scenes: int = 20) -> dict:
    """The note's reading on FM, once its 20 scenes are in."""
    if sum(1 for k in sm if k[0] == "FM" and k[2] == "geo") == 0 or sm[("FM", "S", "geo")]["net"]["n"] < scenes:
        return {}
    small = [(adj, s) for adj in ("S", "T") for s in STREAMS if sm[("FM", adj, s)]["net"]["mean"] >= LINE]
    best_c = {s: max(("C0.0001", "C0.001"), key=lambda a: sm[("FM", a, s)]["B"]["mean"]) for s in STREAMS}
    upper = [s for s in STREAMS if sm[("FM", best_c[s], s)]["B"]["mean"] >= LINE]
    if small:
        case = "small"
    elif upper:
        case = "upper_only"
    else:
        case = "little"
    return {"case": case, "small": small, "upper": upper, "best_c": best_c}


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    if v is None or v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def cell(st: dict) -> str:
    return f"{num(st['mean'], 3, True)} ± {num(st['se'], 3)}"


def block(rs: dict) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_scene_adapt` が自動生成。devのシーンの最初の部分。理想のビット、%）", ""]
    if not rs:
        return "\n".join(lines + ["probeの報告がまだない。", ""]) + "\n"
    counts = {b: sum(1 for (bb, _) in rs if bb == b) for b in ADJUSTMENTS}
    lines += ["報告：" + "、".join(f"{b} {c}/20" for b, c in counts.items()), "",
              "| 元 | 調整 | stream | 組Aでの減り | 組Bでの減り | 費用（8ビット/数） | 正味（A − 費用） | 正味が減ったシーン |",
              "|---|---|---|---|---|---|---|---|"]
    sm = summary(rs)
    for base, adjs in ADJUSTMENTS.items():
        for adj in adjs:
            for s in STREAMS:
                v = sm.get((base, adj, s))
                if v is None:
                    continue
                lines.append(f"| {base} | {adj} | {s} | {cell(v['A'])} | {cell(v['B'])} | {num(v['share']['mean'], 4)} | "
                             f"{cell(v['net'])} | {v['net']['positive']}/{v['net']['n']} |")
            m = sm.get((base, adj, "main"))
            if m is not None:
                lines.append(f"| {base} | {adj} | 主な記号 | — | — | — | {cell(m['net'])} | {m['net']['positive']}/{m['net']['n']} |")
    out = reading(sm)
    lines.append("")
    if not out:
        lines.append("- 読み方：FMの20シーンが揃ってから。")
    else:
        text = {"small": "シーンごとの少しの情報で取れる余地がある（" + "、".join(f"{a}の{s}" for a, s in out["small"]) + "）",
                "upper_only": "余地はあるが、1本のベクトルや統計では取れない（Cの組Bで0.5%以上：" + "、".join(out["upper"]) + "）",
                "little": "共有で学んだモデルの上には、シーンごとの調整の余地がほとんど残っていない"}[out["case"]]
        lines.append(f"- 読み方（事前に固定、FMの上で）：{text}。Cは組Bでの減りが大きい学習率："
                     + "、".join(f"{s} {out['best_c'][s][1:]}" for s in STREAMS) + "。")
    return "\n".join(lines + [""]) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(reports()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
