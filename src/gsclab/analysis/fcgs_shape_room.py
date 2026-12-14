"""E076 (docs/experiments/E076_fcgs_shape_room.md): the results block from gsclab.probes.fcgs_shape_room's reports
(outputs/E076/<base>.json). Per base, correction family (R0, R1, R2) and stream: the saving of the corrected bits on
the scenes the fit did not see (the other fold), mean +- SE over scenes and the scenes with a saving; the same over
the main symbols (each stream's sampled bits scaled to the part by its rows); the saving on the fit's own scenes
(descriptive). The note's reading (fixed before the probe ran), on FM, with the larger of R1's and R2's mean saving
over the main symbols: >= 0.5 % and > 2 SE -> room for a shared correction of the shape (H-C); otherwise >= 0.1 %
-> small; otherwise almost none.

    python -m gsclab.analysis.fcgs_shape_room
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E076_fcgs_shape_room.md"
REPORTS = OUTPUTS / "E076"
STREAMS = ("fea", "feq", "geo")
FAMILIES = ("R0", "R1", "R2")
BASES = ("F0", "FM")
ROOM, SMALL = 0.5, 0.1
SCENES = 20


def reports(folder: Path = REPORTS) -> dict[str, dict]:
    return {b: json.loads((folder / f"{b}.json").read_text()) for b in BASES if (folder / f"{b}.json").exists()}


def saving(st: dict, family: str, which: str = "held_out") -> float:
    return 100.0 * (st["base_bits"] - st[which][family]) / st["base_bits"]


def main_saving(scene: dict, family: str, which: str = "held_out") -> float:
    """% of the main symbols' bits (fea + feq + geo, each stream's sampled bits scaled to the part)."""
    saved = total = 0.0
    for s in STREAMS:
        st = scene["streams"][s]
        scale = st["part_rows"] / st["rows"]
        saved += scale * (st["base_bits"] - st[which][family])
        total += scale * st["base_bits"]
    return 100.0 * saved / total


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "positive": sum(v > 0 for v in values)}


def summary(rs: dict) -> dict:
    """{(base, family, stream or "main"): stats over scenes} of the held-out savings, plus ("in", ...) in-sample."""
    out = {}
    for base, r in rs.items():
        scenes = list(r["scenes"].values())
        for f in FAMILIES:
            for s in STREAMS:
                out[(base, f, s)] = stats([saving(sc["streams"][s], f) for sc in scenes])
            out[(base, f, "main")] = stats([main_saving(sc, f) for sc in scenes])
            out[("in", base, f, "main")] = stats([main_saving(sc, f, "in_sample") for sc in scenes])
    return out


def reading(sm: dict) -> dict:
    """The note's reading on FM, once its 20 scenes are in."""
    if ("FM", "R1", "main") not in sm or sm[("FM", "R1", "main")]["n"] < SCENES:
        return {}
    family = max(("R1", "R2"), key=lambda f: sm[("FM", f, "main")]["mean"])
    st = sm[("FM", family, "main")]
    if st["mean"] >= ROOM and st["mean"] > 2 * st["se"]:
        case = "room"
    elif st["mean"] >= SMALL:
        case = "small"
    else:
        case = "none"
    return {"case": case, "family": family, "mean": st["mean"], "se": st["se"]}


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    if v is None or v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def cell(st: dict) -> str:
    return f"{num(st['mean'], 3, True)} ± {num(st['se'], 3)}"


def shares(r: dict, key: str, s: str) -> list[float]:
    scenes = list(r["scenes"].values())
    k = len(scenes[0]["streams"][s][key])
    return [sum(sc["streams"][s][key][i] for sc in scenes) / len(scenes) for i in range(k)]


def block(rs: dict) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_shape_room` が自動生成。devのシーンの最初の部分。理想のビット、%）", ""]
    if not rs:
        return "\n".join(lines + ["probeの報告がまだない。", ""]) + "\n"
    sm = summary(rs)
    lines += ["見ていないシーン（もう一方の折り）での減り（シーンの平均 ± SE）：", "",
              "| 元 | 補正 | fea | feq | geo | 主な記号 | 減ったシーン | 主な記号（合わせた側、記述） |",
              "|---|---|---|---|---|---|---|---|"]
    for base in rs:
        for f in FAMILIES:
            m = sm[(base, f, "main")]
            lines.append(f"| {base} | {f} | " + " | ".join(cell(sm[(base, f, s)]) for s in STREAMS)
                         + f" | {cell(m)} | {m['positive']}/{m['n']} | {num(sm[('in', base, f, 'main')]['mean'], 3, True)} |")
    out = reading(sm)
    lines.append("")
    if not out:
        lines.append("- 読み方：FMの20シーンが揃ってから。")
    else:
        text = {"room": "共有の形の補正で取れる余地がある（H-Cの学ぶ実験を、新しいノートで事前登録する）",
                "small": "形の余地は小さい（H-Cは後回し）",
                "none": "共有の補正で直す形の余地はほとんどない（H-Cを「形の辞書」の形では進めない）"}[out["case"]]
        lines.append(f"- 読み方（事前に固定、FMの上で、R1とR2の大きい方＝{out['family']}：{num(out['mean'], 3, True)}% ± "
                     f"{num(out['se'], 3)}）：{text}。")
    lines += ["", "記述（判定に使わない）：", ""]
    for base, r in rs.items():
        diffs = [100.0 * (sc["streams"][s]["fcgs_bits"] - sc["streams"][s]["base_bits"]) / sc["streams"][s]["base_bits"]
                 for sc in r["scenes"].values() for s in STREAMS]
        lines.append(f"- {base}：FCGSの単精度のビットと倍精度の元のビットの差は、シーン × streamで"
                     f"{num(min(diffs), 4, True)}〜{num(max(diffs), 4, True)}%。")
        for s in STREAMS:
            sp = " / ".join(f"{100 * v:.1f}" for v in shares(r, "spread_share", s))
            hv = " / ".join(f"{100 * v:.1f}" for v in shares(r, "heaviest_share", s))
            dev = {f: [r["fits"][f"{s}/{f}/fold{k}"]["deviation_bits"] for k in (0, 1)] for f in FAMILIES}
            lines.append(f"  - {s}：広がりの段の記号の割合（%、8段）{sp}。一番重い成分の割合（%）{hv}。"
                         "補正のPITの偏り（恒等からのKL、ビット、2つの折りの平均）："
                         + "、".join(f"{f} {num(sum(v) / 2, 4)}" for f, v in dev.items()) + "。")
    return "\n".join(lines + [""]) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(reports()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
