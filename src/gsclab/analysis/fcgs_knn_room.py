"""E081 (docs/experiments/E081_fcgs_knn_memory_room.md): the results block from gsclab.probes.fcgs_knn_room's report
(outputs/E081/knn_room.json). Per form (X: the 96-scene memory's nearest rows; R: rows of the memory drawn at random,
the control; X24: X's memory cut to 24 scenes) and stream: the saving against FM's own bits on the scenes the fit did
not see (the other fold), mean +- SE over scenes and the scenes with a saving; the same over the main symbols (each
stream's sampled bits scaled to the part by its rows). The note's reading (fixed before the probe ran), on the
memory's own room, X - R over the main symbols paired by scene: >= 0.5 % and > 2 SE -> room (register the learnt
form); otherwise >= 0.1 % -> small; otherwise almost none.

    python -m gsclab.analysis.fcgs_knn_room
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E081_fcgs_knn_memory_room.md"
REPORT = OUTPUTS / "E081" / "knn_room.json"
STREAMS = ("fea", "feq", "geo")
FORMS = ("X", "R", "X24")
ROOM, SMALL = 0.5, 0.1
SCENES = 20


def load(path: Path = REPORT) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def saving(st: dict, form: str, which: str = "held_out") -> float:
    return 100.0 * (st["base_bits"] - st[which][form]) / st["base_bits"]


def main_saving(scene: dict, form: str, which: str = "held_out") -> float:
    """% of the main symbols' bits (fea + feq + geo, each stream's sampled bits scaled to the part)."""
    saved = total = 0.0
    for s in STREAMS:
        st = scene["streams"][s]
        scale = st["part_rows"] / st["rows"]
        saved += scale * (st["base_bits"] - st[which][form])
        total += scale * st["base_bits"]
    return 100.0 * saved / total


def stats(values: list[float]) -> dict:
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "se": se, "positive": sum(v > 0 for v in values)}


def summary(r: dict) -> dict:
    """{(form or difference, stream or "main"): stats over scenes} of the held-out savings; ("in", form): in-sample."""
    scenes = list(r["scenes"].values())
    out = {}
    for f in FORMS:
        for s in STREAMS:
            out[(f, s)] = stats([saving(sc["streams"][s], f) for sc in scenes])
        out[(f, "main")] = stats([main_saving(sc, f) for sc in scenes])
        out[("in", f)] = stats([main_saving(sc, f, "in_sample") for sc in scenes])
    for name, a, b in (("X-R", "X", "R"), ("X-X24", "X", "X24")):
        for s in STREAMS:
            out[(name, s)] = stats([saving(sc["streams"][s], a) - saving(sc["streams"][s], b) for sc in scenes])
        out[(name, "main")] = stats([main_saving(sc, a) - main_saving(sc, b) for sc in scenes])
    return out


def reading(sm: dict) -> dict:
    """The note's reading, once the 20 scenes are in."""
    if ("X-R", "main") not in sm or sm[("X-R", "main")]["n"] < SCENES:
        return {}
    st = sm[("X-R", "main")]
    if st["mean"] >= ROOM and st["mean"] > 2 * st["se"]:
        case = "room"
    elif st["mean"] >= SMALL:
        case = "small"
    else:
        case = "none"
    trend = sm[("X-X24", "main")]
    return {"case": case, "mean": st["mean"], "se": st["se"],
            "grows": trend["mean"] > 0 and trend["mean"] > 2 * trend["se"]}


def num(v: float, digits: int = 3, sign: bool = False) -> str:
    if v is None or v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def cell(st: dict) -> str:
    return f"{num(st['mean'], 3, True)} ± {num(st['se'], 3)}"


def fit_means(r: dict, s: str, form: str, key: str) -> float | None:
    vals = [f[key] for k, f in r["fits"].items() if k.startswith(f"{s}/{form}/") and key in f]
    return sum(vals) / len(vals) if vals else None


def block(r: dict) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_knn_room` が自動生成。devのシーンの最初の部分。理想のビット、%）", ""]
    if not r:
        return "\n".join(lines + ["probeの報告がまだない。", ""]) + "\n"
    sm = summary(r)
    lines += ["見ていないシーン（もう一方の折り）での、FMからの減り（シーンの平均 ± SE）：", "",
              "| 形 | fea | feq | geo | 主な記号 | 減ったシーン | 主な記号（合わせた側、記述） |",
              "|---|---|---|---|---|---|---|"]
    for f in FORMS:
        m = sm[(f, "main")]
        lines.append(f"| {f} | " + " | ".join(cell(sm[(f, s)]) for s in STREAMS)
                     + f" | {cell(m)} | {m['positive']}/{m['n']} | {num(sm[('in', f)]['mean'], 3, True)} |")
    for name, label in (("X-R", "X − R（記憶そのもの）"), ("X-X24", "X − X24（記憶の大きさ）")):
        m = sm[(name, "main")]
        lines.append(f"| {label} | " + " | ".join(cell(sm[(name, s)]) for s in STREAMS)
                     + f" | {cell(m)} | {m['positive']}/{m['n']} | — |")
    out = reading(sm)
    lines.append("")
    if not out:
        lines.append("- 読み方：20シーンが揃ってから。")
    else:
        text = {"room": "記憶そのものの余地がある（学ぶ形を、新しいノートで事前登録する）",
                "small": "記憶そのものの余地は小さい（学ぶ形は、すぐには登録しない）",
                "none": "他のシーンの行の記憶は、devで、FMのパラメータに足すものがほとんどない"}[out["case"]]
        lines.append(f"- 読み方（事前に固定、X − R、主な記号：{num(out['mean'], 3, True)}% ± {num(out['se'], 3)}）：{text}。")
        if out["case"] == "small":
            lines.append("  - X − X24は" + ("正で2 SEより大きい（記憶を大きくすると増える）。" if out["grows"]
                                            else "2 SEを超えて正ではない。"))
    lines += ["", "記述（判定に使わない）：", ""]
    for s in STREAMS:
        mem = r["memory"][s]
        parts = []
        for f in FORMS:
            a = fit_means(r, s, f, "alpha_mean")
            h = fit_means(r, s, f, "h_over_q_median")
            text = f"{f}：α {num(a, 4)}、h/q {num(h, 2)}"
            if f != "R":
                parts.append(text + f"、τ/d̄ {num(fit_means(r, s, f, 'tau_over_dbar'), 2)}、"
                             f"実効の近傍 {num(fit_means(r, s, f, 'effective_neighbours'), 1)}、"
                             f"d̄（一番近い距離の中央値） {num(fit_means(r, s, f, 'dbar'), 2)}")
            else:
                parts.append(text)
        lines.append(f"- {s}（記憶 {mem['entries']:,}組、うち24シーン {mem['entries_small']:,}組、"
                     f"鍵 {mem['key_bytes'] / 1e9:.2f} GB、記号 {mem['value_bytes'] / 1e9:.2f} GB）："
                     + "。".join(parts) + "（群・折りの平均）。")
    diffs = [100.0 * (sc["streams"][s]["fcgs_bits"] - sc["streams"][s]["base_bits"]) / sc["streams"][s]["base_bits"]
             for sc in r["scenes"].values() for s in STREAMS]
    lines.append(f"- FCGSの単精度のビットと、ここのFMのビットの差は、シーン × streamで"
                 f"{num(min(diffs), 4, True)}〜{num(max(diffs), 4, True)}%。")
    return "\n".join(lines + [""]) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(load()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
