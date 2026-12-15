"""E082 (docs/experiments/E082_fcgs_self_memory_room.md): the results block from
gsclab.probes.fcgs_self_memory_room's report (outputs/E082/self_memory_room.json). Per form (S: the nearest rows of
the scene's own earlier coding stages; RS: rows of the same memory drawn at random, the control) and stream: the
saving against FM's own bits on the scenes the fit did not see (the other fold; all rows, stage 0's at FM's bits),
mean +- SE over scenes and the scenes with a saving; the same over the main symbols (each stream's sampled bits
scaled to the part by its rows). The note's readings (fixed before the probe ran):
- the key-matched memory's own room, S - RS over the main symbols paired by scene: >= 0.5 % and > 2 SE -> room
  (register the learnt form); otherwise >= 0.1 % -> small; otherwise almost none;
- the scene's own symbols without the key, RS over the main symbols: >= 0.5 % and > 2 SE -> the scene's statistics
  have room.
Descriptive: S - X with E081's other-scene memory on the same rows (paired by scene, when E081's report is there),
the savings by coding stage, the fits.

    python -m gsclab.analysis.fcgs_self_memory_room
"""
import argparse
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_knn_room import cell, main_saving, num, saving, stats

NOTE = NOTES / "E082_fcgs_self_memory_room.md"
REPORT = OUTPUTS / "E082" / "self_memory_room.json"
E081_REPORT = OUTPUTS / "E081" / "knn_room.json"
STREAMS = ("fea", "feq", "geo")
FORMS = ("S", "RS")
ROOM, SMALL = 0.5, 0.1
SCENES = 20


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def stage_saving(scene: dict, form: str, stage: int) -> float | None:
    """% of the main symbols' bits of one coding stage (each stream scaled to the part), held out."""
    saved = total = 0.0
    for s in STREAMS:
        st = scene["streams"][s]
        scale = st["part_rows"] / st["rows"]
        saved += scale * (st["base_by_stage"][stage] - st["held_out_by_stage"][form][stage])
        total += scale * st["base_by_stage"][stage]
    return 100.0 * saved / total if total > 0 else None


def summary(r: dict, e081: dict | None = None) -> dict:
    """{(form or difference, stream or "main"): stats over scenes} of the held-out savings; ("in", form): in-sample;
    ("stage", form, g): by coding stage; ("S-X", ...): against E081's X on the same scenes (if given)."""
    scenes = list(r["scenes"].values())
    out = {}
    for f in FORMS:
        for s in STREAMS:
            out[(f, s)] = stats([saving(sc["streams"][s], f) for sc in scenes])
        out[(f, "main")] = stats([main_saving(sc, f) for sc in scenes])
        out[("in", f)] = stats([main_saving(sc, f, "in_sample") for sc in scenes])
        for g in range(4):
            vals = [v for v in (stage_saving(sc, f, g) for sc in scenes) if v is not None]
            if vals:
                out[("stage", f, g)] = stats(vals)
    for s in STREAMS:
        out[("S-RS", s)] = stats([saving(sc["streams"][s], "S") - saving(sc["streams"][s], "RS") for sc in scenes])
    out[("S-RS", "main")] = stats([main_saving(sc, "S") - main_saving(sc, "RS") for sc in scenes])
    if e081:
        pairs = [(sc, e081["scenes"][sid]) for sid, sc in r["scenes"].items() if sid in e081.get("scenes", {})]
        if pairs:
            for s in STREAMS:
                out[("S-X", s)] = stats([saving(a["streams"][s], "S") - saving(b["streams"][s], "X") for a, b in pairs])
            out[("S-X", "main")] = stats([main_saving(a, "S") - main_saving(b, "X") for a, b in pairs])
            out[("X", "main")] = stats([main_saving(b, "X") for _, b in pairs])
    return out


def reading(sm: dict) -> dict:
    """The note's readings, once the 20 scenes are in."""
    if ("S-RS", "main") not in sm or sm[("S-RS", "main")]["n"] < SCENES:
        return {}
    st = sm[("S-RS", "main")]
    if st["mean"] >= ROOM and st["mean"] > 2 * st["se"]:
        case = "room"
    elif st["mean"] >= SMALL:
        case = "small"
    else:
        case = "none"
    rs = sm[("RS", "main")]
    return {"case": case, "mean": st["mean"], "se": st["se"],
            "statistics": rs["mean"] >= ROOM and rs["mean"] > 2 * rs["se"], "rs_mean": rs["mean"], "rs_se": rs["se"]}


def fit_means(r: dict, s: str, form: str, key: str) -> float | None:
    vals = [f[key] for k, f in r["fits"].items() if k.startswith(f"{s}/{form}/") and key in f]
    return sum(vals) / len(vals) if vals else None


def block(r: dict, e081: dict | None = None) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_self_memory_room` が自動生成。devのシーンの最初の部分。理想のビット、%）",
             ""]
    if not r:
        return "\n".join(lines + ["probeの報告がまだない。", ""]) + "\n"
    sm = summary(r, e081)
    lines += ["見ていないシーン（もう一方の折り）での、FMからの減り（シーンの平均 ± SE。段0の行はFMのビットのまま含む）：", "",
              "| 形 | fea | feq | geo | 主な記号 | 減ったシーン | 主な記号（合わせた側、記述） |",
              "|---|---|---|---|---|---|---|"]
    for f in FORMS:
        m = sm[(f, "main")]
        lines.append(f"| {f} | " + " | ".join(cell(sm[(f, s)]) for s in STREAMS)
                     + f" | {cell(m)} | {m['positive']}/{m['n']} | {num(sm[('in', f)]['mean'], 3, True)} |")
    m = sm[("S-RS", "main")]
    lines.append("| S − RS（鍵で選ぶこと） | " + " | ".join(cell(sm[("S-RS", s)]) for s in STREAMS)
                 + f" | {cell(m)} | {m['positive']}/{m['n']} | — |")
    if ("S-X", "main") in sm:
        m = sm[("S-X", "main")]
        lines.append("| S − X（E081の他のシーンの記憶との差、記述） | " + " | ".join(cell(sm[("S-X", s)]) for s in STREAMS)
                     + f" | {cell(m)} | {m['positive']}/{m['n']} | — |")
    out = reading(sm)
    lines.append("")
    if not out:
        lines.append("- 読み方：20シーンが揃ってから。")
    else:
        text = {"room": "自分のシーンの復号した行を鍵で選ぶ記憶に、余地がある（学ぶ形を、新しいノートで事前登録する）",
                "small": "自分のシーンの復号した行を鍵で選ぶ記憶の余地は小さい（学ぶ形は、すぐには登録しない）",
                "none": "自分のシーンの復号した行を鍵で選んでも、乱数で選ぶのと比べて、FMに足すものがほとんどない"}[out["case"]]
        lines.append(f"- 読み方1（事前に固定、S − RS、主な記号：{num(out['mean'], 3, True)}% ± {num(out['se'], 3)}）：{text}。")
        lines.append(f"- 読み方2（事前に固定、RS、主な記号：{num(out['rs_mean'], 3, True)}% ± {num(out['rs_se'], 3)}）："
                     + ("シーン自身の記号の統計に、余地がある（0.5%以上で、2 SEより大きい）。" if out["statistics"]
                        else "シーン自身の記号を乱数で混ぜるだけの余地は、0.5%に届かないか、2 SEを超えない。"))
    lines += ["", "記述（判定に使わない）：", ""]
    stage_cells = []
    for f in FORMS:
        parts = [f"段{g} {cell(sm[('stage', f, g)])}" for g in range(4) if ("stage", f, g) in sm]
        stage_cells.append(f"{f}：" + "、".join(parts))
    lines.append("- 段ごとの主な記号の減り（記憶は、段1が部分の1/6、段2が1/3、段3が2/3の行）：" + "。".join(stage_cells) + "。")
    if ("X", "main") in sm:
        lines.append(f"- 同じ行でのE081のX（他のシーンの記憶）：主な記号 {cell(sm[('X', 'main')])}。")
    for s in STREAMS:
        parts = []
        for f in FORMS:
            text = f"{f}：α {num(fit_means(r, s, f, 'alpha_mean'), 4)}、h/q {num(fit_means(r, s, f, 'h_over_q_median'), 2)}"
            if f == "S":
                text += (f"、τ/d̄ {num(fit_means(r, s, f, 'tau_over_dbar'), 2)}、"
                         f"実効の近傍 {num(fit_means(r, s, f, 'effective_neighbours'), 1)}、"
                         f"d̄（一番近い距離の中央値） {num(fit_means(r, s, f, 'dbar'), 2)}")
            parts.append(text)
        rows = [sc["streams"][s] for sc in r["scenes"].values()]
        share = sum(st["memory_rows"] for st in rows) / sum(st["rows"] for st in rows)
        lines.append(f"- {s}（記憶のある行 {100 * share:.1f}%）：" + "。".join(parts) + "（群・折りの平均）。")
    checks = [sc["streams"][s]["key_check"] for sc in r["scenes"].values() for s in STREAMS]
    lines.append(f"- 鍵の確かめ（全行から段ごとに計算した鍵と、E081の計算の仕方の、相対の差の最大）：{max(checks):.1e}。")
    pairing = r.get("pairing_with_e081", {})
    if pairing.get("pairs"):
        lines.append(f"- E081の行との対応（FMのビットの相対の差の最大、{pairing['pairs']}組）："
                     f"{pairing['max_relative_difference']:.1e}。")
    return "\n".join(lines + [""]) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(load(REPORT), load(E081_REPORT)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
