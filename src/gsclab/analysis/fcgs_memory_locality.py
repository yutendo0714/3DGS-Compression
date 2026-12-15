"""E083 (docs/experiments/E083_fcgs_memory_locality.md): the results block from gsclab.probes.fcgs_memory_locality's
report (outputs/E083/memory_locality.json) with E082's (outputs/E082/self_memory_room.json) for S and RS on the same
rows. Per form (G: the 16 nearest earlier rows in 3D; SN: the 16 of the 64 nearest in 3D (C64) nearest by the key;
SF: the 16 nearest by the key outside C64) and stream: the saving against FM's own bits on the scenes the fit did not
see, mean +- SE over scenes; the same over the main symbols. The note's readings (fixed before the probe ran):
- A (the learnt form's candidates), S - SN over the main symbols paired by scene: < 0.1 % or not > 2 SE -> the near
  candidates suffice; otherwise the far rows add;
- B (the choice among the near candidates), SN - G: >= 0.1 % and > 2 SE -> the key helps; otherwise the distance
  suffices.
Descriptive: G - RS, SN - RS, SF - RS, S - G; by coding stage; S's neighbours in C64; the first neighbour's symbol
matching the row's; the fits; the checks.

    python -m gsclab.analysis.fcgs_memory_locality
"""
import argparse
import json
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block
from .fcgs_knn_room import cell, main_saving, num, saving, stats
from .fcgs_self_memory_room import stage_saving

NOTE = NOTES / "E083_fcgs_memory_locality.md"
REPORT = OUTPUTS / "E083" / "memory_locality.json"
E082_REPORT = OUTPUTS / "E082" / "self_memory_room.json"
STREAMS = ("fea", "feq", "geo")
FORMS = ("G", "SN", "SF")
THRESHOLD = 0.1
SCENES = 20
DIFFERENCES = (("S", "SN", "S − SN（近い候補に限ると失うもの、読み方A）"),
               ("SN", "G", "SN − G（近い候補の中で鍵が足すもの、読み方B）"),
               ("G", "RS", "G − RS（記述）"), ("SN", "RS", "SN − RS（記述）"), ("SF", "RS", "SF − RS（記述）"),
               ("S", "G", "S − G（記述）"))


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def merged(r: dict, e082: dict) -> dict:
    """Per scene in both reports: E083's streams with E082's S and RS added to the held-out savings' forms (each
    form's saving is taken against its own report's FM bits)."""
    out = {}
    for sid, sc in r.get("scenes", {}).items():
        if sid not in e082.get("scenes", {}):
            continue
        streams = {}
        for s in STREAMS:
            a, b = sc["streams"][s], e082["scenes"][sid]["streams"][s]
            streams[s] = {"rows": a["rows"], "part_rows": a["part_rows"], "base_bits": a["base_bits"],
                          "base_by_stage": a["base_by_stage"],
                          "held_out": {**a["held_out"],
                                       **{f: a["base_bits"] - (b["base_bits"] - b["held_out"][f]) for f in ("S", "RS")}},
                          "held_out_by_stage": {**a["held_out_by_stage"],
                                                **{f: [a["base_by_stage"][t] - (b["base_by_stage"][t]
                                                                                  - b["held_out_by_stage"][f][t])
                                                       for t in range(4)] for f in ("S", "RS")}},
                          "in_sample": a["in_sample"]}
        out[sid] = {"streams": streams}
    return out


def summary(r: dict, e082: dict) -> dict:
    """{(form or difference, stream or "main"): stats over the scenes in both reports}; ("stage", form, g)."""
    scenes = list(merged(r, e082).values())
    out = {}
    if not scenes:
        return out
    for f in FORMS + ("S", "RS"):
        for s in STREAMS:
            out[(f, s)] = stats([saving(sc["streams"][s], f) for sc in scenes])
        out[(f, "main")] = stats([main_saving(sc, f) for sc in scenes])
        for g in range(4):
            vals = [v for v in (stage_saving(sc, f, g) for sc in scenes) if v is not None]
            if vals:
                out[("stage", f, g)] = stats(vals)
    for f in FORMS:
        out[("in", f)] = stats([main_saving(sc, f, "in_sample") for sc in scenes])
    for a, b, _ in DIFFERENCES:
        for s in STREAMS:
            out[(f"{a}-{b}", s)] = stats([saving(sc["streams"][s], a) - saving(sc["streams"][s], b) for sc in scenes])
        out[(f"{a}-{b}", "main")] = stats([main_saving(sc, a) - main_saving(sc, b) for sc in scenes])
    return out


def reading(sm: dict) -> dict:
    """The note's readings, once the 20 scenes are in."""
    if ("S-SN", "main") not in sm or sm[("S-SN", "main")]["n"] < SCENES:
        return {}
    a, b = sm[("S-SN", "main")], sm[("SN-G", "main")]
    far = a["mean"] >= THRESHOLD and a["mean"] > 2 * a["se"]
    key = b["mean"] >= THRESHOLD and b["mean"] > 2 * b["se"]
    return {"A": "far" if far else "near", "a_mean": a["mean"], "a_se": a["se"],
            "B": "key" if key else "distance", "b_mean": b["mean"], "b_se": b["se"]}


def fit_means(r: dict, s: str, form: str, key: str) -> float | None:
    vals = [f[key] for k, f in r["fits"].items() if k.startswith(f"{s}/{form}/") and key in f]
    return sum(vals) / len(vals) if vals else None


def described(r: dict, s: str) -> dict:
    """Summed descriptive counts of one stream over scenes and channel groups."""
    tot = {"rows": 0, "symbols": 0, "s_in_near": 0, "s_first_in_near": 0, "s_first_in_g": 0, "matches": {}}
    for sc in r["scenes"].values():
        for dsc in sc["streams"][s]["describe"].values():
            tot["rows"] += dsc["rows"]
            tot["symbols"] += dsc["rows"] * dsc["channels"]
            for k in ("s_in_near", "s_first_in_near", "s_first_in_g"):
                tot[k] += dsc[k]
            for f, v in dsc["matches"].items():
                tot["matches"][f] = tot["matches"].get(f, 0) + v
    return tot


def block(r: dict, e082: dict) -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_memory_locality` が自動生成。devのシーンの最初の部分。理想のビット、%）",
             ""]
    if not r or not e082:
        return "\n".join(lines + ["probeの報告（またはE082の報告）がまだない。", ""]) + "\n"
    sm = summary(r, e082)
    lines += ["見ていないシーン（もう一方の折り）での、FMからの減り（シーンの平均 ± SE。段0の行はFMのビットのまま含む。"
              "SとRSはE082の値）：", "",
              "| 形 | fea | feq | geo | 主な記号 | 減ったシーン |",
              "|---|---|---|---|---|---|"]
    for f in ("S", "RS") + FORMS:
        m = sm[(f, "main")]
        lines.append(f"| {f} | " + " | ".join(cell(sm[(f, s)]) for s in STREAMS) + f" | {cell(m)} | {m['positive']}/{m['n']} |")
    for a, b, label in DIFFERENCES:
        m = sm[(f"{a}-{b}", "main")]
        lines.append(f"| {label} | " + " | ".join(cell(sm[(f"{a}-{b}", s)]) for s in STREAMS)
                     + f" | {cell(m)} | {m['positive']}/{m['n']} |")
    out = reading(sm)
    lines.append("")
    if not out:
        lines.append("- 読み方：20シーンが揃ってから。")
    else:
        a_text = {"near": "近い候補で足りる（学ぶ形は、先の段の行のうち3次元で近い64行に注意を向ける）",
                  "far": "離れた行が足す（学ぶ形は、近い候補に加えて、固定した鍵で探した候補にも注意を向ける）"}[out["A"]]
        b_text = {"key": "鍵で選ぶことが効く（学ぶ形の注意は、候補の行の中身を読む）",
                  "distance": "距離で足りる（学ぶ形の主の形は、位置と候補の記号から注意を作る軽い形にする）"}[out["B"]]
        lines.append(f"- 読み方A（事前に固定、S − SN、主な記号：{num(out['a_mean'], 3, True)}% ± {num(out['a_se'], 3)}）："
                     f"{a_text}。")
        lines.append(f"- 読み方B（事前に固定、SN − G、主な記号：{num(out['b_mean'], 3, True)}% ± {num(out['b_se'], 3)}）："
                     f"{b_text}。")
    lines += ["", "記述（判定に使わない）：", ""]
    stage_cells = []
    for f in ("S", "RS") + FORMS:
        parts = [f"段{g} {cell(sm[('stage', f, g)])}" for g in range(4) if ("stage", f, g) in sm]
        stage_cells.append(f"{f}：" + "、".join(parts))
    lines.append("- 段ごとの主な記号の減り：" + "。".join(stage_cells) + "。")
    lines.append("- 主な記号（合わせた側、記述）：" + "、".join(f"{f} {num(sm[('in', f)]['mean'], 3, True)}" for f in FORMS) + "。")
    for s in STREAMS:
        t = described(r, s)
        rows = max(1, t["rows"])
        matches = "、".join(f"{f} {100 * v / max(1, t['symbols']):.1f}%" for f, v in t["matches"].items())
        lines.append(f"- {s}：Sの近傍16行のうちC64に入る数の平均 {t['s_in_near'] / rows:.2f}。"
                     f"Sの一番近い行がC64に入る割合 {100 * t['s_first_in_near'] / rows:.1f}%、"
                     f"3次元で近い16行（G）に入る割合 {100 * t['s_first_in_g'] / rows:.1f}%。"
                     f"一番近い行の記号が行の記号と一致する割合：{matches}。")
        parts = []
        for f in FORMS:
            parts.append(f"{f}：α {num(fit_means(r, s, f, 'alpha_mean'), 4)}、h/q {num(fit_means(r, s, f, 'h_over_q_median'), 2)}、"
                         f"τ/d̄ {num(fit_means(r, s, f, 'tau_over_dbar'), 2)}、実効の近傍 "
                         f"{num(fit_means(r, s, f, 'effective_neighbours'), 1)}、d̄ {num(fit_means(r, s, f, 'dbar'), 4)}")
        lines.append(f"  - 合わせた数（群・折りの平均）：" + "。".join(parts) + "。")
    checks = [sc["streams"][s]["s_check"] for sc in r["scenes"].values() for s in STREAMS]
    ties = sum(sc["streams"][s]["s_value_rows"] for sc in r["scenes"].values() for s in STREAMS)
    lines.append(f"- 確かめ：鍵で近い上位16行の距離の、E082のキャッシュとの相対の差の最大 {max(checks):.1e}。"
                 f"同じ距離の行の入れ替わりで記号の並びが違った行（群ごとに数える） {ties}。")
    pairing = r.get("pairing_with_e082", {})
    if pairing.get("pairs"):
        lines.append(f"- E082の行との対応（FMのビットの相対の差の最大、{pairing['pairs']}組）："
                     f"{pairing['max_relative_difference']:.1e}。")
    return "\n".join(lines + [""]) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.parse_args(argv)
    replace_block(NOTE, block(load(REPORT), load(E082_REPORT)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
