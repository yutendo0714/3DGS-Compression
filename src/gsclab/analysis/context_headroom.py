"""E034 tables: the context-headroom map on the theme's three development scenes (rules:
docs/experiments/E034_context_headroom.md).

Per run (outputs/E034/.../context_headroom.json from gsclab.probes.context_headroom): every variant's bits per
stream; the saving of a variant = (V0's bits - its bits) / the file's bits. H34 on the mean over the nine runs,
once all nine exist and every B0 stream reproduces the ledger within 0.2 % (or within the ~34 bytes of rANS framing
that the coder's cost leaves out, which exceed 0.2 % of the smallest latent streams).

    python -m gsclab.analysis.context_headroom
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from ..probes.context_headroom import COLLAPSED as COLLAPSED_BITS, LAMBDAS, SCENES, default_runs, report_path
from .baselines import NOTES, replace_block

NOTE = NOTES / "E034_context_headroom.md"
VARIANTS = ("V1", "V2", "V3", "V4", "V5", "V6", "V6c", "V7")
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "latent")
B0_TOLERANCE_PCT = 0.2
CRITERIA = {"H34-cap": "V1 >= 1%", "H34-free": "max(V2, V3) >= 1%", "H34-pass": "V4 >= 2%",
            "H34-chan": "V5 >= 1%", "H34-dict": "V6 >= 0.3% and V6 > V6c"}


def reports() -> list[dict]:
    out = []
    for run in default_runs():
        path = report_path(run)
        if path.exists():
            out.append(json.loads(path.read_text()))
    return out


SPLIT_VARIANTS = ("V4", "V7")     # each pass fitted on its own anchors: compared with V0 fitted the same way


def savings(report: dict) -> dict:
    """{variant: {stream group or 'all': saving against V0 (V0split for V4, V7) in % of the file}} for one run.
    A variant that does not touch a stream codes it as the reference does; a collapsed stream (B0 only) as B0."""
    variants = {v for row in report["streams"].values() for v in row} - {"V0", "V0split"}
    out = {}
    for variant in variants:
        saved = {}
        for name, row in report["streams"].items():
            v0 = row.get("V0", row["B0"])
            reference = row.get("V0split", v0) if variant in SPLIT_VARIANTS else v0
            bits = row.get(variant, reference)
            group = "latent" if name.startswith("latent") else name
            for key in (group, "all"):
                saved[key] = saved.get(key, 0.0) + reference - bits
        out[variant] = {k: 100 * v / report["file_bits"] for k, v in saved.items()}
    return out


FRAMING_BYTES = 64          # the rANS blocks' headers and flushes, which coder_rate leaves out (about 34 B a stream)


def reproduces(report: dict) -> bool:
    """Every stream within 0.2 % of the ledger, or within the framing bytes the coder's cost leaves out."""
    return all(abs(c["error_pct"]) <= B0_TOLERANCE_PCT or abs(c["ledger_bits"] - c["bits"]) / 8 <= FRAMING_BYTES
               for c in report["b0"].values() if c["bits"] > COLLAPSED_BITS)


def mean_savings(rows: list[dict]) -> dict:
    variants = {v for r in rows for v in r}
    return {v: {k: float(np.mean([r[v].get(k, 0.0) for r in rows])) for k in ("all", *STREAMS)} for v in variants}


def verdicts(mean: dict) -> dict:
    s = {v: mean[v]["all"] for v in mean}
    return {"H34-cap": s["V1"] >= 1.0, "H34-free": max(s["V2"], s["V3"]) >= 1.0, "H34-pass": s["V4"] >= 2.0,
            "H34-chan": s["V5"] >= 1.0, "H34-dict": s["V6"] >= 0.3 and s["V6"] > s["V6c"]}


def name_of(report: dict) -> str:
    parts = report["run"].split("/")
    return f"{parts[-2]} λ{parts[-1].split('_')[1][3:]}"


def table() -> str:
    rs = reports()
    rows = [savings(r) for r in rs]
    ok = [reproduces(r) for r in rs]
    lines = [f"### 集計（`python -m gsclab.analysis.context_headroom` が自動生成。{len(rs)}/9 run）", "",
             "各形の節約（V0に対するファイル全体の%、正が得。V4・V7はV0split（各パスを同じように当てはめたV0）に対する。"
             "B0はCOSA自身の確率モデル）。", "",
             "| run | B0の再現（最大の誤差%、枠の約34 Bを含む） | " + " | ".join(VARIANTS) + " | B0 |",
             "|---|---|" + "---|" * (len(VARIANTS) + 1)]
    for r, s, good in zip(rs, rows, ok):
        worst = max((abs(c["error_pct"]) for c in r["b0"].values() if c["bits"] > COLLAPSED_BITS), default=0.0)
        cells = [f"{s[v]['all']:+.2f}" if v in s else "—" for v in VARIANTS]
        lines.append(f"| {name_of(r)} | {worst:.3f}{'' if good else '（不合格）'} | " + " | ".join(cells)
                     + f" | {s['B0']['all']:+.2f} |")
    if rows:
        mean = mean_savings(rows)
        lines += ["", f"streamごとの節約（{len(rows)} runの平均、ファイル全体の%）：", "",
                  "| 形 | 全体 | " + " | ".join(STREAMS) + " |", "|---|---|" + "---|" * len(STREAMS)]
        for v in ("B0", *VARIANTS):
            if v in mean:
                lines.append(f"| {v} | {mean[v]['all']:+.2f} | "
                             + " | ".join(f"{mean[v][k]:+.2f}" for k in STREAMS) + " |")
        by_lambda = {lam: [s for r, s in zip(rs, rows) if f"lmb{lam}_" in r["run"]] for lam in LAMBDAS}
        lines += ["", "λごとの節約（全体、シーンの平均）：", "", "| λ | " + " | ".join(VARIANTS) + " |",
                  "|---|" + "---|" * len(VARIANTS)]
        for lam, group in by_lambda.items():
            if group:
                m = mean_savings(group)
                lines.append(f"| {lam} | " + " | ".join(f"{m[v]['all']:+.2f}" if v in m else "—" for v in VARIANTS)
                             + " |")
    lines.append("")
    if len(rs) == len(SCENES) * len(LAMBDAS) and all(ok):
        result = verdicts(mean_savings(rows))
        lines += ["判定（事前規則、9 runの平均）：", ""]
        lines += [f"- {h}（{CRITERIA[h]}）：{'成立' if v else '不成立'}" for h, v in result.items()]
    else:
        lines.append("- 判定：9 runが揃い、すべてB0の再現に通ってから（事前規則）")
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
