"""E042 (docs/experiments/E042_shared_render_film.md): stage B's descriptions that shared_render_film's block leaves
out, as markdown on stdout, never used for the verdict (H42 is shared_render_film's: PSNR BD-rate <= +1% on the
three-scene mean curve). Written 2026-12-13, after 7 of the 9 SBF runs and before H42; the definitions below are fixed
here. They serve the note's failure branch (where the loss comes from: image quality or bits).

  bd       BD-rate (PSNR / SSIM / LPIPS, % at equal quality) and BD-PSNR (dB at equal size, rd.bd_psnr) of SBF against
           O0 and against O3 (E023, the note's descriptive comparison), on the three-scene mean curve and per scene;
           O3 against O0 beside them for scale.
  matched  per run, against O0 at the same lambda: d = dPSNR - k ln(bytes_SBF / bytes_O0), k O0's local slope there
           (two_seeds.slopes, dB per unit of ln bytes). d splits into a quality part (dPSNR) and a bits part
           (-k ln ratio). Beside it, the rate difference at matched PSNR, exp(ln ratio - dPSNR / k) - 1. Summaries of
           d (mean, SE, positives, the smallest drop-one mean, median), overall and per lambda.
  source   the byte difference at the same lambda per ledger stream (bitstream.components). Offsets and features are
           further split into a count part (n_SBF - n_O0) b_O0 (more units kept, at O0's bytes per unit) and a
           per-unit part n_SBF (b_SBF - b_O0); n from offset_mask_pruning.json (active_offset_count, anchor_count),
           b = the stream's bytes / n. The parts sum to the run's byte difference (asserted).
Only finished runs (results.json present) are read.

    python -m gsclab.analysis.shared_render_film_desc
"""
import json
import math
import statistics

import numpy as np

from ..bitstream import components
from .heldout import LAMBDAS, fmt
from .orbit_training import METRICS, metric_bd, point
from .rd import bd_psnr
from .shared_render_film import DATASET, SCENES, stage_b_dir
from .two_seeds import slopes, summarise

LAMS = LAMBDAS[DATASET]
ARMS = ("O0", "O3", "SBF")
SPLIT = {"offset": "active_offset_count", "feat": "anchor_count"}
SHOWN = ("offset_mask", "anchor_latent", "geom", "gaussian_scaling", "position_scaling", "render_mlp")


def curves() -> dict:
    """{(arm, scene): [point per lambda, or None]} (stage_b_dir gives E023's runs for O0 and O3)."""
    return {(arm, s): [point(stage_b_dir(s, arm, lam)) for lam in LAMS] for arm in ARMS for s in SCENES}


def mean_curve(c: dict, arm: str, scenes) -> list | None:
    """The scenes' mean curve, as shared_render_film averages it; None until every point exists."""
    if any(p is None for s in scenes for p in c[(arm, s)]):
        return None
    return [{k: float(np.mean([c[(arm, s)][j][k] for s in scenes])) for k in ("bytes", *METRICS)}
            for j in range(len(LAMS))]


def bd(c: dict, test: str, ref: str, scenes) -> tuple[dict, float | None] | None:
    t, r = mean_curve(c, test, scenes), mean_curve(c, ref, scenes)
    if t is None or r is None:
        return None
    p = bd_psnr([q["bytes"] for q in r], [q["PSNR"] for q in r], [q["bytes"] for q in t], [q["PSNR"] for q in t])
    return {m: metric_bd(r, t, m) for m in METRICS}, p


def matched(c: dict) -> list[dict]:
    """One row per finished SBF run whose scene has O0's whole curve."""
    rows = []
    for s in SCENES:
        ref, test = c[("O0", s)], c[("SBF", s)]
        if any(p is None for p in ref):
            continue
        k = slopes(ref)
        for j, lam in enumerate(LAMS):
            t, r = test[j], ref[j]
            if t is None:
                continue
            ln = math.log(t["bytes"] / r["bytes"])
            dp = t["PSNR"] - r["PSNR"]
            rows.append({"scene": s, "lam": lam, "dpsnr": dp, "size": 100 * (t["bytes"] / r["bytes"] - 1), "k": k[j],
                         "bits": -k[j] * ln, "d": dp - k[j] * ln, "rate": 100 * (math.exp(ln - dp / k[j]) - 1)})
    return rows


def split(scene: str, lam: str) -> tuple[dict, dict]:
    """({part: SBF - O0 bytes}, {arm: {stream: bytes per unit}}) at one point. Parts: (stream, "count") and
    (stream, "unit") for offsets and features, every other ledger stream as it is."""
    runs = {arm: stage_b_dir(scene, arm, lam) for arm in ("SBF", "O0")}
    led = {arm: components(json.loads((d / "ledger.json").read_text())) for arm, d in runs.items()}
    mask = {arm: json.loads((d / "offset_mask_pruning.json").read_text()) for arm, d in runs.items()}
    unit = {arm: {st: led[arm][st] / mask[arm][key] for st, key in SPLIT.items()} for arm in runs}
    parts = {}
    for st, key in SPLIT.items():
        count = (mask["SBF"][key] - mask["O0"][key]) * unit["O0"][st]
        parts[(st, "count")] = count
        parts[(st, "unit")] = mask["SBF"][key] * (unit["SBF"][st] - unit["O0"][st])
    for st in sorted(set(led["SBF"]) | set(led["O0"])):
        if st not in SPLIT:
            parts[st] = led["SBF"].get(st, 0) - led["O0"].get(st, 0)
    total = sum(led["SBF"].values()) - sum(led["O0"].values())
    assert abs(sum(parts.values()) - total) < 1e-6 * max(1.0, abs(total)), (scene, lam, sum(parts.values()), total)
    return parts, unit


def _kb(v: float) -> str:
    return f"{v / 1e3:+.1f}"


def markdown() -> str:
    c = curves()
    done = sum(p is not None for s in SCENES for p in c[("SBF", s)])
    lines = [f"E042の段階Bの記述（`python -m gsclab.analysis.shared_render_film_desc`。判定に使わない。SBF {done}/9 run）：", "",
             "BD（BD-rateは同じ画質でのサイズの差、BD-PSNRは同じサイズでのPSNRの差）：", "",
             "| 比べ | 範囲 | PSNR | SSIM | LPIPS | BD-PSNR（dB） |", "|---|---|---|---|---|---|"]
    for test, ref in (("SBF", "O0"), ("SBF", "O3"), ("O3", "O0")):
        for label, scenes in (("3シーンの平均曲線", SCENES), *((s, (s,)) for s in SCENES)):
            r = bd(c, test, ref, scenes)
            if r is None:
                lines.append(f"| {test} vs {ref} | {label} | — | — | — | — |")
                continue
            rates, p = r
            lines.append(f"| {test} vs {ref} | {label} | " + " | ".join(fmt(rates[m]) for m in METRICS)
                         + f" | {'—' if p is None else f'{p:+.3f}'} |")

    rows = matched(c)
    lines += ["", "同じλでのO0との比べ（kはO0の曲線の局所の傾き、dB / ln(サイズ)。d = ΔPSNR − k ln(サイズ比) = 画質の分 ＋ "
              "ビットの分。同じPSNRでのレートは、O0と同じPSNRにするのに要るサイズの、O0に対する差）：", "",
              "| シーン | λ | ΔPSNR（画質の分、dB） | サイズ | k | ビットの分（dB） | d（dB） | 同じPSNRでのレート |",
              "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['scene']} | {r['lam']} | {r['dpsnr']:+.3f} | {r['size']:+.2f}% | {r['k']:.3f} | "
                     f"{r['bits']:+.3f} | {r['d']:+.3f} | {r['rate']:+.1f}% |")
    lines.append("")
    for label, sel in (("全体", rows), *((f"λ{lam}", [r for r in rows if r["lam"] == lam]) for lam in LAMS)):
        if len(sel) < 2:
            lines.append(f"- {label}：{len(sel)} run")
            continue
        sm = summarise([r["d"] for r in sel])
        rate = [r["rate"] for r in sel]
        lines.append(f"- {label}（{sm['n']} run）：dの平均 {sm['mean']:+.3f} dB（SE {sm['se']:.3f}）、正は{sm['positive']}/"
                     f"{sm['n']}、1つ抜いた平均の最小 {sm['drop_one_min']:+.3f}、中央値 "
                     f"{statistics.median(r['d'] for r in sel):+.3f}。画質の分の平均 "
                     f"{statistics.mean(r['dpsnr'] for r in sel):+.3f}、ビットの分の平均 "
                     f"{statistics.mean(r['bits'] for r in sel):+.3f}。同じPSNRでのレートは平均 "
                     f"{statistics.mean(rate):+.1f}%（{min(rate):+.1f}〜{max(rate):+.1f}%）")

    lines += ["", "同じλでのバイトの差（SBF − O0、KB = 1,000 B）。offsetと特徴は、数の分（(n_SBF − n_O0) × O0の1つあたり）と、"
              "1つあたりの分（n_SBF × 1つあたりの差）に分ける。nは、maskの確定のあとのactiveなoffsetの数と、anchorの数：", "",
              "| シーン | λ | ΔPSNR | 全体 | offset：数 / 1つあたり | 特徴：数 / 1つあたり | " + " | ".join(SHOWN)
              + " | その他 | B/offset・B/anchor（SBF / O0） |", "|" + "---|" * (len(SHOWN) + 8)]
    total, o0_bytes, runs = {}, 0.0, 0
    for s in SCENES:
        for j, lam in enumerate(LAMS):
            sbf, o0 = c[("SBF", s)][j], c[("O0", s)][j]
            if sbf is None or o0 is None:
                continue
            parts, unit = split(s, lam)
            whole = sum(parts.values())
            rest = whole - sum(parts[(st, h)] for st in SPLIT for h in ("count", "unit")) - sum(parts.get(st, 0)
                                                                                               for st in SHOWN)
            for key, v in parts.items():
                total[key] = total.get(key, 0.0) + v
            o0_bytes += o0["bytes"]
            runs += 1
            lines.append(f"| {s} | {lam} | {sbf['PSNR'] - o0['PSNR']:+.3f} | {_kb(whole)}（{100 * whole / o0['bytes']:+.1f}%） | "
                         + " | ".join(f"{_kb(parts[(st, 'count')])} / {_kb(parts[(st, 'unit')])}" for st in SPLIT) + " | "
                         + " | ".join(_kb(parts.get(st, 0)) for st in SHOWN) + f" | {_kb(rest)} | "
                         + f"{unit['SBF']['offset']:.2f} / {unit['O0']['offset']:.2f}・"
                         + f"{unit['SBF']['feat']:.2f} / {unit['O0']['feat']:.2f} |")
    if total:
        whole = sum(total.values())
        rest = whole - sum(total[(st, h)] for st in SPLIT for h in ("count", "unit")) - sum(total.get(st, 0)
                                                                                           for st in SHOWN)
        lines.append(f"| 和（{runs} run） | | | {_kb(whole)}（{100 * whole / o0_bytes:+.1f}%） | "
                     + " | ".join(f"{_kb(total[(st, 'count')])} / {_kb(total[(st, 'unit')])}" for st in SPLIT) + " | "
                     + " | ".join(_kb(total.get(st, 0)) for st in SHOWN) + f" | {_kb(rest)} | |")
    return "\n".join(lines) + "\n"


def main() -> int:
    print(markdown(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
