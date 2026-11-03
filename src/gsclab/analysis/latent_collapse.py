"""E003/E004 tables: anchor-latent collapse in the int codec and its cost at matched PSNR.

Every run is compared with the E001 float run of the same scene and λ. "Collapse" and
the matched-PSNR conversion follow the pre-registered definitions in
docs/experiments/E003_qat_latent_collapse.md: collapse = the 4 latent streams carry
< 0.5% of the bitstream; matched-PSNR size = raw size ratio × exp(−k·ΔPSNR), where
k = d ln(rate)/d PSNR is the local slope of the paper's float curve for that scene.
E004 Stage 1 adds H2's observer criterion and the arm-selection rule of its note; Stage 2
compares the chosen arm's deep_blending curves with the official int ones (BD-rate, H3).

    python -m gsclab.analysis.latent_collapse
"""
import json
import math
import re

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..paths import OUTPUTS, ROOT
from .baselines import (COLLAPSE_SHARE, MIB, NOTES, collapse_state, latent_scales, link, paper_values,
                        read_results, replace_block, wandb_links)
from .rd import bd_rate

MIN_GEOMETRY_LEVELS = 8          # E004 H2
SELECTION_TIE = 0.02             # E004 Stage 1: within 2% → F2


def float_slope(dataset: str, scene: str, value: float, metric: str = "psnr") -> float:
    """d ln(MiB)/d metric of the paper's float curve for the scene, at `value` (negative for LPIPS)."""
    points = sorted((r[metric], math.log(r["size_mib"]))
                    for (d, s, _), r in paper_values("float_30k").items() if (d, s) == (dataset, scene))
    x, y = np.array(points).T
    return float(PchipInterpolator(x, y).derivative()(np.clip(value, x[0], x[-1])))


def coding_scale_at(run_dir, iterations=(5000, 30000)):
    values = latent_scales(run_dir)
    last = max(values) if values else None
    return [values.get(it, values.get(last) if it == 30000 else None) for it in iterations]


def summary(run_dir) -> dict | None:
    if not (run_dir / "ledger.json").exists():
        return None
    ledger = json.loads((run_dir / "ledger.json").read_text())
    results = read_results(run_dir / "results.json")
    latent = sum(v for k, v in ledger.items() if k.startswith("anchor_latent_"))
    return {"dir": run_dir, "psnr": results["PSNR"], "bytes": results["actual_total_bytes"],
            "latent": latent, "feat": ledger["feat"], "anchors": results["anchors"],
            "scales": coding_scale_at(run_dir), "levels": geometry_levels(run_dir)}


def per_view_psnr(run_dir) -> dict[str, float]:
    (views,) = json.loads((run_dir / "per_view.json").read_text()).values()
    return {view: metrics["PSNR"] for view, metrics in views.items()}


def paired_dpsnr(run_dir, reference_dir) -> tuple[float, float]:
    """Mean and standard error of the per-view PSNR difference (run − reference)."""
    a, b = per_view_psnr(run_dir), per_view_psnr(reference_dir)
    d = np.array([a[v] - b[v] for v in sorted(b)])
    return float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))


def geometry_levels(run_dir, after: int = 1000) -> float | None:
    """Fewest int8 levels left to the geometry context (max of the context-only input over the
    input step) at the stage-1 latent-entropy and fusion inputs, over logged iterations ≥ after."""
    path = run_dir / "observers.jsonl"
    if not path.exists():
        return None
    levels = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        if record["iteration"] < after:
            continue
        ranges = record["activation"]
        geometry = ranges["anchor_latent_entropy.0.0"][1]
        levels += [geometry / ranges[name][2] for name in ("anchor_latent_entropy.1.0", "anchor_latent_fusion.0")]
    return min(levels) if levels else None


def matched_ratio(s: dict, reference: dict, k: float) -> float:
    return s["bytes"] / reference["bytes"] * math.exp(-k * (s["psnr"] - reference["psnr"]))


def e003_groups():
    groups = {}
    for run_dir in sorted(OUTPUTS.glob("E003/*/*/*")):
        match = re.fullmatch(r"int_lmb([0-9.]+)(_.+)?", run_dir.name)
        if match:
            groups.setdefault((run_dir.parts[-3], run_dir.parts[-2], match.group(1)), []).append(run_dir)
    for (dataset, scene, lam), e003_runs in groups.items():
        base = OUTPUTS / "E001" / dataset / scene
        runs = [("E001 float", base / f"float_lmb{lam}"), ("E001 int", base / f"int_lmb{lam}")]
        runs += [(f"E003 {d.name}", d) for d in e003_runs]
        yield dataset, scene, lam, runs


def fmt_scale(value):
    return "—" if value is None else (f"{value:.2g}" if value < 0.01 else f"{value:.2f}")


def comparison(dataset, scene, lam, runs, links) -> tuple[list[str], dict]:
    """Markdown table of `runs` [(label, dir)] against the E001 float run; also the summaries."""
    float_dir = OUTPUTS / "E001" / dataset / scene / f"float_lmb{lam}"
    reference = summary(float_dir)
    k = float_slope(dataset, scene, reference["psnr"]) if reference else None
    lines = [f"**{dataset}/{scene}、λ={lam}**", "",
             "| run | latent B（全体比） | 崩壊 | 特徴 B | 全体 B | anchors | PSNR | ΔPSNR vs float（29視点の対応差 ± SE） | サイズ比 vs float（生） | 同PSNR換算 | latent coding scale 5K / 30K | 幾何文脈の最少段数（1K以降） | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    summaries = {}
    for name, run_dir in runs:
        s = summaries[name] = summary(run_dir)
        url = link(links.get(str(run_dir.relative_to(ROOT)), ""))
        if s is None:
            lines.append(f"| {name} | （未完了） | | | | | | | | | | | {url} |")
            continue
        share = s["latent"] / s["bytes"]
        state = collapse_state(run_dir)
        cells = [name, f"{s['latent']:,}（{100 * share:.2f}%）",
                 "yes" if share < COLLAPSE_SHARE else ("no" if state == "なし" else f"no（{state}）"),
                 f"{s['feat']:,}", f"{s['bytes']:,}", f"{s['anchors']:,}", f"{s['psnr']:.3f}"]
        if reference and run_dir != float_dir:
            mean, se = paired_dpsnr(run_dir, float_dir)
            cells += [f"{mean:+.3f} ± {se:.3f}", f"{s['bytes'] / reference['bytes']:.3f}",
                      f"{matched_ratio(s, reference, k):.3f}"]
        else:
            cells += ["—", "1.000" if reference else "", "1.000" if reference else ""]
        levels = "—" if s["levels"] is None else f"{s['levels']:.1f}"
        cells += [" / ".join(fmt_scale(v) for v in s["scales"]), levels, url]
        lines.append("| " + " | ".join(cells) + " |")
    if k is not None:
        lines += ["", f"同PSNR換算の傾き k = d ln(サイズ)/d PSNR = {k:.2f} /dB（論文float曲線、PCHIP、float runのPSNRで評価）", ""]
    return lines, {"reference": reference, "k": k, **summaries}


def e003_table() -> str:
    links = wandb_links()
    lines = ["### 集計（`python -m gsclab.analysis.latent_collapse` が自動生成）", ""]
    for dataset, scene, lam, runs in e003_groups():
        lines += comparison(dataset, scene, lam, runs, links)[0]
    return "\n".join(lines) + "\n"


E004_STAGE1 = {  # arm -> [(label, run dir)], seeds 0 and 1
    "公式int": [("公式int seed 0（E001）", OUTPUTS / "E001/deep_blending/playroom/int_lmb0.004"),
               ("公式int seed 1（E003）", OUTPUTS / "E003/deep_blending/playroom/int_lmb0.004_seed1")],
    "F1": [("F1 seed 0（E003 qat5k）", OUTPUTS / "E003/deep_blending/playroom/int_lmb0.004_qat5k"),
           ("F1 seed 1", OUTPUTS / "E004/deep_blending/playroom/int_lmb0.004_qat5k_seed1")],
    "F2": [("F2 seed 0", OUTPUTS / "E004/deep_blending/playroom/xint_lmb0.004_round_seed0"),
           ("F2 seed 1", OUTPUTS / "E004/deep_blending/playroom/xint_lmb0.004_round_seed1")],
}


def stage1_selection(s: dict) -> dict | None:
    """E004 Stage 1: H2 and the arm for Stage 2 (None until the four F1/F2 runs exist)."""
    done = {arm: [s[label] for label, _ in members] for arm, members in E004_STAGE1.items()}
    if not (all(x is not None for x in done["F1"] + done["F2"]) and s["reference"]):
        return None
    reference, k = s["reference"], s["k"]
    f2_ok = all(x["latent"] / x["bytes"] >= COLLAPSE_SHARE and x["levels"] is not None
                and x["levels"] >= MIN_GEOMETRY_LEVELS for x in done["F2"])
    mean = {arm: float(np.mean([matched_ratio(x, reference, k) for x in done[arm]])) for arm in ("F1", "F2")}
    arm = "F2" if f2_ok and mean["F2"] - mean["F1"] <= SELECTION_TIE else "F1"
    return {"h2": f2_ok, "mean": mean, "arm": arm}


def stage1() -> tuple[list[str], dict | None]:
    runs = [("float（E001、参照）", OUTPUTS / "E001/deep_blending/playroom/float_lmb0.004")]
    runs += [run for arm in E004_STAGE1.values() for run in arm]
    lines, s = comparison("deep_blending", "playroom", "0.004", runs, wandb_links())
    lines = ["### Stage 1 集計（`python -m gsclab.analysis.latent_collapse` が自動生成）", ""] + lines
    selection = stage1_selection(s)
    if selection:
        mean = selection["mean"]
        reason = "（H2棄却のため）" if not selection["h2"] else ""
        lines += [f"- H2（F2の2 seedが崩壊せず、幾何文脈の段数 ≥ {MIN_GEOMETRY_LEVELS}）：{'支持' if selection['h2'] else '棄却'}",
                  f"- 同PSNR換算サイズ比（float比、2 seed平均）：F1 {mean['F1']:.3f}、F2 {mean['F2']:.3f}",
                  f"- 選択規則によるStage 2の対策：**{selection['arm']}{reason}**", ""]
    else:
        lines += ["- 判定：F1・F2の4 runが揃ってから（事前規則）", ""]
    return lines, selection


STAGE2_LAMBDAS = ("0.001", "0.002", "0.004", "0.008", "0.016")
H3_GO, H3_WORSE, ROBUST_SAVING, ROBUST_RATIO, ROBUST_DPSNR = -5.0, 2.0, 0.95, 1.02, -0.05


def stage2_points(arm: str, scene: str) -> dict[str, tuple]:
    """{λ: (official int run, arm run)}; Stage 1's seed-0 run is the arm's playroom λ=0.004 point."""
    base = OUTPUTS / "E004" / "deep_blending" / scene
    mine = {lam: base / (f"xint_lmb{lam}_round_seed0" if arm == "F2" else f"int_lmb{lam}_qat5k")
            for lam in STAGE2_LAMBDAS}
    if arm == "F1" and scene == "playroom":
        mine["0.004"] = OUTPUTS / "E003/deep_blending/playroom/int_lmb0.004_qat5k"
    return {lam: (OUTPUTS / "E001" / "deep_blending" / scene / f"int_lmb{lam}", mine[lam]) for lam in STAGE2_LAMBDAS}


def stage2(arm: str) -> list[str]:
    links = wandb_links()
    lines = [f"### Stage 2 集計（対策 {arm} vs 公式int、deep_blending）", "",
             "| scene | λ | 公式int PSNR / B（latent、崩壊） | 対策 PSNR / B（latent、崩壊） | サイズ比（対策/公式） "
             "| ΔPSNR（対応差 ± SE） | W&B（公式 / 対策） |", "|---|---|---|---|---|---|---|"]
    curves, points = {}, []
    for scene in ("playroom", "drjohnson"):
        curves[scene] = {"official": [], "arm": []}
        for lam, (official, mine) in stage2_points(arm, scene).items():
            a, b = summary(official) if official.exists() else None, summary(mine) if mine.exists() else None
            cell = lambda s, d: ("（未完了）" if s is None else
                                 f"{s['psnr']:.3f} / {s['bytes']:,}（{100 * s['latent'] / s['bytes']:.2f}%、{collapse_state(d)}）")
            url = lambda d: link(links.get(str(d.relative_to(ROOT)), ""))
            row = [scene, lam, cell(a, official), cell(b, mine)]
            if a and b:
                mean, se = paired_dpsnr(mine, official)
                ratio = b["bytes"] / a["bytes"]
                row += [f"{ratio:.3f}", f"{mean:+.3f} ± {se:.3f}"]
                points.append({"final_collapse": a["latent"] / a["bytes"] < COLLAPSE_SHARE, "ratio": ratio, "dpsnr": mean})
            else:
                row += ["", ""]
            lines.append("| " + " | ".join(row + [f"{url(official)} / {url(mine)}"]) + " |")
            for key, s in (("official", a), ("arm", b)):
                if s:
                    curves[scene][key].append((s["bytes"] / MIB, s["psnr"]))
    lines += ["", "| scene | 点数（公式 / 対策） | BD-rate 対策 vs 公式int | BD-rate 対策 vs 論文float（参考） "
              "| BD-rate 公式int vs 論文float（参考） |", "|---|---|---|---|---|"]
    bd = {}
    for scene, c in curves.items():
        paper = sorted((r["size_mib"], r["psnr"]) for (d, s, _), r in paper_values("float_30k").items()
                       if (d, s) == ("deep_blending", scene))
        value = lambda ref, test: (bd_rate(*zip(*ref), *zip(*test)) if len(ref) >= 2 and len(test) >= 2 else None)
        bd[scene] = value(c["official"], c["arm"])
        fmt = lambda v: "—" if v is None else f"{v:+.2f}%"
        lines.append(f"| {scene} | {len(c['official'])} / {len(c['arm'])} | {fmt(bd[scene])} "
                     f"| {fmt(value(paper, c['arm']))} | {fmt(value(paper, c['official']))} |")
    complete = all(len(c["official"]) == len(c["arm"]) == len(STAGE2_LAMBDAS) for c in curves.values())
    if not complete or any(v is None for v in bd.values()):
        return lines + ["", "- H3の判定：両シーンの5点が揃ってから（事前規則）", ""]
    mean_bd = float(np.mean(list(bd.values())))
    collapsed = [p for p in points if p["final_collapse"]]
    healthy = [p for p in points if not p["final_collapse"]]
    # with no finally-collapsed official point the robustification outcome does not apply (E004 note)
    robust = (bool(collapsed) and all(p["ratio"] <= ROBUST_SAVING and p["dpsnr"] >= ROBUST_DPSNR for p in collapsed)
              and all(p["ratio"] <= ROBUST_RATIO and p["dpsnr"] >= ROBUST_DPSNR for p in healthy))
    lines += ["", f"- 2シーン平均のBD-rate（対策 vs 公式int）：{mean_bd:+.2f}%"]
    if mean_bd <= H3_GO:
        lines.append("- H3（事前規則）：**一般的な改善**（平均 ≤ −5%）")
    elif robust:
        lines.append("- H3（事前規則）：**崩壊時だけ効く頑健化**（一般的な改善とは主張しない）")
    else:
        lines.append("- H3（事前規則）：一般的な改善・頑健化のどちらの条件も満たさない")
    worse = [scene for scene, v in bd.items() if v > H3_WORSE]
    if worse:
        lines.append(f"- BD-rate > +{H3_WORSE:g}% のシーン：{', '.join(worse)}（悪化あり、原因を調べる）")
    lines.append(f"- 公式int版の最終崩壊：{len(collapsed)}/{len(points)}点")
    return lines + [""]


def e004_table() -> str:
    lines, selection = stage1()
    lines += stage2(selection["arm"]) if selection else ["### Stage 2", "", "- Stage 1の選択待ち", ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTES / "E003_qat_latent_collapse.md", e003_table())
    replace_block(NOTES / "E004_collapse_free_qat.md", e004_table())
    print("updated E003 and E004 tables")


if __name__ == "__main__":
    main()
