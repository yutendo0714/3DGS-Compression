"""E003/E004 tables: anchor-latent collapse in the int codec and its cost at matched PSNR.

Every run is compared with the E001 float run of the same scene and λ. "Collapse" and
the matched-PSNR conversion follow the pre-registered definitions in
docs/experiments/E003_qat_latent_collapse.md: collapse = the 4 latent streams carry
< 0.5% of the bitstream; matched-PSNR size = raw size ratio × exp(−k·ΔPSNR), where
k = d ln(rate)/d PSNR is the local slope of the paper's float curve for that scene.
E004 Stage 1 adds H2's observer criterion and the arm-selection rule of its note.

    python -m gsclab.analysis.latent_collapse
"""
import json
import math
import re

import numpy as np
from scipy.interpolate import PchipInterpolator

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, link, paper_values, read_results, replace_block, wandb_links

COLLAPSE_SHARE = 0.005
MIN_GEOMETRY_LEVELS = 8          # E004 H2
SELECTION_TIE = 0.02             # E004 Stage 1: within 2% → F2


def float_slope(dataset: str, scene: str, psnr: float) -> float:
    """d ln(MiB)/d PSNR of the paper's float curve for the scene, at `psnr`."""
    points = sorted((r["psnr"], math.log(r["size_mib"]))
                    for (d, s, _), r in paper_values("float_30k").items() if (d, s) == (dataset, scene))
    x, y = np.array(points).T
    return float(PchipInterpolator(x, y).derivative()(np.clip(psnr, x[0], x[-1])))


def coding_scale_at(run_dir, iterations=(5000, 30000)):
    values = {}
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "anchor_latent_coding_scale" in record:
            values[record["iteration"]] = record["anchor_latent_coding_scale"]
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
        cells = [name, f"{s['latent']:,}（{100 * share:.2f}%）", "yes" if share < COLLAPSE_SHARE else "no",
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


def e004_stage1_table() -> str:
    links = wandb_links()
    runs = [("float（E001、参照）", OUTPUTS / "E001/deep_blending/playroom/float_lmb0.004")]
    runs += [run for arm in E004_STAGE1.values() for run in arm]
    lines, s = comparison("deep_blending", "playroom", "0.004", runs, links)
    lines = ["### Stage 1 集計（`python -m gsclab.analysis.latent_collapse` が自動生成）", ""] + lines
    done = {arm: [s[label] for label, _ in members] for arm, members in E004_STAGE1.items()}
    if all(x is not None for x in done["F1"] + done["F2"]) and s["reference"]:
        reference, k = s["reference"], s["k"]
        f2_ok = all(x["latent"] / x["bytes"] >= COLLAPSE_SHARE and x["levels"] is not None
                    and x["levels"] >= MIN_GEOMETRY_LEVELS for x in done["F2"])
        mean = {arm: float(np.mean([matched_ratio(x, reference, k) for x in done[arm]])) for arm in ("F1", "F2")}
        if not f2_ok:
            chosen = "F1（H2棄却のため）"
        elif mean["F2"] - mean["F1"] <= SELECTION_TIE:
            chosen = "F2"
        else:
            chosen = "F1"
        lines += [f"- H2（F2の2 seedが崩壊せず、幾何文脈の段数 ≥ {MIN_GEOMETRY_LEVELS}）：{'支持' if f2_ok else '棄却'}",
                  f"- 同PSNR換算サイズ比（float比、2 seed平均）：F1 {mean['F1']:.3f}、F2 {mean['F2']:.3f}",
                  f"- 選択規則によるStage 2の対策：**{chosen}**", ""]
    else:
        lines += ["- 判定：F1・F2の4 runが揃ってから（事前規則）", ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTES / "E003_qat_latent_collapse.md", e003_table())
    replace_block(NOTES / "E004_collapse_free_qat.md", e004_stage1_table())
    print("updated E003 and E004 tables")


if __name__ == "__main__":
    main()
