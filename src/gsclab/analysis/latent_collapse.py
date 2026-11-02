"""E003 table: anchor-latent collapse in the int codec and its cost at matched PSNR.

Every E003 run is compared with the E001 float and int runs of the same scene and λ.
"Collapse" and the matched-PSNR conversion follow the pre-registered definitions in
docs/experiments/E003_qat_latent_collapse.md: collapse = the 4 latent streams carry
< 0.5% of the bitstream; matched-PSNR size = raw size ratio × exp(−k·ΔPSNR), where
k = d ln(rate)/d PSNR is the local slope of the paper's float curve for that scene.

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
            "scales": coding_scale_at(run_dir)}


def rows():
    groups = {}
    for run_dir in sorted(OUTPUTS.glob("E003/*/*/*")):
        match = re.fullmatch(r"int_lmb([0-9.]+)(_.+)?", run_dir.name)
        if match:
            groups.setdefault((run_dir.parts[-3], run_dir.parts[-2], match.group(1)), []).append(run_dir)
    for (dataset, scene, lam), e003_runs in groups.items():
        base = OUTPUTS / "E001" / dataset / scene
        runs = [(f"E001 float", base / f"float_lmb{lam}"), (f"E001 int", base / f"int_lmb{lam}")]
        runs += [(f"E003 {d.name}", d) for d in e003_runs]
        yield dataset, scene, lam, [(name, d, summary(d)) for name, d in runs]


def fmt_scale(value):
    return "—" if value is None else (f"{value:.2g}" if value < 0.01 else f"{value:.2f}")


def table() -> str:
    links = wandb_links()
    lines = ["### 集計（`python -m gsclab.analysis.latent_collapse` が自動生成）", ""]
    for dataset, scene, lam, runs in rows():
        reference = dict((name, s) for name, _, s in runs).get("E001 float")
        lines += [f"**{dataset}/{scene}、λ={lam}**", "",
                  "| run | latent B（全体比） | 崩壊 | 特徴 B | 全体 B | anchors | PSNR | ΔPSNR vs float | サイズ比 vs float（生） | 同PSNR換算 | latent coding scale 5K / 30K | W&B |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        k = float_slope(dataset, scene, reference["psnr"]) if reference else None
        for name, run_dir, s in runs:
            url = link(links.get(str(run_dir.relative_to(ROOT)), ""))
            if s is None:
                lines.append(f"| {name} | （実行中） | | | | | | | | | | {url} |")
                continue
            share = s["latent"] / s["bytes"]
            cells = [name, f"{s['latent']:,}（{100 * share:.2f}%）", "yes" if share < COLLAPSE_SHARE else "no",
                     f"{s['feat']:,}", f"{s['bytes']:,}", f"{s['anchors']:,}", f"{s['psnr']:.3f}"]
            if reference:
                dpsnr = s["psnr"] - reference["psnr"]
                raw = s["bytes"] / reference["bytes"]
                cells += [f"{dpsnr:+.3f}", f"{raw:.3f}", f"{raw * math.exp(-k * dpsnr):.3f}"]
            else:
                cells += ["", "", ""]
            cells += [" / ".join(fmt_scale(v) for v in s["scales"]), url]
            lines.append("| " + " | ".join(cells) + " |")
        if k is not None:
            lines += ["", f"同PSNR換算の傾き k = d ln(サイズ)/d PSNR = {k:.2f} /dB（論文float曲線、PCHIP、float runのPSNRで評価）", ""]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTES / "E003_qat_latent_collapse.md", table())
    print("updated E003 table")


if __name__ == "__main__":
    main()
