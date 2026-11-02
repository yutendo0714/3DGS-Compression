"""Extract COSA-GS's published scene-wise results from the arXiv LaTeX source.

    curl -L -o src.tar https://arxiv.org/e-print/2609.30245 && tar -xzf src.tar -C src/
    python -I scripts/data/extract_cosa_paper_tables.py src/arxiv.tex configs/reference/cosa_paper_results.json

Reads the appendix tables `tab:appendix_scene_30k_<dataset>` (15+30K, floating point)
and `tab:appendix_scene_30k_qat_<dataset>` (15+30K, QAT integer inference), and checks
that each dataset/lambda mean reproduces the dataset-average tables
`tab:appendix_results_30k` / `tab:appendix_results_30k_qat` of the same source.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

DATASETS = ("mipnerf360", "deep_blending", "tandt", "bungeenerf")
SETTINGS = {"float_30k": "30k", "qat_30k": "30k_qat"}
NUMBER = r"-?\d+(?:\.\d+)?"


def table_body(tex: str, label: str) -> str:
    position = tex.index(f"\\label{{{label}}}")
    start = tex.index("\\midrule", position)
    end = tex.index("\\bottomrule", start)
    return tex[start:end]


def scene_rows(tex: str, label: str):
    rows, current_lambda = [], None
    for line in table_body(tex, label).splitlines():
        line = line.strip()
        if not line or line.startswith("\\midrule"):
            continue
        cells = [cell.strip() for cell in line.rstrip("\\").split("&")]
        multirow = re.search(r"\\multirow\{\d+\}(?:\[\d+\])?\{\*\}\{(" + NUMBER + r")\}", cells[1])
        if multirow:
            current_lambda = multirow.group(1)
        values = [float(cell) for cell in cells[2:]]
        rows.append({"scene": cells[0], "lambda": current_lambda, "psnr": values[0],
                     "ssim": values[1], "lpips": values[2], "size_mib": values[3],
                     "encode_s": values[4], "decode_s": values[5]})
    return rows


def average_rows(tex: str, label: str):
    """Dataset-average table: one row per (dataset, lambda); dataset names as printed."""
    averages = []
    for line in table_body(tex, label).splitlines():
        cells = [cell.strip() for cell in line.strip().rstrip("\\").split("&")]
        numbers = [cell for cell in cells if re.fullmatch(NUMBER, cell)]
        if len(numbers) >= 5:
            averages.append([float(value) for value in numbers])
    return averages


def main(tex_path: str, out_path: str):
    tex = Path(tex_path).read_text()
    rows = []
    for setting, suffix in SETTINGS.items():
        for dataset in DATASETS:
            for row in scene_rows(tex, f"tab:appendix_scene_{suffix}_{dataset}"):
                rows.append({"setting": setting, "dataset": dataset, **row})

    # Cross-check: per-scene means against the dataset-average tables (PSNR, size).
    checks = []
    for setting, suffix in SETTINGS.items():
        published = average_rows(tex, f"tab:appendix_results_{suffix}")
        groups = defaultdict(list)
        for row in rows:
            if row["setting"] == setting:
                groups[(row["dataset"], row["lambda"])].append(row)
        for (dataset, lam), items in groups.items():
            psnr = sum(r["psnr"] for r in items) / len(items)
            size = sum(r["size_mib"] for r in items) / len(items)
            match = [avg for avg in published if float(lam) in avg
                     and any(abs(v - psnr) < 0.006 for v in avg) and any(abs(v - size) < 0.006 for v in avg)]
            checks.append({"setting": setting, "dataset": dataset, "lambda": lam,
                           "scenes": len(items), "mean_psnr": round(psnr, 4),
                           "mean_size_mib": round(size, 4), "matches_average_table": bool(match)})
    unmatched = [c for c in checks if not c["matches_average_table"]]
    payload = {
        "source": "COSA-GS, arXiv 2609.30245 (LaTeX e-print). Scene-wise appendix tables "
                  "tab:appendix_scene_30k_* (15+30K floating point) and tab:appendix_scene_30k_qat_* "
                  "(15+30K QAT integer inference), extracted by scripts/data/extract_cosa_paper_tables.py.",
        "rows": rows,
        "average_checks": checks,
    }
    Path(out_path).write_text(json.dumps(payload, indent=1))
    print(f"{len(rows)} rows; {len(checks) - len(unmatched)}/{len(checks)} dataset means match the average tables")
    for check in unmatched:
        print("  no match:", check)


if __name__ == "__main__":
    main(*sys.argv[1:3])
