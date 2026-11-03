"""Tables for E000 (Scaffold-GS 15K) and E001 (COSA-GS int) against the paper's values.

Rewrites the block between `<!-- results:start -->` and `<!-- results:end -->` in the
experiment notes, so the notes always reflect what is on disk.

    python -m gsclab.analysis.baselines          # update both notes
"""
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..paths import CONFIGS, OUTPUTS, REGISTRY, ROOT
from .rd import bd_psnr, bd_rate

NOTES = ROOT / "docs" / "experiments"
MIB = 2 ** 20


def wandb_links() -> dict[str, str]:
    links = {}
    if REGISTRY.exists():
        for line in REGISTRY.read_text().splitlines():
            record = json.loads(line)
            links[record["output"]] = record.get("wandb", "")
    return links


def paper_values(setting: str = "qat_30k") -> dict[tuple[str, str, float], dict]:
    """COSA-GS's scene-wise appendix values; `qat_30k` matches the integer codec (E001)."""
    rows = json.loads((CONFIGS / "reference" / "cosa_paper_results.json").read_text())["rows"]
    return {(r["dataset"], r["scene"], float(r["lambda"])): r for r in rows if r["setting"] == setting}


def read_results(path: Path) -> dict:
    (values,) = json.loads(path.read_text()).values()
    return values


COLLAPSE_SHARE = 0.005     # E003 (pre-registered): the 4 latent streams < 0.5% of the bitstream
TRANSIENT_SCALE = 0.01     # E003 seed1 addendum (descriptive): latent coding scale at 5K below this
RECOVERED_SCALE = 0.05


def latent_scales(run_dir: Path) -> dict[int, float]:
    """`anchor_latent_coding_scale` at every logged iteration."""
    scales = {}
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        if "anchor_latent_coding_scale" in record:
            scales[record["iteration"]] = record["anchor_latent_coding_scale"]
    return scales


def latent_share(run_dir: Path) -> float:
    parts = json.loads((run_dir / "ledger.json").read_text())
    return sum(v for k, v in parts.items() if k.startswith("anchor_latent_")) / parts["total"]


def collapse_state(run_dir: Path) -> str:
    """"最終" (collapsed at the end, E003's definition), "一時：…Kで回復" (collapsed by 5K,
    recovered later; the first logged iteration with scale ≥ RECOVERED_SCALE) or "なし"."""
    if latent_share(run_dir) < COLLAPSE_SHARE:
        return "最終"
    scales = latent_scales(run_dir)
    if scales.get(5000, float("inf")) >= TRANSIENT_SCALE:
        return "なし"
    recovered = min((it for it, s in scales.items() if it > 5000 and s >= RECOVERED_SCALE), default=None)
    return f"一時：{recovered / 1000:g}Kで回復" if recovered else "一時"


def link(url: str) -> str:
    return f"[run]({url})" if url else ""


def replace_block(note: Path, body: str):
    text = note.read_text()
    pattern = re.compile(r"(<!-- results:start -->\n).*?(<!-- results:end -->)", re.S)
    if not pattern.search(text):
        text = text.rstrip() + "\n\n<!-- results:start -->\n<!-- results:end -->\n"
    note.write_text(pattern.sub(lambda m: m.group(1) + body + m.group(2), text))


def e000_table() -> str:
    links = wandb_links()
    lines = ["| dataset | scene | test PSNR | SSIM | LPIPS | anchors | 学習秒 | W&B |",
             "|---|---|---|---|---|---|---|---|"]
    for path in sorted(OUTPUTS.glob("scaffold15k/*/*/results.json")):
        dataset, scene = path.parts[-3], path.parts[-2]
        r = read_results(path)
        url = links.get(str(path.parent.relative_to(ROOT)), "")
        lines.append(f"| {dataset} | {scene} | {r['PSNR']:.3f} | {r['SSIM']:.4f} | {r['LPIPS']:.4f} | "
                     f"{r['anchors']:,} | {r['train_seconds']:.0f} | {link(url)} |")
    return "\n".join(lines) + "\n"


def e001_rows():
    rows = []
    for path in sorted(OUTPUTS.glob("E001/*/*/int_lmb*/results.json")):
        dataset, scene, variant = path.parts[-4], path.parts[-3], path.parts[-2]
        lam = float(variant.removeprefix("int_lmb"))
        rows.append((dataset, scene, lam, path.parent, read_results(path)))
    return rows


def e001_table() -> str:
    links, paper = wandb_links(), paper_values()
    rows = e001_rows()
    out = ["### 各run（本環境 int版 vs 論文 15+30K QAT表）", "",
           "latent崩壊：最終＝latent 4本が全体の0.5%未満（E003の定義）、一時＝5K時点のlatent coding scale < 0.01で、"
           "後に回復（scale ≥ 0.05になった最初の記録iter）。定義は[E003](E003_qat_latent_collapse.md)の追記。", "",
           "| dataset | scene | λ | PSNR | SSIM | LPIPS | MiB | 論文PSNR | 論文MiB | ΔPSNR | Δサイズ | latent（全体比、崩壊） | 学習秒 | W&B |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    curves = defaultdict(lambda: {"ours": [], "paper": []})
    for dataset, scene, lam, run_dir, r in rows:
        mib = r["actual_total_bytes"] / MIB
        ref = paper.get((dataset, scene, lam))
        url = links.get(str(run_dir.relative_to(ROOT)), "")
        if ref:
            curves[(dataset, scene)]["ours"].append((mib, r["PSNR"]))
            curves[(dataset, scene)]["paper"].append((ref["size_mib"], ref["psnr"]))
            delta = f"{r['PSNR'] - ref['psnr']:+.3f} | {100 * (mib / ref['size_mib'] - 1):+.1f}%"
            reference = f"{ref['psnr']:.3f} | {ref['size_mib']:.3f}"
        else:
            delta, reference = " | ", " | "
        latent = (f"{100 * latent_share(run_dir):.2f}%、{collapse_state(run_dir)}"
                  if (run_dir / "ledger.json").exists() else "")
        out.append(f"| {dataset} | {scene} | {lam:g} | {r['PSNR']:.3f} | {r['SSIM']:.4f} | "
                   f"{r['LPIPS']:.4f} | {mib:.3f} | {reference} | {delta} | {latent} | "
                   f"{r.get('train_seconds', float('nan')):.0f} | {link(url)} |")

    out += ["", "### シーン別BD（論文QAT値を基準、PCHIP、2点以上の共通区間）", "",
            "| dataset | scene | 点数 | BD-rate | BD-PSNR |", "|---|---|---|---|---|"]
    for (dataset, scene), curve in sorted(curves.items()):
        if len(curve["ours"]) < 2:
            continue
        (r1, p1), (r2, p2) = zip(*curve["paper"]), zip(*curve["ours"])
        rate = bd_rate(r1, p1, r2, p2)
        psnr = bd_psnr(r1, p1, r2, p2)
        fmt = lambda v, unit: "—" if v is None else f"{v:+.2f}{unit}"
        out.append(f"| {dataset} | {scene} | {len(curve['ours'])} | {fmt(rate, '%')} | {fmt(psnr, ' dB')} |")

    out += ["", "### データセット平均（全シーンが揃ったλのみ）", "",
            "| dataset | λ | シーン数 | PSNR | MiB | 論文PSNR | 論文MiB |", "|---|---|---|---|---|---|---|"]
    scenes_per_dataset = defaultdict(set)
    for (dataset, scene, _), _ in paper.items():
        scenes_per_dataset[dataset].add(scene)
    by_point = defaultdict(list)
    for dataset, scene, lam, _, r in rows:
        by_point[(dataset, lam)].append((scene, r))
    for (dataset, lam), items in sorted(by_point.items()):
        if {s for s, _ in items} != scenes_per_dataset[dataset]:
            continue
        refs = [paper[(dataset, s, lam)] for s, _ in items]
        out.append(f"| {dataset} | {lam:g} | {len(items)} | "
                   f"{np.mean([r['PSNR'] for _, r in items]):.3f} | "
                   f"{np.mean([r['actual_total_bytes'] / MIB for _, r in items]):.3f} | "
                   f"{np.mean([x['psnr'] for x in refs]):.3f} | {np.mean([x['size_mib'] for x in refs]):.3f} |")

    # Bitstream composition from each run's exact ledger (paper groups: model+metadata,
    # coordinates, latents, features+offsets, the rest).
    groups = {
        "座標": ("geom",),
        "latent": ("anchor_latent",),
        "特徴": ("feat",),
        "offset": ("offset",),
        "mask": ("offset_mask", "offset_mask_cdf"),
        "位置スケール": ("position_scaling",),
        "Gauss.スケール": ("gaussian_scaling",),
        "モデル+メタ": ("header", "entropy_model", "render_mlp", "coding_scales", "stream_framing"),
    }
    out += ["", "### bitstream構成（ledger、全体に対する%）", "",
            "| dataset | scene | λ | " + " | ".join(groups) + " | 特徴+offset |",
            "|---|---|---|" + "---|" * (len(groups) + 1)]
    for dataset, scene, lam, run_dir, _ in rows:
        ledger_path = run_dir / "ledger.json"
        if not ledger_path.exists():
            continue
        parts = json.loads(ledger_path.read_text())
        share = {name: 100 * sum(parts[k] for k in keys) / parts["total"] for name, keys in groups.items()}
        out.append(f"| {dataset} | {scene} | {lam:g} | " + " | ".join(f"{v:.1f}" for v in share.values())
                   + f" | {share['特徴'] + share['offset']:.1f} |")
    return "\n".join(out) + "\n"


def main():
    replace_block(NOTES / "E000_scaffold15k.md", e000_table())
    replace_block(NOTES / "E001_cosa_int_baseline.md", e001_table())
    print("updated E000/E001 result tables")


if __name__ == "__main__":
    main()
