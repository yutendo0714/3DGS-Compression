"""E057 (docs/experiments/E057_geom_context.md): the context-coded anchor coordinates on finished O3 runs
(gsclab.geom_recode reports in outputs/E057/) as the note's results block, with the verdicts:
  H57   set A (O3's 18 development runs): the mean size change of the 9 seed-1 runs <= -0.2 % and of all 18
        <= -0.2 %, every run's decode check (identical decoded values) and ledger passing;
Descriptive: set B (O3 with E052's A stage, E053's 18 runs; the A stage keeps the anchors, so its coordinates are
set A's), the same geometry stream in E056's container (both side-stream coders), DL3DV.
Size change: 100 * (new bytes / old bytes - 1) per run. The decoded values are the old run's, so every image metric is
too: BD-rate and BD-PSNR use the old PSNR with the new bytes (per scene and seed, and the dataset's average curve);
the matched-size dB of a point is -k ln(new / old), k the old curve's local slope there.

    python -m gsclab.analysis.geom_context
"""
import argparse
import json
import math

import numpy as np

from ..paths import OUTPUTS
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import point
from .rd import bd_psnr, bd_rate

NOTE = NOTES / "E057_geom_context.md"
EXP = "E057"
SCENES, LAMBDAS = ts.SCENES, ts.LAMBDAS[ts.DATASET]
THRESHOLD = -0.2
DL3DV = OUTPUTS / "E055" / "dl3dv"


def source(group: str, scene: str, lam: str, seed: int):
    name = f"orbit_lmb{lam}_rotsteps_seed{seed}"
    if group == "A":
        return OUTPUTS / ("E023" if seed == 0 else "E039") / ts.DATASET / scene / name
    return OUTPUTS / "E053" / ts.DATASET / scene / f"{name}_anneal"


def report_of(run) -> dict | None:
    path = OUTPUTS / EXP / run.relative_to(OUTPUTS) / "geom_recode.json"
    return json.loads(path.read_text()) if path.exists() else None


def jobs() -> list:
    """Every run the probe recodes, in its order: set A seed 1 (unseen), A seed 0, set B, then DL3DV (descriptive)."""
    out = [source("A", s, lam, 1) for lam in LAMBDAS for s in SCENES]
    out += [source("A", s, lam, 0) for lam in LAMBDAS for s in SCENES]
    out += [source("B", s, lam, seed) for seed in ts.SEEDS for lam in LAMBDAS for s in SCENES]
    out += sorted(p.parent for p in DL3DV.glob("*/orbit_lmb0.002_rotsteps_seed0/results.json"))
    return out


def change(report: dict) -> float:
    return 100.0 * (report["bytes"] / report["official_total"] - 1.0)


def change_with_mask(report: dict) -> float | None:
    w = report.get("with_mask")
    return None if w is None else 100.0 * (w["bytes"] / report["official_total"] - 1.0)


def ok(report: dict) -> bool:
    return all(report["decode_check"].values()) and report["other_parts_identical"] and \
        sum(v for k, v in report["ledger"].items() if k != "total") == report["ledger"]["total"] == report["bytes"]


def rows(group: str, seeds=ts.SEEDS) -> list:
    """(scene, lam, seed, run, report) for the group's runs that are done."""
    out = []
    for seed in seeds:
        for scene in SCENES:
            for lam in LAMBDAS:
                run = source(group, scene, lam, seed)
                r = report_of(run)
                if r is not None:
                    out.append((scene, lam, seed, run, r))
    return out


def verdict(group: str) -> dict | None:
    everything = rows(group)
    if len(everything) < 2 * len(SCENES) * len(LAMBDAS):
        return None
    means = {"all": float(np.mean([change(r) for *_, r in everything]))}
    if group == "A":
        means["seed 1"] = float(np.mean([change(r) for _, _, seed, _, r in everything if seed == 1]))
    checks = all(ok(r) for *_, r in everything)
    return {"means": means, "checks": checks, "holds": checks and all(v <= THRESHOLD for v in means.values())}


def curves(group: str, seed: int, scene: str) -> tuple[list, list] | None:
    """The old and the new curve of one scene and seed (rate order), or None while a run is missing."""
    old, new = [], []
    for lam in LAMBDAS:
        run = source(group, scene, lam, seed)
        p, r = point(run), report_of(run)
        if p is None or r is None:
            return None
        old.append(p)
        new.append({**p, "bytes": r["bytes"]})
    return old, new


def bd(group: str) -> dict | None:
    """BD-rate (%) and BD-PSNR (dB) per scene and seed (mean of them) and of the average curve; matched-size dB."""
    per, matched, olds, news = [], [], [], []
    for seed in ts.SEEDS:
        for scene in SCENES:
            c = curves(group, seed, scene)
            if c is None:
                return None
            old, new = c
            olds.append(old)
            news.append(new)
            x = lambda curve: [p["bytes"] for p in curve]                    # noqa: E731
            y = lambda curve: [p["PSNR"] for p in curve]                     # noqa: E731
            per.append((bd_rate(x(old), y(old), x(new), y(new)), bd_psnr(x(old), y(old), x(new), y(new))))
            matched += ts.matched_differences(new, old)
    average = lambda cs: [{k: float(np.mean([c[j][k] for c in cs])) for k in ("bytes", "PSNR")}  # noqa: E731
                          for j in range(len(LAMBDAS))]
    a_old, a_new = average(olds), average(news)
    x = lambda curve: [p["bytes"] for p in curve]                            # noqa: E731
    y = lambda curve: [p["PSNR"] for p in curve]                             # noqa: E731
    return {"bd_rate_mean": float(np.mean([p[0] for p in per])), "bd_psnr_mean": float(np.mean([p[1] for p in per])),
            "bd_rate_average_curve": bd_rate(x(a_old), y(a_old), x(a_new), y(a_new)),
            "bd_psnr_average_curve": bd_psnr(x(a_old), y(a_old), x(a_new), y(a_new)),
            "matched": ts.summarise(matched)}


def run_table(group: str) -> list[str]:
    lines = ["| シーン | λ | seed | 元のバイト | 新しいバイト | 変化 | geom：元 → 新（B） | 形 | 確認 | E056と合わせた変化 | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for scene, lam, seed, run, r in rows(group):
        link = f"[run]({r['wandb']['url']})" if "wandb" in r else ""
        geom = r["context_bytes"] + 1 if r["form"] == "context" else r["official_bytes"] + 1
        both = change_with_mask(r)
        lines.append(f"| {scene} | {lam} | {seed} | {r['official_total']:,} | {r['bytes']:,} | {change(r):+.3f}% "
                     f"| {r['official_bytes']:,} → {geom:,} | {r['form']} | {'OK' if ok(r) else '失敗'} | "
                     f"{'—' if both is None else f'{both:+.3f}%'} | {link} |")
    return lines


def lambda_means(group: str) -> str:
    parts = []
    for lam in LAMBDAS:
        values = [change(r) for _, l, _, _, r in rows(group) if l == lam]
        if values:
            parts.append(f"λ{lam} {np.mean(values):+.3f}%（{len(values)}本）")
    return "、".join(parts)


def dl3dv_lines() -> list[str]:
    reports = [(p.parent.name, report_of(p)) for p in sorted(DL3DV.glob("*/orbit_lmb0.002_rotsteps_seed0"))]
    reports = [(name, r) for name, r in reports if r is not None]
    if not reports:
        return []
    values = [change(r) for _, r in reports]
    return ["", f"記述（DL3DVの{len(reports)}シーン、O3 λ0.002）：変化の平均 {np.mean(values):+.3f}%（"
            + "、".join(f"{name[:6]} {change(r):+.3f}%" for name, r in reports) + "）。確認 "
            + ("すべてOK" if all(ok(r) for _, r in reports) else "失敗あり") + "。"]


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.geom_context` が自動生成）", ""]
    for group, title, name in (("A", "A：O3の開発用の18本", "H57"), ("B", "B（記述）：O3 ＋ Aの段（E053）の18本。座標はAと同じ", None)):
        lines += [f"#### {title}", ""] + run_table(group) + ["", f"- λごとの変化の平均：{lambda_means(group) or '—'}"]
        v = verdict(group)
        if v is None:
            lines += [f"- {name or '記述'}：18本が揃ってから{'判定する' if name else '書く'}（いま{len(rows(group))}本）。", ""]
            continue
        means = "、".join(f"{k} {m:+.3f}%" for k, m in v["means"].items())
        checks = "すべて通過" if v["checks"] else "通らないrunがある"
        if name:
            lines.append(f"- **{name}：{'成立' if v['holds'] else '不成立'}**（変化の平均：{means}。基準 ≤ {THRESHOLD}%。"
                         f"復号の確認と台帳：{checks}）")
        else:
            lines.append(f"- 変化の平均：{means}。復号の確認と台帳：{checks}（判定には使わない）")
        b = bd(group)
        if b is not None:
            m = b["matched"]
            lines.append(f"- BD-rate {b['bd_rate_mean']:+.3f}%・BD-PSNR {b['bd_psnr_mean']:+.4f} dB（シーン・seedごとの平均）、"
                         f"平均の曲線で {b['bd_rate_average_curve']:+.3f}%・{b['bd_psnr_average_curve']:+.4f} dB。"
                         f"同じサイズでのdB：{m['mean']:+.4f} ± {m['se']:.4f}（{m['positive']}/{m['n']}が正）。")
        both = [change_with_mask(r) for *_, r in rows(group) if change_with_mask(r) is not None]
        if both:
            lines.append(f"- 記述：E056のmaskの符号化と合わせた変化の平均 {np.mean(both):+.3f}%（{len(both)}本）")
        lines.append("")
    lines += dl3dv_lines()
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true", help="print the probe's runs and exit")
    args = parser.parse_args(argv)
    if args.jobs:
        for run in jobs():
            print(run.relative_to(OUTPUTS.parent))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
