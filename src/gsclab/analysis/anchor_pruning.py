"""E067's exploration (docs/experiments/E067_anchor_pruning.md): gsclab.probes.anchor_pruning on E053's O3 + A seed 0
(9 runs) as the note's results block, with the rule fixed before the exploration: among the exact checks (0.5, 1, 2,
4% of the anchors left out), the fractions whose mean net gain per lambda (3 runs each) is >= 0 in every lambda; of
those, the largest 9-run mean; the confirmatory run only if it is >= +0.004 dB.

    python -m gsclab.analysis.anchor_pruning
    python -m gsclab.analysis.anchor_pruning --jobs     # the runs without a report, in the probe's order
"""
import argparse
import json

import numpy as np

from ..paths import OUTPUTS
from ..probes.anchor_pruning import output_path
from . import anneal_all as aa
from . import two_seeds as ts
from .baselines import NOTES, replace_block

NOTE = NOTES / "E067_anchor_pruning.md"
EXACT = ("0.5", "1.0", "2.0", "4.0")
THRESHOLD = 0.004
SCENES = ts.SCENES


def runs():
    for lam in aa.QUEUE_LAMBDAS:
        for scene in SCENES:
            yield lam, scene, aa.annealed("O3", scene, lam, 0)


def report_of(run) -> dict | None:
    path = output_path(run)
    return json.loads(path.read_text()) if path.exists() else None


def block() -> str:
    reports = {(lam, scene): report_of(run) for lam, scene, run in runs()}
    done = {k: r for k, r in reports.items() if r is not None}
    lines = ["### 探りの集計（`python -m gsclab.analysis.anchor_pruning` が自動生成。記述）", "", f"runの数：{len(done)}/9", "",
             "| シーン | λ | anchor | 外すと良くなる予測 | 予測：0.5% / 1% / 2% / 4% / 8%の正味（dB） | "
             "実際：0.5% / 1% / 2% / 4%の正味（dB） | 実際の4%：サイズ / PSNR | 元の容器の再現 |",
             "|---|---|---|---|---|---|---|---|"]
    for (lam, scene), r in done.items():
        pred = " / ".join(f"{v['net']:+.4f}" for v in r["predicted"].values())
        ex = r.get("exact", {})
        real = " / ".join(f"{ex[p]['net']:+.4f}" if p in ex else "—" for p in EXACT)
        four = (f"{100 * (ex['4.0']['size_ratio'] - 1):+.2f}% / {ex['4.0']['d_psnr_test']:+.4f} dB" if "4.0" in ex else "—")
        same = "○" if ex.get("reference", {}).get("reproduces_scene_bin") else "×"
        lines.append(f"| {scene} | {lam} | {r['anchors']:,} | {r['removal_improves']:,} | {pred} | {real} | {four} | {same} |")
    if len(done) < 9:
        return "\n".join(lines + ["", "- 規則の当てはめ：9本が揃ってから。"]) + "\n"
    lines += ["", "| 外す割合 | 9本の平均 | λ0.0006 / 0.002 / 0.008の平均 | 正の本数 | 規則の候補 |", "|---|---|---|---|---|"]
    best = None
    for p in EXACT:
        nets = {lam: [r["exact"][p]["net"] for (l, _), r in done.items() if l == lam] for lam in ts.LAMBDAS[ts.DATASET]}
        every = [v for vs in nets.values() for v in vs]
        means = {lam: float(np.mean(vs)) for lam, vs in nets.items()}
        candidate = all(m >= 0 for m in means.values())
        mean = float(np.mean(every))
        if candidate and (best is None or mean > best[1]):
            best = (p, mean)
        lines.append(f"| {p}% | {mean:+.4f} dB | " + " / ".join(f"{means[lam]:+.4f}" for lam in ts.LAMBDAS[ts.DATASET])
                     + f" | {sum(v > 0 for v in every)}/9 | {'○' if candidate else '×'} |")
    if best is None:
        verdict = "候補なし（どのpも、λごとの平均のどれかが負）→ 本番は回さない"
    elif best[1] < THRESHOLD:
        verdict = f"選ばれたpは{best[0]}%（平均{best[1]:+.4f} dB）だが、+{THRESHOLD} dBに届かない → 本番は回さない"
    else:
        verdict = f"選ばれたpは{best[0]}%（平均{best[1]:+.4f} dB）→ 本番に進む（判定の基準を先に書く）"
    lines += ["", f"- 規則の当てはめ（自動。結論は本文に書く）：{verdict}"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs:
        for _, _, run in runs():
            if report_of(run) is None:
                print(run.relative_to(OUTPUTS.parent))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
