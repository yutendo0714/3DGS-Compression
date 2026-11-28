"""E050 tables: how far E041's and E045's frozen shared priors are from the trained attributes they code, and how
much a per-channel calibration (K1-K3) or a context head (V0) recovers, against O3's per-scene prior (rules:
docs/experiments/E050_prior_calibration.md).

Per run (outputs/E050/.../prior_calibration.json from gsclab.probes.prior_calibration): the saving of a form X on
a stream = (B0's bits - X's bits) / B0's bits. H50-cal: S_K2(arm) - S_K2(O3) >= 2.0; H50-ctx:
[S_V0 - S_K3](arm) - [S_V0 - S_K3](O3) >= 2.0, on the feature stream's mean over each arm's 18 runs, for PD and P,
once their 18 runs and O3's exist and every B0 stream reproduces the ledger (E034's rule).

    python -m gsclab.analysis.prior_calibration
"""
import json
import math

import numpy as np

from ..paths import OUTPUTS, ROOT
from ..probes.prior_calibration import FORMS, report_path
from . import two_seeds
from .baselines import NOTES, replace_block
from .context_headroom import reproduces

NOTE = NOTES / "E050_prior_calibration.md"
ARMS = ("PD", "P", "O3")
TESTED = ("PD", "P")
THRESHOLD = 2.0
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "latent")
PRETRAIN = {"PD6": OUTPUTS / "E041" / "pretrain" / "pd6" / "scenes", "P6": OUTPUTS / "E045" / "pretrain" / "p6" / "scenes"}
INDEX_STEP = math.log(256.0 / 0.1) / 127           # ln(scale) per scale-index step


def runs(arm: str) -> list:
    """(scene, lambda, seed, run folder) of the arm's 18 runs."""
    return [(s, lam, seed, two_seeds.run_dir(arm, s, lam, seed))
            for seed in two_seeds.SEEDS for lam in two_seeds.QUEUE_LAMBDAS for s in two_seeds.SCENES]


def load(run) -> dict | None:
    path = report_path(run)
    return json.loads(path.read_text()) if path.exists() else None


def saving(report: dict, stream: str, form: str) -> float | None:
    """% of the stream's B0 bits (the latent channels together); None when the stream was not refitted."""
    rows = [row for name, row in report["streams"].items() if (name.startswith("latent") if stream == "latent" else name == stream)]
    b0 = sum(row["B0"] for row in rows)
    if not rows or b0 == 0 or not any(form in row for row in rows):
        return None
    return 100 * sum(row["B0"] - row.get(form, row["B0"]) for row in rows) / b0


def file_saving(report: dict, form: str) -> float:
    return 100 * sum(row["B0"] - row.get(form, row["B0"]) for row in report["streams"].values()) / report["file_bits"]


def arm_rows(arm: str) -> list[tuple]:
    return [(s, lam, seed, r) for s, lam, seed, run in runs(arm) if (r := load(run)) is not None]


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def fmt(v, digits=2, sign=True) -> str:
    return "—" if v is None else (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}")


def summary(arm: str, seeds=two_seeds.SEEDS) -> dict:
    rows = [r for s, lam, seed, r in arm_rows(arm) if seed in seeds]
    return {form: mean(saving(r, "feat", form) for r in rows) for form in FORMS} | {"n": len(rows)}


def ready(arm: str) -> bool:
    rows = arm_rows(arm)
    return len(rows) == 18 and all(reproduces(r) for *_, r in rows)


def verdicts() -> list[str]:
    o3 = summary("O3")
    lines = ["判定（特徴のstreamの節約、% of B0。各系の18 runの平均。runの数：" +
             "、".join(f"{arm} {summary(arm)['n']}/18" for arm in ARMS) + "）：", "",
             "| 系 | S_K1 | S_K2 | S_K3 | S_V0 | H50-cal：S_K2 − S_K2(O3) | H50-ctx：(S_V0 − S_K3) − O3の同じ差 | 判定 |",
             "|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        s = summary(arm)
        cal = ctx = None
        verdict = ""
        if arm in TESTED and None not in (s["K2"], o3["K2"]):
            cal = s["K2"] - o3["K2"]
        if arm in TESTED and None not in (s["V0"], s["K3"], o3["V0"], o3["K3"]):
            ctx = (s["V0"] - s["K3"]) - (o3["V0"] - o3["K3"])
        if arm in TESTED:
            verdict = "揃ってから"
            if ready(arm) and ready("O3"):
                verdict = (f"H50-cal **{'成立' if cal >= THRESHOLD else '不成立'}**、"
                           f"H50-ctx **{'成立' if ctx >= THRESHOLD else '不成立'}**")
        lines.append(f"| {arm} | " + " | ".join(fmt(s[f]) for f in FORMS) + f" | {fmt(cal)} | {fmt(ctx)} | {verdict} |")
    return lines + [""]


def by_seed_and_rate() -> list[str]:
    lines = ["特徴のstreamの節約（%、記述）：seedごと・λごと（3シーンの平均）：", "",
             "| 系 | seed | λ | K1 | K2 | K3 | V0 |", "|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        rows = arm_rows(arm)
        for seed in two_seeds.SEEDS:
            for lam in two_seeds.QUEUE_LAMBDAS:
                chosen = [r for s, l, k, r in rows if k == seed and l == lam]
                if chosen:
                    lines.append(f"| {arm} | {seed} | {lam} | " +
                                 " | ".join(fmt(mean(saving(r, "feat", f) for r in chosen)) for f in FORMS) + " |")
    return lines + [""]


def streams_table() -> list[str]:
    lines = ["streamごとの節約（% of そのstreamのB0、runの平均。記述）と、ファイル全体に対する節約（全streamの和 ÷ scene.bin）：", "",
             "| 系 | 形 | " + " | ".join(STREAMS) + " | ファイル全体 |", "|---|---|" + "---|" * (len(STREAMS) + 1)]
    for arm in ARMS:
        rows = [r for *_, r in arm_rows(arm)]
        if not rows:
            continue
        for form in ("K2", "K3", "V0"):
            cells = [fmt(mean(saving(r, st, form) for r in rows)) for st in STREAMS]
            lines.append(f"| {arm} | {form} | " + " | ".join(cells) + f" | {fmt(mean(file_saving(r, form) for r in rows), 3)} |")
    return lines + [""]


def shift_table() -> list[str]:
    """K1's fitted scale-index shift on the features, averaged over the channels (positive: B0's scale too narrow)."""
    lines = ["K1の当てはめた値（特徴の32チャネルの平均。スケールの番号、かっこ内はσの比。正：B0のσが狭すぎる。記述）：", "",
             "| 系 | λ | seed 0 | seed 1 |", "|---|---|---|---|"]
    for arm in ARMS:
        rows = arm_rows(arm)
        for lam in two_seeds.QUEUE_LAMBDAS:
            cells = []
            for seed in two_seeds.SEEDS:
                shifts = [float(np.mean(r["values"]["feat"]["K1"]["index_shift"])) for s, l, k, r in rows
                          if l == lam and k == seed and "feat" in r.get("values", {})]
                v = mean(shifts)
                cells.append("—" if v is None else f"{v:+.2f}（×{math.exp(v * INDEX_STEP):.3f}）")
            lines.append(f"| {arm} | {lam} | " + " | ".join(cells) + " |")
    return lines + [""]


def pretraining() -> list[str]:
    lines = ["学ぶ段のシーン（学んだ共有の部品にとって分布の内側。特徴のstreamの節約、%。記述）：", "",
             "| 学習 | シーン | 再現 | K1 | K2 | K3 | V0 |", "|---|---|---|---|---|---|---|"]
    for name, folder in PRETRAIN.items():
        for scene in sorted(folder.glob("*")) if folder.exists() else []:
            r = load(scene)
            if r is None:
                continue
            lines.append(f"| {name} | {scene.name[:8]} | {'OK' if reproduces(r) else '**NG**'} | " +
                         " | ".join(fmt(saving(r, "feat", f)) for f in FORMS) + " |")
    return lines + [""]


def per_run() -> list[str]:
    lines = ["runごと（特徴のstream。B0はKB、節約は%）：", "",
             "| 系 | シーン | λ | seed | 再現 | B0 | K1 | K2 | K3 | V0 | 秒 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS:
        for s, lam, seed, r in arm_rows(arm):
            b0 = r["streams"]["feat"]["B0"] / 8e3
            lines.append(f"| {arm} | {s} | {lam} | {seed} | {'OK' if reproduces(r) else '**NG**'} | {b0:.1f} | " +
                         " | ".join(fmt(saving(r, "feat", f)) for f in FORMS) + f" | {r['seconds']:.0f} |")
    return lines + [""]


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.prior_calibration` が自動生成）", "",
             *verdicts(), *by_seed_and_rate(), *streams_table(), *shift_table(), *pretraining(), *per_run()]
    return "\n".join(lines) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
