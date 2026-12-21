"""E084 phase 1, descriptive (one seed): an arm's dev results against FM (its own run's FM bits) and against other
arms of the same seed, per stream and on the main symbols (fea+feq+geo ideal bits), per scene (mean +- SE, positive
scenes, range) and in total. Also checks that the FM bits and row counts equal the reference run's.

    .venv/bin/python -I e084_arm_describe.py <phase1 dir> <arm> <seed> <ref arm> [<other arm> ...]

Reads <phase1>/<arm>_seed<seed>_40k/results.json (the "fcgs" record: dev {scene: {fea/feq/geo: {ideal, fm, rows}}}).
"""
import json
import math
import sys
from pathlib import Path

STREAMS = ("fea", "feq", "geo")


def load(phase1: Path, arm: str, seed: int) -> dict:
    return json.loads((phase1 / f"{arm}_seed{seed}_40k" / "results.json").read_text())["fcgs"]


def stats(values):
    n = len(values)
    mean = sum(values) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1) / n)
    return mean, se, sum(v > 0 for v in values), n, min(values), max(values)


def bits(rec: dict, key: str, stream: str | None) -> float:
    return sum(rec[s][key] for s in STREAMS) if stream is None else rec[stream][key]


def compare(a: dict, b: dict | None, scenes, stream):
    """Savings of `a` against `b` (None: a's own FM bits), per scene, and in total."""
    per, ta, tb = [], 0.0, 0.0
    for sid in scenes:
        x = bits(a["dev"][sid], "ideal", stream)
        y = bits(b["dev"][sid], "ideal", stream) if b is not None else bits(a["dev"][sid], "fm", stream)
        per.append(100.0 * (y - x) / y)
        ta, tb = ta + x, tb + y
    return per, 100.0 * (tb - ta) / tb


def row(label, a, b, scenes):
    cells = []
    for s in STREAMS:
        per, _ = compare(a, b, scenes, s)
        m, se, *_ = stats(per)
        cells.append(f"{m:+.3f} ± {se:.3f}%")
    per, tot = compare(a, b, scenes, None)
    m, se, pos, n, lo, hi = stats(per)
    return (f"| {label} | " + " | ".join(cells) + f" | {m:+.3f} ± {se:.3f}% | {pos}/{n} | {lo:+.3f}〜{hi:+.3f}% |"
            f" {tot:+.3f}% |")


def main(argv):
    phase1, arm, seed, ref, *others = Path(argv[0]), argv[1], int(argv[2]), argv[3], *argv[4:]
    runs = {name: load(phase1, name, seed) for name in (arm, ref, *others)}
    a = runs[arm]
    scenes = sorted(a["dev"])
    for name, r in runs.items():
        if sorted(r["dev"]) != scenes:
            print(f"warning: {name}'s scenes differ from {arm}'s")
    # FM bits and rows against the reference run
    worst, rows_equal = 0.0, True
    for sid in scenes:
        for s in STREAMS:
            x, y = a["dev"][sid][s], runs[ref]["dev"][sid][s]
            worst = max(worst, abs(x["fm"] - y["fm"]) / y["fm"])
            rows_equal &= x["rows"] == y["rows"]
    print(f"FM bits vs {ref}: largest relative difference {worst:.3g}; rows equal: {rows_equal}; scenes {len(scenes)}")
    print()
    print("| 比べ | fea | feq | geo | 主な記号 | 正のシーン | 範囲 | 合計 |")
    print("|---|---|---|---|---|---|---|---|")
    print(row(f"{arm} vs FM", a, None, scenes))
    for name in (ref, *others):
        print(row(f"{arm} vs {name}", a, runs[name], scenes))
        print(row(f"{name} vs {arm}", runs[name], a, scenes))
    for name in (ref, *others):
        print(row(f"{name} vs FM", runs[name], None, scenes))
    print()
    for name, r in runs.items():   # where each run's saved bits (against its FM) sit, and each stream's share of FM
        saved = {s: sum(v[s]["fm"] - v[s]["ideal"] for v in r["dev"].values()) for s in STREAMS}
        fm = {s: sum(v[s]["fm"] for v in r["dev"].values()) for s in STREAMS}
        print(f"{name}: saved bits by stream " + ", ".join(
            f"{s} {100 * saved[s] / sum(saved.values()):.1f}% (FM share {100 * fm[s] / sum(fm.values()):.1f}%)"
            for s in STREAMS) + f"; saved in total {sum(saved.values()) / 8e6:.2f} MB")
    print()
    for name, r in runs.items():
        peak = max(v.get("peak_gib", 0) for v in r["dev"].values())
        print(f"{name} seed {seed}: train_seconds {r.get('train_seconds') or 0:,}, head parameters "
              f"{sum(r['head_parameters'].values()):,} {r['head_parameters']}, train_chunk {r.get('train_chunk')}, "
              f"dev peak {peak} GiB")


if __name__ == "__main__":
    main(sys.argv[1:])
