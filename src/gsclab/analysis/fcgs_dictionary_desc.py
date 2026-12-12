"""E069 (docs/experiments/E069_fcgs_dictionary.md): the note's descriptive items that fcgs_dictionary's block leaves
out, as markdown on stdout, never used for the verdict. Written 2026-12-12, before any test run; the definitions
below are fixed here.

  entries  the table's effective number of entries: exp(entropy of the mean attention over a training batch's rows
           and heads) (fcgs_dict.effective_entries, logged every 100 steps as entries_<stream>), FD and FDr, per
           stream (of the table's 128 entries): the mean of the logs in the first 1,000 steps and in the last 1,000.
  curves   the training's dev curve (test_dev_bits every 5,000 steps: the first part of the first five dev scenes),
           per lambda and arm, the mean over the seeds: each arm's saving against FR at the same step (%), and each
           arm's own fall over its last 20,000 steps (%).
  seeds    on the test scenes, per arm and lambda, 100 (B_seed1 - B_seed0) / B_seed0 per scene: the mean and the RMS
           over the scenes; beside it, FD's per-scene saving against FM and FDr at the same lambda and seed (mean and
           RMS), so the form differences can be read against the seeds' spread.
Only finished runs (results.json present) are read.

    python -m gsclab.analysis.fcgs_dictionary_desc [--tag _80k]
"""
import argparse
import json
import math
from pathlib import Path

from . import fcgs_dictionary as fd

ENTRY_ARMS = ("FD", "FDr")
WINDOW = 1000
TAIL = 20000
CURVE_STEPS = (5000, 10000, 20000, 40000, 60000, 80000)


def _mean(v):
    return sum(v) / len(v) if v else float("nan")


def _rms(v):
    return math.sqrt(sum(x * x for x in v) / len(v)) if v else float("nan")


def records(path: Path) -> list[dict]:
    f = path / "metrics.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def finished(root: Path, lam: str, arm: str, seed: int, tag: str) -> Path | None:
    d = root / f"lmb{lam}" / f"{arm}_seed{seed}{tag}"
    return d if (d / "results.json").exists() else None


def entries(root: Path = fd.RUNS, tag: str = "_80k") -> dict:
    """{(arm, lam, seed): {stream: (first WINDOW steps' mean, last WINDOW steps' mean)}}."""
    out = {}
    for lam in fd.LAMBDAS:
        for arm in ENTRY_ARMS:
            for seed in fd.SEEDS:
                d = finished(root, lam, arm, seed, tag)
                rec = [r for r in records(d) if "entries_fea" in r] if d else []
                if not rec:
                    continue
                last = rec[-1]["iteration"]
                out[(arm, lam, seed)] = {
                    s: (_mean([r[f"entries_{s}"] for r in rec if r["iteration"] <= WINDOW]),
                        _mean([r[f"entries_{s}"] for r in rec if r["iteration"] > last - WINDOW]))
                    for s in fd.STREAMS}
    return out


def curves(root: Path = fd.RUNS, tag: str = "_80k") -> dict:
    """{(arm, lam): (seeds read, {step: mean over those seeds of test_dev_bits})}, at the steps every one of them
    logged."""
    out = {}
    for lam in fd.LAMBDAS:
        for arm in fd.ARMS:
            per_seed = []
            for seed in fd.SEEDS:
                d = finished(root, lam, arm, seed, tag)
                if d:
                    per_seed.append({r["iteration"]: r["test_dev_bits"] for r in records(d) if "test_dev_bits" in r})
            if per_seed:
                steps = sorted(set.intersection(*(set(c) for c in per_seed)))
                out[(arm, lam)] = (len(per_seed), {st: _mean([c[st] for c in per_seed]) for st in steps})
    return out


def curve_rows(cv: dict) -> list[dict]:
    """Per (lam, arm): the saving against FR at each CURVE_STEPS step both have (%) and the arm's own fall over its
    last TAIL steps (%)."""
    rows = []
    for lam in fd.LAMBDAS:
        ref = cv.get(("FR", lam))
        for arm in fd.ARMS:
            if (arm, lam) not in cv:
                continue
            n, c = cv[(arm, lam)]
            last = max(c)
            fall = 100 * (c[last - TAIL] - c[last]) / c[last - TAIL] if last - TAIL in c else float("nan")
            saving = {st: 100 * (ref[1][st] - c[st]) / ref[1][st] for st in CURVE_STEPS
                      if ref is not None and st in c and st in ref[1]} if arm != "FR" else {}
            rows.append({"lam": lam, "arm": arm, "seeds": n, "saving": saving, "fall": fall})
    return rows


def seeds(runs: dict) -> dict:
    """{(arm, lam): (mean, RMS, scenes)} of 100 (B_seed1 - B_seed0) / B_seed0 over the test scenes."""
    out = {}
    for lam in fd.LAMBDAS:
        for arm in fd.ARMS:
            a, b = runs.get((arm, lam, 0)), runs.get((arm, lam, 1))
            if a is None or b is None:
                continue
            v = [100 * (fd.main_bits(b[x]) - fd.main_bits(a[x])) / fd.main_bits(a[x]) for x in sorted(set(a) & set(b))]
            out[(arm, lam)] = (_mean(v), _rms(v), len(v))
    return out


def forms(runs: dict) -> dict:
    """{(ref, lam, seed): (mean, RMS, scenes)} of FD's per-scene saving 100 (B_ref - B_FD) / B_ref."""
    out = {}
    for ref in ("FM", "FDr"):
        for lam in fd.LAMBDAS:
            for seed in fd.SEEDS:
                a, b = runs.get((ref, lam, seed)), runs.get(("FD", lam, seed))
                if a is None or b is None:
                    continue
                v = [100 * (fd.main_bits(a[x]) - fd.main_bits(b[x])) / fd.main_bits(a[x])
                     for x in sorted(set(a) & set(b))]
                out[(ref, lam, seed)] = (_mean(v), _rms(v), len(v))
    return out


def markdown(root: Path = fd.RUNS, tag: str = "_80k") -> str:
    num = fd.num
    lines = ["E069の記述（`python -m gsclab.analysis.fcgs_dictionary_desc`。判定に使わない）：", "",
             f"表の実効の項目の数（128のうち。学ぶbatchでの注意の平均のexp(エントロピー)。始めの{WINDOW:,}回 → 終わりの{WINDOW:,}回の平均）：",
             "", "| λ | 系 | seed | fea | feq | geo |", "|---|---|---|---|---|---|"]
    for (arm, lam, seed), v in sorted(entries(root, tag).items(), key=lambda kv: (kv[0][1], kv[0][0], kv[0][2])):
        lines.append(f"| {lam} | {arm} | {seed} | "
                     + " | ".join(f"{num(v[s][0], 1)} → {num(v[s][1], 1)}" for s in fd.STREAMS) + " |")
    lines += ["", "学ぶ途中の曲線（devの5シーンの最初の部分。seedの平均。FRに対する、同じ回での節約（%）と、最後の"
              f"{TAIL:,}回での自分の減り（%））：", "",
              "| λ | 系（seed） | " + " / ".join(f"{st // 1000}k" for st in CURVE_STEPS) + " | 最後の20,000回の減り |",
              "|---|---|---|---|"]
    for r in curve_rows(curves(root, tag)):
        sav = " / ".join(num(r["saving"].get(st), 3, True) for st in CURVE_STEPS) if r["arm"] != "FR" else "—"
        lines.append(f"| {r['lam']} | {r['arm']}（{r['seeds']}） | {sav} | {num(r['fall'], 3, True)} |")
    runs = fd.test_runs(root, tag)
    sd, fm = seeds(runs), forms(runs)
    lines += ["", "testのシーンでのseedの揺れ（シーンごとの(seed 1 − seed 0) / seed 0、%。平均（RMS））と、同じλ・seedでの"
              "FDの節約（%。平均（RMS））：", "",
              "| 比べ | " + " | ".join(f"λ {lam}" for lam in fd.LAMBDAS) + " |", "|---|---|---|---|"]
    for arm in fd.ARMS:
        cells = [f"{num(sd[(arm, lam)][0], 3, True)}（{num(sd[(arm, lam)][1], 3)}）" if (arm, lam) in sd else "—"
                 for lam in fd.LAMBDAS]
        lines.append(f"| {arm}のseed 1 − seed 0 | " + " | ".join(cells) + " |")
    for ref in ("FM", "FDr"):
        for seed in fd.SEEDS:
            cells = [f"{num(fm[(ref, lam, seed)][0], 3, True)}（{num(fm[(ref, lam, seed)][1], 3)}）"
                     if (ref, lam, seed) in fm else "—" for lam in fd.LAMBDAS]
            lines.append(f"| FD vs {ref}（seed {seed}） | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="_80k", help="the training runs' suffix (E069 trains every run 80,000 steps)")
    args = parser.parse_args(argv)
    print(markdown(tag=args.tag), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
