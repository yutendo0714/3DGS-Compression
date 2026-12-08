"""E069 (docs/experiments/E069_fcgs_dictionary.md): the results block, applying the note's criteria as written (fixed
before any run):
  quantity  per test scene, the main symbols' bits (fea + feq + geo, ideal) of an arm, summed over the scene's parts;
  saving    of FD over a reference arm c, per scene: s_i = 100 x mean over (lambda, seed) of (B_c - B_FD) / B_c, the
            two arms paired by lambda and seed (F0 has no seed: each FD seed against the one F0);
  rule      1. mean(s) > 2 SE(s) over scenes; 2. the mean without any one scene > 0; 3. for each lambda, the mean of
            the savings over scenes and seeds > 0; 4. mean(s) >= 0.5 (% of the main symbols' bits; below it with 1-3
            met: "a small effect").
  H69-D     FD vs FM and FD vs FDr both meet 1-4; H69-E: FD vs FR meets 1-4.
  budget    before the test runs: FD and FM at lambda 4e-4, seed 0, 80,000 vs 40,000 steps, the dev scenes' total
            bits; 80k lower by >= 0.2 % in either -> the budget is short (every run again at 80,000 steps).
Descriptive: the same savings for FM vs FR, FDr vs FR, FR vs F0; per stream; with the coded bits; whole files with
the shared streams (positions, mask, hyperpriors from F0's test runs); the seeds' spread; the training's dev curves.

    python -m gsclab.analysis.fcgs_dictionary
"""
import argparse
import json
import math
from pathlib import Path

from ..paths import OUTPUTS
from .baselines import NOTES, replace_block

NOTE = NOTES / "E069_fcgs_dictionary.md"
RUNS = OUTPUTS / "E069"
LAMBDAS = ("0.0001", "0.0004", "0.0016")
SEEDS = (0, 1)
ARMS = ("FR", "FM", "FD", "FDr")
STREAMS = ("fea", "feq", "geo")
THRESHOLD = 0.5
BUDGET_RULE = 0.2
SHARED = ("xyz", "mask", "fea_hyp", "feq_hyp", "geo_hyp")


def info(path: Path) -> dict | None:
    f = path / "results.json"
    return json.loads(f.read_text())["fcgs"] if f.exists() else None


def dev_total(run: dict) -> float:
    return sum(v[s]["ideal"] for v in run["dev"].values() for s in STREAMS)


def budget(root: Path = RUNS) -> dict:
    """FD and FM, lambda 4e-4, seed 0: the dev scenes' bits at 40k and 80k steps."""
    out = {}
    for arm in ("FD", "FM"):
        short, long = info(root / "lmb0.0004" / f"{arm}_seed0"), info(root / "lmb0.0004" / f"{arm}_seed0_80k")
        if short is None or long is None or "dev" not in short or "dev" not in long:
            out[arm] = None
            continue
        a, b = dev_total(short), dev_total(long)
        out[arm] = {"40k": a, "80k": b, "lower_pct": 100 * (a - b) / a, "short": 100 * (a - b) / a >= BUDGET_RULE}
    return out


def test_runs(root: Path = RUNS, tag: str = "") -> dict:
    """{(arm, lam, seed): {scene: per-stream bits}} of the test runs present; F0 under seed None."""
    out = {}
    for lam in LAMBDAS:
        run = info(root / "test" / f"lmb{lam}" / "F0")
        if run is not None:
            out[("F0", lam, None)] = run["test"]
        for arm in ARMS:
            for seed in SEEDS:
                run = info(root / "test" / f"lmb{lam}" / f"{arm}_seed{seed}{tag}")
                if run is not None:
                    out[(arm, lam, seed)] = run["test"]
    return out


def main_bits(scene: dict, key: str = "ideal", streams=STREAMS) -> float:
    return sum(scene[s][key] for s in streams)


def pairs(runs: dict, ref: str, test: str = "FD") -> list[tuple]:
    """(lam, seed, ref run, test run) for every lambda and seed both arms have (F0 pairs with every seed)."""
    out = []
    for lam in LAMBDAS:
        for seed in SEEDS:
            a = runs.get((ref, lam, None if ref == "F0" else seed))
            b = runs.get((test, lam, seed))
            if a is not None and b is not None:
                out.append((lam, seed, a, b))
    return out


def savings(runs: dict, ref: str, test: str = "FD", key: str = "ideal", streams=STREAMS) -> dict:
    """Per scene s_i (%), per lambda the mean over scenes and seeds, and the pairs used."""
    ps = pairs(runs, ref, test)
    if not ps:
        return {}
    scenes = sorted(set.intersection(*(set(a) & set(b) for _, _, a, b in ps)))
    per = {sc: [] for sc in scenes}
    per_lam = {}
    for lam, seed, a, b in ps:
        for sc in scenes:
            ra, rb = main_bits(a[sc], key, streams), main_bits(b[sc], key, streams)
            v = 100 * (ra - rb) / ra
            per[sc].append(v)
            per_lam.setdefault(lam, []).append(v)
    return {"scenes": {sc: sum(v) / len(v) for sc, v in per.items()},
            "per_lambda": {lam: sum(v) / len(v) for lam, v in per_lam.items()}, "pairs": len(ps)}


def rule(sv: dict) -> dict:
    """The note's 1-4 on the per-scene savings."""
    s = list(sv["scenes"].values())
    n = len(s)
    mean = sum(s) / n
    se = math.sqrt(sum((v - mean) ** 2 for v in s) / (n - 1) / n) if n > 1 else float("inf")
    drop = min((sum(s) - v) / (n - 1) for v in s) if n > 1 else float("-inf")
    out = {"n": n, "mean": mean, "se": se, "drop_one_min": drop,
           "c1": mean > 2 * se, "c2": drop > 0, "c3": all(v > 0 for v in sv["per_lambda"].values()) and
           len(sv["per_lambda"]) == len(LAMBDAS), "c4": mean >= THRESHOLD}
    out["met"] = out["c1"] and out["c2"] and out["c3"] and out["c4"]
    out["small"] = out["c1"] and out["c2"] and out["c3"] and not out["c4"]
    return out


def hypotheses(runs: dict) -> dict:
    out = {}
    for ref in ("FM", "FDr", "FR"):
        sv = savings(runs, ref)
        out[ref] = {"savings": sv, "rule": rule(sv) if sv and len(sv["scenes"]) > 1 else None}
    complete = all(out[r]["rule"] is not None and out[r]["savings"]["pairs"] == len(LAMBDAS) * len(SEEDS)
                   for r in ("FM", "FDr", "FR"))
    out["H69-D"] = complete and out["FM"]["rule"]["met"] and out["FDr"]["rule"]["met"]
    out["H69-E"] = complete and out["FR"]["rule"]["met"]
    out["complete"] = complete
    return out


def num(v, digits=3, sign=False):
    if v is None or v != v:
        return "—"
    return (f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").replace("-", "−")


def rule_row(name: str, sv: dict, r: dict | None) -> str:
    if r is None:
        return f"| {name} | — | — | — | — | — | — | — |"
    lams = " / ".join(num(sv["per_lambda"].get(lam), 3, True) for lam in LAMBDAS)
    yes = lambda b: "○" if b else "×"                       # noqa: E731
    return (f"| {name} | {r['n']} | {num(r['mean'], 3, True)} ± {num(r['se'], 3)} | {num(r['drop_one_min'], 3, True)} "
            f"| {lams} | {yes(r['c1'])}{yes(r['c2'])}{yes(r['c3'])}{yes(r['c4'])} | "
            f"{'成り立つ' if r['met'] else ('小さな効き目' if r['small'] else '成り立たない')} |")


def block(root: Path = RUNS, tag: str = "") -> str:
    lines = ["### 集計（`python -m gsclab.analysis.fcgs_dictionary` が自動生成。事前に固定した基準をそのまま当てる）", ""]
    b = budget(root)
    lines += ["予算の確かめ（devの20シーン、全部の部分の理想のビット。λ4e-4・seed 0）：", "",
              "| 系 | 40,000回 | 80,000回 | 80kが少ない割合 | 予算が足りない（≥ 0.2%） |", "|---|---|---|---|---|"]
    for arm in ("FD", "FM"):
        v = b[arm]
        lines.append(f"| {arm} | — | — | — | — |" if v is None else
                     f"| {arm} | {v['40k'] / 8:,.0f} B | {v['80k'] / 8:,.0f} B | {num(v['lower_pct'], 3, True)}% | "
                     f"{'はい' if v['short'] else 'いいえ'} |")
    runs = test_runs(root, tag)
    counts = {lam: sum(1 for (a, l, s) in runs if l == lam) for lam in LAMBDAS}
    lines += ["", "testのrun（λごと、F0を含め9本ずつ）：" + "、".join(f"{lam} {c}/9" for lam, c in counts.items()), ""]
    if runs:
        h = hypotheses(runs)
        lines += ["FDの節約（主な記号の理想のビット、%。シーンごとにλとseedで平均。1〜4：平均 > 2 SE、1シーン抜きの最小 > 0、"
                  "λごとの平均 > 0、平均 ≥ 0.5%）：", "",
                  "| 比べ | シーン | 平均 ± SE | 1シーン抜きの最小 | λ 1e-4 / 4e-4 / 16e-4 | 1 2 3 4 | 判定 |",
                  "|---|---|---|---|---|---|---|"]
        for ref in ("FM", "FDr", "FR"):
            lines.append(rule_row(f"FD vs {ref}", h[ref]["savings"], h[ref]["rule"]))
        lines += ["", f"- **H69-D**（FD vs FM と FD vs FDr）：{'成り立つ' if h['H69-D'] else '成り立たない'}"
                  f"{'' if h['complete'] else '（runが揃っていない）'}",
                  f"- **H69-E**（FD vs FR）：{'成り立つ' if h['H69-E'] else '成り立たない'}"
                  f"{'' if h['complete'] else '（runが揃っていない）'}", ""]
        lines += ["記述（判定に使わない）：同じ節約の、ほかの組・streamごと・実際の符号化のビット：", "",
                  "| 比べ | 量 | 平均（%） | λ 1e-4 / 4e-4 / 16e-4 |", "|---|---|---|---|"]
        for test, ref in (("FM", "FR"), ("FDr", "FR"), ("FR", "F0"), ("FD", "F0")):
            for label, kw in (("主な記号（理想）", {}), ("主な記号（実際の符号化）", {"key": "coded"}),
                              *[(f"{s}（理想）", {"streams": (s,)}) for s in STREAMS]):
                sv = savings(runs, ref, test, **kw)
                if sv:
                    m = sum(sv["scenes"].values()) / len(sv["scenes"])
                    lines.append(f"| {test} vs {ref} | {label} | {num(m, 3, True)} | "
                                 + " / ".join(num(sv["per_lambda"].get(lam), 3, True) for lam in LAMBDAS) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="", help='"_80k" if the budget check sent every run to 80,000 steps')
    args = parser.parse_args(argv)
    replace_block(NOTE, block(tag=args.tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
