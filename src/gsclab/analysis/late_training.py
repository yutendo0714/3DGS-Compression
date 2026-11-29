"""How the codec stage ends (descriptive, no hypothesis; docs/research_log/2026-11-29_geo_context_verdict.md).

Reads the training records (every 500 iterations) and the test evaluations (every 5,000, on the decoded model) that
COSA's train.py writes to each run's metrics.jsonl, for every finished codec run on the codec30k schedule (30,000
iterations, the final offset-mask prune at 25,000). Three tables:

1. Sudden falls of the coding scales (one record's log coding scale at least 0.15 below the record before, after
   iteration 10,000): how many runs have one, where, and whether the scale comes back.
2. The late fall (log of the final coding scale over its maximum since the final prune, summed over four streams)
   against the late gain (test PSNR at 30,000 minus at 25,000, less its scene-and-rate mean), on the dev scenes.
3. Seed 1 vs seed 0 of the same arm at matched size (`two_seeds.matched_differences`), right after the final prune
   (25,000) and at the end (30,000): their size and their correlation. Before the final prune the files still carry
   the unpruned offsets (4-13 times the final size), so the matched comparison is not used there.

    python -m gsclab.analysis.late_training
"""
import json
import math

import numpy as np
import yaml

from ..paths import OUTPUTS
from . import two_seeds as ts

SCALES = ("feat_coding_scale", "gaussian_scaling_coding_scale", "offset_coding_scale", "anchor_latent_coding_scale")
FALL = -0.15                    # a sudden fall: one record's log coding scale this much below the record before
AFTER = 10000                   # falls are counted after this iteration
FINAL_PRUNE, END = 25000, 30000
COLLAPSED = ("E023/mipnerf360/counter/orbit_lmb0.008_rotsteps_seed0",
             "E047/mipnerf360/counter/orbit_geo_lmb0.002_rotsteps_g32_seed0")
SEED_ARMS = ("O3", "GD", "GM", "PD", "P")


def name(run) -> str:
    return str(run.relative_to(OUTPUTS))


def records(run):
    """(training records, test evaluations by iteration) of a run."""
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return [r for r in rows if "feat_coding_scale" in r], {r["iteration"]: r for r in rows if "test_psnr" in r}


def runs(scenes=None) -> list:
    """Every finished codec run on the codec30k schedule, optionally only on `scenes`."""
    out = []
    for metrics in sorted(OUTPUTS.glob("E0*/*/*/*/metrics.jsonl")):
        run = metrics.parent
        if scenes and run.parent.name not in scenes:
            continue
        if not (run / "results.json").exists() or not (run / "config.yaml").exists():
            continue
        train = (yaml.safe_load((run / "config.yaml").read_text()) or {}).get("train", {})
        if train.get("iterations") != END or list(train.get("offset_mask_prune_iterations") or []) != [FINAL_PRUNE]:
            continue
        rec, test = records(run)
        if len(rec) >= END // 500 and END in test and FINAL_PRUNE in test:
            out.append(run)
    return out


def falls(rec) -> list:
    """(iteration, stream, log fall, comes back) for each sudden fall after AFTER; it comes back when a later record
    within 2,500 iterations is within 0.05 of the scale before the fall."""
    out = []
    for i in range(1, len(rec)):
        if rec[i]["iteration"] <= AFTER:
            continue
        for k in SCALES:
            d = math.log(rec[i][k] / rec[i - 1][k])
            if d <= FALL:
                later = [r[k] for r in rec[i + 1:] if r["iteration"] <= rec[i]["iteration"] + 2500]
                back = any(math.log(v / rec[i - 1][k]) >= -0.05 for v in later) if later else None
                out.append((rec[i]["iteration"], k, d, back))
    return out


def late(run) -> dict:
    rec, test = records(run)
    tail = [r for r in rec if r["iteration"] >= FINAL_PRUNE]
    return {"fall": sum(math.log(tail[-1][k] / max(r[k] for r in tail)) for k in SCALES),
            "gain": test[END]["test_psnr"] - test[FINAL_PRUNE]["test_psnr"]}


def table_falls() -> str:
    every = runs()
    rows = {run: falls(records(run)[0]) for run in every}
    hit = [run for run, f in rows.items() if f]
    allf = [x for f in rows.values() for x in f]
    last = [x for x in allf if x[0] == END]
    before = [x for x in allf if x[0] < END]
    back = [x for x in before if x[3]]
    unknown = [x for x in before if x[3] is None]
    gains = [late(run)["gain"] for run in hit if any(x[0] < END for x in rows[run]) and not any(x[0] == END for x in rows[run])]
    lines = [f"- 対象：codec30kのrun {len(every)}本（全シーン）。急な落ち（1回の記録で、log coding scaleが{-FALL:.2f}以上下がる。"
             f"{AFTER:,}回より後）は、{len(hit)}本に{len(allf)}回あった。",
             f"- 最後の記録（{END:,}回）での落ち：{len(last)}回（"
             + "、".join(f"{name(run)}の{x[1].replace('_coding_scale', '')} {x[2]:+.3f}"
                         for run, f in rows.items() for x in f if x[0] == END) + "）。",
             f"- それより前の落ち{len(before)}回のうち、2,500回以内にもとの値から0.05以内に戻ったのは{len(back)}回"
             + (f"（戻るまでの記録がないもの{len(unknown)}回）" if unknown else "") + "。",
             f"- 途中にだけ落ちがあったrun（{len(gains)}本）の、最後の5,000回のテストPSNRの伸び：中央値{np.median(gains):+.3f} dB、"
             f"最小{min(gains):+.3f} dB。"]
    return "\n".join(lines)


def table_late() -> str:
    dev = runs(ts.SCENES)
    info = {run: late(run) for run in dev}
    groups = {}
    for run, v in info.items():
        groups.setdefault((run.parent.name, lam(run)), []).append(v["gain"])
    for run, v in info.items():
        v["residual"] = v["gain"] - float(np.mean(groups[(run.parent.name, lam(run))]))
    keep = [run for run in dev if name(run) not in COLLAPSED]
    def r(sel):
        return float(np.corrcoef([info[x]["fall"] for x in sel], [info[x]["residual"] for x in sel])[0, 1])
    lines = [f"- 開発用の3シーンのrun {len(dev)}本。最後の落ち（最後のcoding scale ÷ 最後の剪定から後の最大、の対数。4つのstreamの和）と、"
             f"最後の5,000回の伸び（シーンとλの平均を引いたもの）の相関：{r(dev):+.2f}。崩れた2本を除くと{r(keep):+.2f}（{len(keep)}本）。",
             "", "| 最後の落ち | 伸び dB | 平均との差 dB | run |", "|---|---|---|---|"]
    for run in sorted(dev, key=lambda x: info[x]["fall"])[:8]:
        v = info[run]
        lines.append(f"| {v['fall']:+.3f} | {v['gain']:+.3f} | {v['residual']:+.3f} | {name(run)} |")
    return "\n".join(lines)


def lam(run) -> str:
    return run.name.split("lmb")[1].split("_")[0]


def at(run, iteration) -> dict:
    t = records(run)[1][iteration]
    return {"PSNR": t["test_psnr"], "bytes": t["actual_total_bytes"]}


def seed_pairs() -> list:
    """(arm, scene, lambda, matched seed difference at 25,000, at 30,000, size difference % at 30,000, collapsed)."""
    out = []
    for arm in SEED_ARMS:
        for scene in ts.SCENES:
            p0, p1 = ts.points(arm, scene, 0), ts.points(arm, scene, 1)
            if None in p0 or None in p1:
                continue
            d25 = ts.matched_differences([at(p["dir"], FINAL_PRUNE) for p in p1], [at(p["dir"], FINAL_PRUNE) for p in p0])
            d30 = ts.matched_differences(p1, p0)
            for j, l in enumerate(ts.LAMBDAS[ts.DATASET]):
                collapsed = any(name(p[j]["dir"]) in COLLAPSED for p in (p0, p1))
                out.append((arm, scene, l, d25[j], d30[j], 100 * (p1[j]["bytes"] / p0[j]["bytes"] - 1), collapsed))
    return out


def table_seeds() -> str:
    pairs = seed_pairs()
    def rms(v):
        return float(np.sqrt(np.mean(np.square(v))))
    def row(label, sel):
        a, b = [x[3] for x in sel], [x[4] for x in sel]
        return (f"| {label} | {len(sel)} | {rms(a):.3f} | {rms(b):.3f} | {rms([x[5] for x in sel]):.1f} | "
                f"{float(np.corrcoef(a, b)[0, 1]):+.2f} |")
    lines = ["| 系 | 点 | 同じサイズでのseedの差のRMS：25,000回 dB | 30,000回 dB | サイズの差のRMS % | 25,000回と30,000回の相関 |",
             "|---|---|---|---|---|---|"]
    for arm in SEED_ARMS:
        sel = [x for x in pairs if x[0] == arm and not x[6]]
        note = "（崩れた点を除く）" if any(x[0] == arm and x[6] for x in pairs) else ""
        lines.append(row(arm + note, sel))
    lines.append(row("Pを除く4つの系（崩れた点を除く）", [x for x in pairs if x[0] != "P" and not x[6]]))
    return "\n".join(lines)


def main():
    print("### 1. coding scaleの急な落ち\n")
    print(table_falls())
    print("\n### 2. 最後の落ちと、最後の5,000回の伸び\n")
    print(table_late())
    print("\n### 3. 同じ系のseed 1 vs seed 0（同じサイズでの差）\n")
    print(table_seeds())


if __name__ == "__main__":
    main()
