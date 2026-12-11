"""E071 (docs/experiments/E071_final_eval_geo.md): the final evaluation of the theme's line on COSA. GD (O3 + the
shared geometric encoder and dictionary GD6, E047's pretraining, frozen and unsent) + A against O3 + A on the 10
held-out scenes x 3 rates x 2 seeds, with H71 applied as pre-registered:
  N  the scene-level noise-aware difference: the mean of the 10 scene means (each the mean of its six matched
     differences) > 2 SE of those 10, and > 0 without any one scene, and the 60 points' mean > 0 without any one point;
  B  each dataset's average curve: BD-rate PSNR < 0, SSIM <= 0, LPIPS <= 0;
  C  every A-stage run's ledger and decode_check, and GD's shared-parts check.
Descriptive: the 60-point paired comparison (the earlier notes' form), per dataset, rate and scene, 30,000
iterations, the A stage's gain, the seed noise, GD + A against the existing O0 runs (30k, official), streams.

Runs (`source`, `annealed`):
  - O3 30k: E068's table (gsclab.analysis.final_eval.source), except the six E023 scenes' seed 1, new here;
  - GD 30k: outputs/E071/<dataset>/<scene>/orbit_geo_lmb<l>_rotsteps_gd6_seed<s> (all new);
  - A stages: outputs/E071/<dataset>/<scene>/<the 30k run's name>_anneal.
The queue keeps each run's checks in it: decode_check.txt (the check's output and exit) and, for GD,
shared_check.txt.
Matched size: d = dPSNR - k ln(size ratio), k the local slope of the reference's curve (its scene and seed).

    python -m gsclab.analysis.final_geo                  # write the note's results block
    python -m gsclab.analysis.final_geo --jobs train     # new 30k runs: dataset scene arm lambda seed gb output
    python -m gsclab.analysis.final_geo --jobs anneal    # A stages whose source is done: dataset scene arm lambda seed gb source output
The job lists come smallest GPU share first (ties in the note's order: dataset, scene, lambda, seed, arm); --max-gb
lists only the jobs up to a share (the queue runs its stages in passes of growing share).
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ..bitstream import components
from ..paths import OUTPUTS
from . import final_eval as fe
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd, point
from .rd import bd_psnr

NOTE = NOTES / "E071_final_eval_geo.md"
EXP = "E071"
DATASETS = fe.DATASETS
SEEDS = fe.SEEDS
ARMS = ("GD", "O3")
NEW_O3 = fe.NEW_SEED1                       # their O3 seed 1 is new here (seed 0 from E023)
ORBIT_DEV = fe.ORBIT_DEV
GD6 = OUTPUTS / "E047" / "pretrain" / "gd6" / "shared_prior.pt"
GD_OVERRIDES = ("model.orbit_rotation=true", "model.orbit_channel_steps=true", "model.geo_width=32",
                "model.geo_scales=5", "model.geo_dict_entries=128", "model.geo_dict_dim=32", "model.geo_dict_hidden=64",
                f"model.shared_prior={GD6}")
O3_OVERRIDES = ("model.orbit_rotation=true", "model.orbit_channel_steps=true")
O3_GB = {**fe.TRAIN_GB, **{s: fe.ANNEAL_GB[s] - 1.0 for s in ("room", "garden", "playroom", "drjohnson")}}
GD_GB = {s: gb + 1.0 for s, gb in O3_GB.items()}                          # GD peaked 0.35 GiB above O3 (bonsai)
ANNEAL_GB = {"O3": dict(fe.ANNEAL_GB), "GD": {s: gb + 1.0 for s, gb in fe.ANNEAL_GB.items()}}
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "offset_mask", "geom",
           "entropy_model")


def scenes():
    return fe.scenes()


def name(arm: str, lam: str, seed: int) -> str:
    return f"orbit_geo_lmb{lam}_rotsteps_gd6_seed{seed}" if arm == "GD" else fe.name(arm, lam, seed)


def source(dataset: str, scene: str, arm: str, lam: str, seed: int) -> Path:
    """The 30,000-iteration run (the note's table; O0 only for the descriptive comparison)."""
    if arm == "GD" or (arm == "O3" and scene in NEW_O3 and seed == 1):
        return OUTPUTS / EXP / dataset / scene / name(arm, lam, seed)
    return fe.source(dataset, scene, arm, lam, seed)


def annealed(dataset: str, scene: str, arm: str, lam: str, seed: int) -> Path:
    return OUTPUTS / EXP / dataset / scene / (name(arm, lam, seed) + "_anneal")


def finished(run: Path) -> bool:
    return (run / "results.json").exists()


def check_ok(run: Path, filename: str) -> bool | None:
    """A check the queue kept in the run (its output, then a line exit=<code>), or None if it has none."""
    path = run / filename
    if not path.exists():
        return None
    text = path.read_text()
    return "OK" in text and "exit=0" in text


def ledger_ok(run: Path) -> bool | None:
    """The ledger's components sum to its total, which is len(scene.bin)."""
    path = run / "ledger.json"
    if not path.exists() or not (run / "scene.bin").exists():
        return None
    led = json.loads(path.read_text())
    try:
        parts = sum(components(led).values())
    except AssertionError:
        return False
    return parts == led["total"] == (run / "scene.bin").stat().st_size


def checks(dataset: str, scene: str, arm: str, lam: str, seed: int) -> bool | None:
    """C for one A-stage run: ledger, decode_check and (GD) the shared-parts check; None while any is missing."""
    run = annealed(dataset, scene, arm, lam, seed)
    found = [ledger_ok(run), check_ok(run, "decode_check.txt")]
    if arm == "GD":
        found.append(check_ok(run, "shared_check.txt"))
    return None if None in found else all(found)


def value(dataset: str, scene: str, lam: str, seed: int, which: str) -> dict | None:
    """One point: which is GD / O3 / O0 (30k) or GD+A / O3+A."""
    if which.endswith("+A"):
        return point(annealed(dataset, scene, which[:-2], lam, seed))
    run = source(dataset, scene, which, lam, seed)
    return point(run) if run.exists() else None


def curve(dataset: str, scene: str, seed: int, which: str) -> list | None:
    pts = [value(dataset, scene, lam, seed, which) for lam in DATASETS[dataset][1]]
    return None if any(p is None for p in pts) else pts


def differences(test: str, ref: str, only=None, partial=False) -> list | None:
    """[(dataset, scene, lambda index, seed, d)] for every point (or the scenes in `only`), k from ref's curve; None while
    any curve is missing, unless `partial` (then the scene-seed pairs with both curves)."""
    out = []
    for dataset, scene, _ in scenes():
        if only is not None and scene not in only:
            continue
        for seed in SEEDS:
            t, r = curve(dataset, scene, seed, test), curve(dataset, scene, seed, ref)
            if t is None or r is None:
                if partial:
                    continue
                return None
            out += [(dataset, scene, j, seed, d) for j, d in enumerate(ts.matched_differences(t, r))]
    return out or None


def paired(test: str, ref: str, only=None, partial=False) -> dict | None:
    diffs = differences(test, ref, only, partial)
    if diffs is None:
        return None
    values = [d for *_, d in diffs]
    return {**ts.summarise(values), "values": values} if len(values) > 1 else None


def scene_level(diffs: list) -> dict:
    """N's numbers: the scene means, their mean and SE, and the drop-one minima (scene and point)."""
    by_scene = {}
    for _, scene, _, _, d in diffs:
        by_scene.setdefault(scene, []).append(d)
    means = np.array([np.mean(v) for v in by_scene.values()])
    n = len(means)
    se = float(means.std(ddof=1) / math.sqrt(n))
    values = np.array([d for *_, d in diffs])
    return {"scenes": dict(zip(by_scene, means.tolist())), "mean": float(means.mean()), "se": se,
            "drop_scene_min": float(((means.sum() - means) / (n - 1)).min()),
            "drop_point_min": float(((values.sum() - values) / (len(values) - 1)).min())}


def n_holds(s: dict) -> bool:
    return s["mean"] > 2 * s["se"] and s["drop_scene_min"] > 0 and s["drop_point_min"] > 0


def average(dataset: str, which: str, only=None, seeds=SEEDS) -> list | None:
    cs = [curve(dataset, scene, seed, which) for scene in DATASETS[dataset][0] if only is None or scene in only
          for seed in seeds]
    if not cs or any(c is None for c in cs):
        return None
    return [{k: float(np.mean([c[j][k] for c in cs])) for k in ("bytes", *METRICS)}
            for j in range(len(DATASETS[dataset][1]))]


def bd(test: str, ref: str, dataset: str, only=None, seeds=SEEDS) -> dict | None:
    r, t = average(dataset, ref, only, seeds), average(dataset, test, only, seeds)
    if r is None or t is None:
        return None
    out = {m: metric_bd(r, t, m) for m in METRICS}
    out["BD-PSNR"] = bd_psnr([q["bytes"] for q in r], [q["PSNR"] for q in r], [q["bytes"] for q in t],
                             [q["PSNR"] for q in t])
    return out


def b_holds(b: dict | None) -> bool:
    return b is not None and None not in (b["PSNR"], b["SSIM"], b["LPIPS"]) and b["PSNR"] < 0 and b["SSIM"] <= 0 \
        and b["LPIPS"] <= 0


# ---------------------------------------------------------------- jobs

def train_jobs():
    for dataset, scene, lambdas in scenes():
        for lam in lambdas:
            for seed in SEEDS:
                for arm in ARMS:
                    if arm == "O3" and not (scene in NEW_O3 and seed == 1):
                        continue
                    out = source(dataset, scene, arm, lam, seed)
                    if not finished(out):
                        yield dataset, scene, arm, lam, seed, (GD_GB if arm == "GD" else O3_GB)[scene], out


def anneal_jobs():
    for dataset, scene, lambdas in scenes():
        for lam in lambdas:
            for seed in SEEDS:
                for arm in ARMS:
                    src, out = source(dataset, scene, arm, lam, seed), annealed(dataset, scene, arm, lam, seed)
                    if finished(src) and (src / "checkpoints" / "final.pt").exists() and not finished(out):
                        yield dataset, scene, arm, lam, seed, ANNEAL_GB[arm][scene], src, out


JOB_GB = {"train": (train_jobs, 5), "anneal": (anneal_jobs, 5)}               # list, GB's position


def smallest_first(kind: str, max_gb: float | None = None) -> list[tuple]:
    """A job list, smallest GPU share first (only shares up to `max_gb`, if given); sorted() is stable, so equal
    shares keep the note's order."""
    jobs, at = JOB_GB[kind]
    return sorted((job for job in jobs() if max_gb is None or float(job[at]) <= max_gb), key=lambda job: float(job[at]))


# ---------------------------------------------------------------- the results block

def fmt(x, form: str) -> str:
    return "—" if x is None else format(x, form)


def counts() -> str:
    pts = [(d, s, lam, seed) for d, s, lams in scenes() for lam in lams for seed in SEEDS]
    new = sum(finished(source(d, s, "GD", lam, seed)) for d, s, lam, seed in pts) + \
        sum(finished(source(d, s, "O3", lam, 1)) for d, s, lams in scenes() if s in NEW_O3 for lam in lams)
    a = sum(finished(annealed(d, s, arm, lam, seed)) for d, s, lam, seed in pts for arm in ARMS)
    return f"新規の30,000回 {new}/78、Aの段 {a}/120"


def run_rows() -> list[str]:
    lines = ["| データセット | シーン | λ | seed | O3（30k）PSNR / B | GD（30k） | O3 ＋ A | GD ＋ A | d（GD ＋ A − O3 ＋ A） | 確認（O3 ＋ A / GD ＋ A） | W&B（O3 ＋ A / GD ＋ A） |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for dataset, scene, lambdas in scenes():
        diffs = {}
        for seed in SEEDS:
            t, r = curve(dataset, scene, seed, "GD+A"), curve(dataset, scene, seed, "O3+A")
            if t is not None and r is not None:
                diffs.update({(j, seed): d for j, d in enumerate(ts.matched_differences(t, r))})
        for j, lam in enumerate(lambdas):
            for seed in SEEDS:
                cells = [value(dataset, scene, lam, seed, w) for w in ("O3", "GD", "O3+A", "GD+A")]
                if all(c is None for c in cells[1:]):
                    continue
                marks = [checks(dataset, scene, arm, lam, seed) for arm in ("O3", "GD")]
                links = []
                for arm in ("O3", "GD"):
                    launch = annealed(dataset, scene, arm, lam, seed) / "launch.json"
                    url = json.loads(launch.read_text()).get("wandb", {}).get("url") if launch.exists() else None
                    links.append(f"[run]({url})" if url else "—")
                lines.append(f"| {dataset} | {scene} | {lam} | {seed} | " + " | ".join(
                    "—" if c is None else f"{c['PSNR']:.3f} / {c['bytes']:,}" for c in cells)
                    + f" | {fmt(diffs.get((j, seed)), '+.4f')} | "
                    + " / ".join({True: "OK", False: "失敗", None: "—"}[m] for m in marks) + " | " + " / ".join(links) + " |")
    return lines


def bd_text(b: dict | None) -> str:
    return fe.bd_text(b)


def summary_text(p: dict | None) -> str:
    return fe.summary_text(p)


def h71_rows() -> tuple[list[str], dict]:
    """The pre-registered conditions as table rows, and {N, B, C, H71}."""
    rows, verdict = [], {}
    diffs = differences("GD+A", "O3+A")
    s = scene_level(diffs)
    verdict["N"] = n_holds(s)
    rows += [f"| N1：10シーンの平均の平均 > 2 SE | {s['mean']:+.4f} ± {s['se']:.4f} dB（2 SE = {2 * s['se']:.4f}） | "
             f"{'○' if s['mean'] > 2 * s['se'] else '×'} |",
             f"| N2：どの1シーンを除いても > 0 | 最小 {s['drop_scene_min']:+.4f} dB | {'○' if s['drop_scene_min'] > 0 else '×'} |",
             f"| N3：どの1点を除いても、60点の平均 > 0 | 最小 {s['drop_point_min']:+.4f} dB | {'○' if s['drop_point_min'] > 0 else '×'} |"]
    verdict["B"] = True
    for dataset in DATASETS:
        b = bd("GD+A", "O3+A", dataset)
        ok = b_holds(b)
        verdict["B"] &= ok
        rows.append(f"| B：{dataset}の平均の曲線のBD-rate PSNR < 0、SSIM・LPIPS ≤ 0 | {bd_text(b)} | {'○' if ok else '×'} |")
    marks = [checks(d, sc, arm, lam, seed) for d, sc, lams in scenes() for lam in lams for seed in SEEDS for arm in ARMS]
    verdict["C"] = all(m is True for m in marks)
    rows.append(f"| C：120本の台帳・`decode_check`・GDの共有の部分の確かめ | 通った {sum(m is True for m in marks)}、"
                f"通らない {sum(m is False for m in marks)}、記録なし {sum(m is None for m in marks)} | {'○' if verdict['C'] else '×'} |")
    verdict["H71"] = verdict["N"] and verdict["B"] and verdict["C"]
    verdict["scenes"] = s["scenes"]
    return rows, verdict


OUTCOMES = {(True, True): "H71成立：共有の幾何の符号器の得は、取っておいた10シーンでも、揺れから分けて見え、3つのデータセットで向きがそろう",
            (True, False): "全体では揺れから分けて見えるが、データセット・指標で向きがそろわない",
            (False, True): "BD-rateの向きはそろうが、揺れからは分けきれない",
            (False, False): "取っておいたシーンでは、共有の幾何の符号器の得は見えない"}


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.final_geo` が自動生成）", "", f"runの数：{counts()}", ""]
    lines += run_rows()
    complete = all(value(d, s, lam, seed, w) is not None for d, s, lams in scenes() for lam in lams for seed in SEEDS
                   for w in ("GD+A", "O3+A"))
    if not complete:
        return "\n".join(lines + ["", "- 判定：120本のAの段が揃ってから。"]) + "\n"
    rows, v = h71_rows()
    outcome = OUTCOMES[(v["N"], v["B"])] if v["C"] else "Cが通らない：H71は不成立（通らなかったrunと理由を結論に書く）"
    lines += ["", "H71（GD ＋ A vs O3 ＋ A）：", "", "| 条件 | 値 | 満たすか |", "|---|---|---|", *rows, "",
              f"- 規則の自動の当てはめ：N {'成立' if v['N'] else '不成立'}、B {'成立' if v['B'] else '不成立'}、"
              f"C {'成立' if v['C'] else '不成立'} → **{outcome}**（判定は結論に書く）",
              "", "シーンの平均（GD ＋ A − O3 ＋ A、6点ずつ）：" +
              "、".join(f"{scene} {m:+.4f}" for scene, m in v["scenes"].items()) + " dB"]
    lines += ["", "記述（判定に使わない）：", "", "| 比べ | 60点の同じサイズでの差 | " +
              " | ".join(f"{d}のBD-rate PSNR / SSIM / LPIPS" for d in DATASETS) + " |", "|---|---|" + "---|" * len(DATASETS)]
    for label, test, ref in (("GD ＋ A vs O3 ＋ A", "GD+A", "O3+A"),
                             ("GD vs O3（30,000回）", "GD", "O3"),
                             ("GD ＋ A vs GD（Aの得）", "GD+A", "GD"),
                             ("O3 ＋ A vs O3（Aの得）", "O3+A", "O3")):
        lines.append(f"| {label} | {summary_text(paired(test, ref))} | " +
                     " | ".join(bd_text(bd(test, ref, d)) for d in DATASETS) + " |")
    lines += ["", "λごと（GD ＋ A − O3 ＋ A。データセットごとのλを、レートの順に低λ・中λ・高λとして並べる。各20点）：", ""]
    diffs = differences("GD+A", "O3+A")
    for j, label in enumerate(("最も低いλ（最も大きいファイル）", "真ん中のλ", "最も高いλ（最も小さいファイル）")):
        vals = [d for _, _, jj, _, d in diffs if jj == j]
        lines.append(f"- {label}：{summary_text({**ts.summarise(vals), 'values': vals})}")
    lines += ["", "seedの揺れ（同じ系のseed 1 vs seed 0、kはseed 0の曲線。60点のうち30点）：", ""]
    for arm in ("GD+A", "O3+A", "GD", "O3"):
        vals = []
        for dataset, scene, _ in scenes():
            c0, c1 = curve(dataset, scene, 0, arm), curve(dataset, scene, 1, arm)
            if c0 is not None and c1 is not None:
                vals += ts.matched_differences(c1, c0)
        rms = math.sqrt(sum(v * v for v in vals) / len(vals)) if vals else None
        lines.append(f"- {arm}：RMS {fmt(rms, '.4f')} dB（{len(vals)}点）")
    lines += ["", "GD ＋ A vs O0（既存のO0の30,000回、公式の手順のまま。O0のあるseedの点だけ）：", "",
              "| 組 | 同じサイズでの差 | BD-rate（seed 0、データセットごと） |", "|---|---|---|"]
    others = tuple(s for _, s, _ in scenes() if s not in ORBIT_DEV)
    for label, group in (("10シーン", None), ("Orbit-Tを開発した4シーン", ORBIT_DEV), ("それ以外の6シーン", others)):
        per = "；".join(f"{d} {bd_text(bd('GD+A', 'O0', d, group, (0,)))}" for d in DATASETS
                       if group is None or any(s in group for s in DATASETS[d][0]))
        lines.append(f"| {label} | {summary_text(paired('GD+A', 'O0', group, partial=True))} | {per} |")
    lines += ["", "シーンごと（2 seedの平均の曲線のBD-rate PSNR / SSIM / LPIPS、BD-PSNR）：", "",
              "| シーン | GD ＋ A vs O3 ＋ A | GD vs O3（30k） |", "|---|---|---|"]
    for dataset, scene, _ in scenes():
        lines.append(f"| {scene} | {bd_text(bd('GD+A', 'O3+A', dataset, (scene,)))} | {bd_text(bd('GD', 'O3', dataset, (scene,)))} |")
    rows = []
    for dataset, scene, lambdas in scenes():
        for lam in lambdas:
            for seed in SEEDS:
                a, b = (annealed(dataset, scene, arm, lam, seed) / "ledger.json" for arm in ("GD", "O3"))
                if a.exists() and b.exists():
                    la, lb = json.loads(a.read_text()), json.loads(b.read_text())
                    rows.append([la.get(k, 0) - lb.get(k, 0) for k in (*STREAMS, "total")])
    lines += ["", "streamごとのバイト（GD ＋ A − O3 ＋ A、60点の平均、KB）：", "",
              "| " + " | ".join(STREAMS) + " | ファイル全体 |", "|---" * (len(STREAMS) + 1) + "|",
              "| " + " | ".join(f"{v / 1e3:+.1f}" for v in np.mean(rows, axis=0)) + " |"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", choices=("train", "anneal"))
    parser.add_argument("--max-gb", type=float, help="list only the jobs whose GPU share is at most this")
    args = parser.parse_args(argv)
    if args.jobs:
        for job in smallest_first(args.jobs, args.max_gb):
            print(*job)
    else:
        replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
