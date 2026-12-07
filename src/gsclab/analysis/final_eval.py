"""E068 (docs/experiments/E068_final_evaluation.md): the final evaluation on the 10 held-out scenes. The final method,
O3 + A + the training-free container (gsclab.models.cosa_stack, head P3(8)), against O3 + A (S: the container's
gain, on the same trained models) and against O0 + A (C: official COSA with the same A stage), with H68-S and
H68-C applied as pre-registered; descriptive: against O0 at 30,000 iterations, Orbit-T's and A's gains, the
container's parts (side, ReCo-P), per scene, and C split into the four scenes Orbit-T was developed on and the six
others.

Runs (`source`, `annealed`, `stack_report`):
  - 30,000 iterations: E023 (seed 0 of bicycle, flowers, stump, treehill, train, truck; their seed 1 is new, E068),
    E013 (room, garden, drjohnson), E011 / E012 / E001 (playroom);
  - A stages: outputs/E068/<dataset>/<scene>/<arm's name>_seed<s>_anneal (gsclab.anneal_run);
  - containers: outputs/E068/E068/<dataset>/<scene>/orbit_..._anneal/stack_recode.json (gsclab.stack_recode --head p3
    --exp E068).
Matched size: d = dPSNR - k ln(size ratio), k the local slope of the reference's curve (its scene and seed).

    python -m gsclab.analysis.final_eval                  # write the note's results block
    python -m gsclab.analysis.final_eval --jobs train     # new 30k runs to train: dataset scene arm lambda gb output
    python -m gsclab.analysis.final_eval --jobs anneal    # A stages whose source is done: dataset scene arm lambda seed gb source output
    python -m gsclab.analysis.final_eval --jobs stack     # O3 + A runs without a container: gb run
The job lists come smallest GPU share first (ties in the note's order), so that the queue, one job at a time behind
the queues ranked before it, can use the smaller gaps they leave (12-07: bicycle's 16.5 GB first held every job).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ..paths import OUTPUTS
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd, point
from .rd import bd_psnr

NOTE = NOTES / "E068_final_evaluation.md"
EXP = "E068"
DATASETS = {"mipnerf360": (("bicycle", "flowers", "stump", "treehill", "room", "garden"), ("0.0006", "0.002", "0.008")),
            "tandt": (("train", "truck"), ("0.001", "0.004", "0.016")),
            "deep_blending": (("playroom", "drjohnson"), ("0.001", "0.004", "0.016"))}
SEEDS = (0, 1)
ARMS = ("O3", "O0")
NEW_SEED1 = ("bicycle", "flowers", "stump", "treehill", "train", "truck")      # seed 0 from E023, seed 1 new
ORBIT_DEV = ("playroom", "room", "garden", "drjohnson")                         # Orbit-T's development (E011-E013)
TRAIN_GB = {"bicycle": 15.5, "flowers": 12.0, "stump": 10.8, "treehill": 12.0, "train": 5.0, "truck": 7.5}  # E023's
ANNEAL_GB = {"bicycle": 16.5, "flowers": 13.0, "stump": 11.8, "treehill": 13.0, "room": 8.0, "garden": 14.0,
             "train": 6.0, "truck": 8.5, "playroom": 6.0, "drjohnson": 6.5}     # 30k share + 1 GB (E053's rule)
STACK_GB, STACK_GB_LARGE, LARGE_ANCHORS = 4.5, 8.0, 240_000
STACK_KEYS = ("stack", "side", "o3")                                          # the container's report keys


def scenes():
    for dataset, (names, lambdas) in DATASETS.items():
        for scene in names:
            yield dataset, scene, lambdas


def name(arm: str, lam: str, seed: int) -> str:
    return f"float_lmb{lam}_seed{seed}" if arm == "O0" else f"orbit_lmb{lam}_rotsteps_seed{seed}"


def source(dataset: str, scene: str, arm: str, lam: str, seed: int) -> Path:
    """The 30,000-iteration run (the note's table)."""
    if scene in NEW_SEED1:
        return OUTPUTS / ("E023" if seed == 0 else EXP) / dataset / scene / name(arm, lam, seed)
    if scene != "playroom":
        return OUTPUTS / "E013" / dataset / scene / name(arm, lam, seed)
    if arm == "O0" and lam == "0.004":
        return (OUTPUTS / "E001" / dataset / scene / "float_lmb0.004" if seed == 0
                else OUTPUTS / "E011" / dataset / scene / "float_lmb0.004_seed1")
    if seed == 0:
        return OUTPUTS / "E011" / dataset / scene / (f"float_lmb{lam}" if arm == "O0" else f"orbit_lmb{lam}_rotsteps")
    return OUTPUTS / "E012" / dataset / scene / name(arm, lam, seed)


def annealed(dataset: str, scene: str, arm: str, lam: str, seed: int) -> Path:
    return OUTPUTS / EXP / dataset / scene / (name(arm, lam, seed) + "_anneal")


def stack_dir(dataset: str, scene: str, lam: str, seed: int) -> Path:
    return OUTPUTS / EXP / annealed(dataset, scene, "O3", lam, seed).relative_to(OUTPUTS)


def stack_report(dataset: str, scene: str, lam: str, seed: int) -> dict | None:
    path = stack_dir(dataset, scene, lam, seed) / "stack_recode.json"
    return json.loads(path.read_text()) if path.exists() else None


def finished(run: Path) -> bool:
    return (run / "results.json").exists()


def decode_ok(run: Path) -> bool | None:
    """The queue's decode_check record (decode_check.txt in the run), or None if it has none."""
    path = run / "decode_check.txt"
    if not path.exists():
        return None
    text = path.read_text()
    return ": OK" in text and "exit=0" in text


def value(dataset: str, scene: str, lam: str, seed: int, which: str) -> dict | None:
    """One point: which is O0 / O3 (30k), O0+A / O3+A, or the container's stack / side."""
    if which in ARMS:
        return point(source(dataset, scene, which, lam, seed))
    if which.endswith("+A"):
        return point(annealed(dataset, scene, which[:2], lam, seed))
    r = stack_report(dataset, scene, lam, seed)
    return None if r is None else {"bytes": r[which]["bytes"], **{m: r[which][m] for m in METRICS}}


def curve(dataset: str, scene: str, seed: int, which: str) -> list | None:
    pts = [value(dataset, scene, lam, seed, which) for lam in DATASETS[dataset][1]]
    return None if any(p is None for p in pts) else pts


def paired(test: str, ref: str, only=None) -> dict | None:
    """The matched differences of every point (or of the scenes in `only`), k from ref's curve; None while any is missing."""
    values = []
    for dataset, scene, _ in scenes():
        if only is not None and scene not in only:
            continue
        for seed in SEEDS:
            t, r = curve(dataset, scene, seed, test), curve(dataset, scene, seed, ref)
            if t is None or r is None:
                return None
            values += ts.matched_differences(t, r)
    return {**ts.summarise(values), "values": values}


def average(dataset: str, which: str, only=None) -> list | None:
    cs = [curve(dataset, scene, seed, which) for scene in DATASETS[dataset][0] if only is None or scene in only
          for seed in SEEDS]
    if not cs or any(c is None for c in cs):
        return None
    return [{k: float(np.mean([c[j][k] for c in cs])) for k in ("bytes", *METRICS)}
            for j in range(len(DATASETS[dataset][1]))]


def bd(test: str, ref: str, dataset: str, only=None) -> dict | None:
    r, t = average(dataset, ref, only), average(dataset, test, only)
    if r is None or t is None:
        return None
    out = {m: metric_bd(r, t, m) for m in METRICS}
    out["BD-PSNR"] = bd_psnr([q["bytes"] for q in r], [q["PSNR"] for q in r], [q["bytes"] for q in t],
                             [q["PSNR"] for q in t])
    return out


def fmt(x, form: str) -> str:
    return "—" if x is None else format(x, form)


def bd_text(b: dict | None) -> str:
    if b is None:
        return "—"
    return " / ".join(f"{fmt(b[m], '+.2f')}%" for m in METRICS) + f"、BD-PSNR {fmt(b['BD-PSNR'], '+.4f')} dB"


def summary_text(p: dict | None) -> str:
    if p is None:
        return "—"
    return (f"{p['mean']:+.4f} ± {p['se']:.4f} dB（{p['positive']}/{p['n']}が正、drop-oneの最小 {p['drop_one_min']:+.4f}"
            f"{'、見える差' if ts.noise_aware(p) else ''}）")


# ---------------------------------------------------------------- jobs

def train_jobs():
    for dataset, scene, lambdas in scenes():
        if scene not in NEW_SEED1:
            continue
        for lam in lambdas:
            for arm in ARMS:
                out = source(dataset, scene, arm, lam, 1)
                if not finished(out):
                    yield dataset, scene, arm, lam, TRAIN_GB[scene], out


def anneal_jobs():
    for dataset, scene, lambdas in scenes():
        for lam in lambdas:
            for seed in SEEDS:
                for arm in ARMS:
                    src, out = source(dataset, scene, arm, lam, seed), annealed(dataset, scene, arm, lam, seed)
                    if finished(src) and (src / "checkpoints" / "final.pt").exists() and not finished(out):
                        yield dataset, scene, arm, lam, seed, ANNEAL_GB[scene], src, out


def stack_jobs():
    for dataset, scene, lambdas in scenes():
        for lam in lambdas:
            for seed in SEEDS:
                run = annealed(dataset, scene, "O3", lam, seed)
                if finished(run) and stack_report(dataset, scene, lam, seed) is None:
                    yield (STACK_GB_LARGE if point(run)["anchors"] > LARGE_ANCHORS else STACK_GB), run


JOB_GB = {"train": (train_jobs, 4), "anneal": (anneal_jobs, 5), "stack": (stack_jobs, 0)}   # list, GB's position


def smallest_first(kind: str) -> list[tuple]:
    """A job list, smallest GPU share first; sorted() is stable, so equal shares keep the note's order."""
    jobs, at = JOB_GB[kind]
    return sorted(jobs(), key=lambda job: float(job[at]))


# ---------------------------------------------------------------- the results block

def run_rows() -> list[str]:
    lines = ["| データセット | シーン | λ | seed | O0（30k）PSNR / B | O3（30k） | O0 ＋ A | O3 ＋ A | 容器（stack） | L | 確認（O0 ＋ A / O3 ＋ A / 容器） | W&B（O0 ＋ A / O3 ＋ A / 容器） |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for dataset, scene, lambdas in scenes():
        for lam in lambdas:
            for seed in SEEDS:
                cells = [value(dataset, scene, lam, seed, w) for w in ("O0", "O3", "O0+A", "O3+A", "stack")]
                if all(c is None for c in cells[2:]):
                    continue
                r = stack_report(dataset, scene, lam, seed)
                checks = [decode_ok(annealed(dataset, scene, a, lam, seed)) for a in ("O0", "O3")] + \
                         [None if r is None else r["all_ok"]]
                links = []
                for run in (annealed(dataset, scene, "O0", lam, seed), annealed(dataset, scene, "O3", lam, seed)):
                    launch = run / "launch.json"
                    url = json.loads(launch.read_text()).get("wandb", {}).get("url") if launch.exists() else None
                    links.append(f"[run]({url})" if url else "—")
                links.append(f"[run]({r['wandb']['url']})" if r is not None and "wandb" in r else "—")
                lines.append(f"| {dataset} | {scene} | {lam} | {seed} | " + " | ".join(
                    "—" if c is None else f"{c['PSNR']:.3f} / {c['bytes']:,}" for c in cells)
                    + f" | {'—' if r is None else r['levels']} | "
                    + " / ".join({True: "OK", False: "失敗", None: "—"}[c] for c in checks) + " | " + " / ".join(links) + " |")
    return lines


def counts() -> str:
    new = sum(finished(source(d, s, a, lam, 1)) for d, s, lams in scenes() if s in NEW_SEED1 for lam in lams for a in ARMS)
    a = sum(finished(annealed(d, s, arm, lam, seed)) for d, s, lams in scenes() for lam in lams for seed in SEEDS for arm in ARMS)
    st = sum(stack_report(d, s, lam, seed) is not None for d, s, lams in scenes() for lam in lams for seed in SEEDS)
    return f"新規の30,000回 {new}/36、Aの段 {a}/120、容器 {st}/60"


def hypothesis(test: str, ref: str, extra_checks: bool) -> tuple[list[str], bool]:
    """The pre-registered conditions (H68-S: stack vs O3+A; H68-C: stack vs O0+A) as table rows and the verdict."""
    rows, ok = [], True
    for dataset in DATASETS:
        b = bd(test, ref, dataset)
        signs = b is not None and None not in (b["PSNR"], b["SSIM"], b["LPIPS"]) and b["PSNR"] < 0 and b["SSIM"] <= 0 \
            and b["LPIPS"] <= 0
        ok &= signs
        rows.append(f"| {dataset}の平均の曲線のBD-rate PSNR < 0、SSIM・LPIPS ≤ 0 | {bd_text(b)} | {'○' if signs else '×'} |")
    p = paired(test, ref)
    visible = ts.noise_aware(p)
    ok &= visible
    rows.append(f"| 60点の同じサイズでの差：平均 > 2 SE、drop-oneの最小 > 0 | {summary_text(p)} | {'○' if visible else '×'} |")
    reports = [stack_report(d, s, lam, seed) for d, s, lams in scenes() for lam in lams for seed in SEEDS]
    checks = all(r is not None and r["all_ok"] for r in reports)
    label = "60本の容器の確認"
    if extra_checks:
        checks &= all(decode_ok(annealed(d, s, "O0", lam, seed)) for d, s, lams in scenes() for lam in lams for seed in SEEDS)
        label += "と、O0 ＋ Aの60本の`decode_check`"
    ok &= checks
    rows.append(f"| {label} | — | {'○' if checks else '×'} |")
    return rows, ok


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.final_eval` が自動生成）", "", f"runの数：{counts()}", ""]
    lines += run_rows()
    complete = all(value(d, s, lam, seed, w) is not None for d, s, lams in scenes() for lam in lams for seed in SEEDS
                   for w in ("O0", "O3", "O0+A", "O3+A", "stack"))
    if not complete:
        return "\n".join(lines + ["", "- 判定：すべてのrunと容器が揃ってから。"]) + "\n"
    for title, test, ref, extra in (("H68-S（O3 ＋ A ＋ 容器 vs O3 ＋ A）", "stack", "O3+A", False),
                                    ("H68-C（O3 ＋ A ＋ 容器 vs O0 ＋ A）", "stack", "O0+A", True)):
        rows, ok = hypothesis(test, ref, extra)
        lines += ["", f"{title}：", "", "| 条件 | 値 | 満たすか |", "|---|---|---|", *rows, "",
                  f"- {title.split('（')[0]}：**{'成立' if ok else '不成立'}**（規則の自動の当てはめ。判定は結論に書く）"]
    lines += ["", "記述（判定に使わない）：", "", "| 比べ | 60点の同じサイズでの差 | " +
              " | ".join(f"{d}のBD-rate PSNR / SSIM / LPIPS" for d in DATASETS) + " |", "|---|---|" + "---|" * len(DATASETS)]
    for label, test, ref in (("O3 ＋ A ＋ 容器 vs O0（30,000回、公式のまま）", "stack", "O0"),
                             ("O3 ＋ A vs O0 ＋ A（Aの後のOrbit-Tの得）", "O3+A", "O0+A"),
                             ("O3 vs O0（30,000回）", "O3", "O0"),
                             ("O3 ＋ A vs O3（Aの得）", "O3+A", "O3"),
                             ("O0 ＋ A vs O0（Aの得）", "O0+A", "O0"),
                             ("side vs O3 ＋ A（寄せ ＋ E057 ＋ E056）", "side", "O3+A"),
                             ("stack vs side（ReCo-P）", "stack", "side")):
        lines.append(f"| {label} | {summary_text(paired(test, ref))} | " +
                     " | ".join(bd_text(bd(test, ref, d)) for d in DATASETS) + " |")
    lines += ["", "Cの2つの組（記述。BD-rateは、その組のシーンがあるデータセットごと）：", "",
              "| 組 | 比べ | 同じサイズでの差 | BD-rate PSNR / SSIM / LPIPS |", "|---|---|---|---|"]
    others = tuple(s for _, s, _ in scenes() if s not in ORBIT_DEV)
    for label, group in (("Orbit-Tを開発した4シーン", ORBIT_DEV), ("それ以外の6シーン", others)):
        for comparison, test, ref in (("容器 vs O0 ＋ A", "stack", "O0+A"), ("O3 ＋ A vs O0 ＋ A", "O3+A", "O0+A")):
            per = "；".join(f"{d}（{'・'.join(s for s in DATASETS[d][0] if s in group)}）{bd_text(bd(test, ref, d, group))}"
                           for d in DATASETS if any(s in group for s in DATASETS[d][0]))
            lines.append(f"| {label} | {comparison} | {summary_text(paired(test, ref, group))} | {per} |")
    lines += ["", "シーンごと（2 seedの平均の曲線のBD-rate PSNR / SSIM / LPIPS。記述）：", "",
              "| シーン | 容器 vs O3 ＋ A | 容器 vs O0 ＋ A | 容器 vs O0（30k） | 選ばれたL（0 / 1 / 2） |", "|---|---|---|---|---|"]
    for dataset, scene, lambdas in scenes():
        levels = [stack_report(dataset, scene, lam, seed)["levels"] for lam in lambdas for seed in SEEDS]
        lines.append(f"| {scene} | " + " | ".join(bd_text(bd("stack", ref, dataset, (scene,))) for ref in ("O3+A", "O0+A", "O0"))
                     + f" | {' / '.join(str(levels.count(L)) for L in (0, 1, 2))} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", choices=("train", "anneal", "stack"))
    args = parser.parse_args(argv)
    if args.jobs:
        for job in smallest_first(args.jobs):
            print(*job)
    else:
        replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
