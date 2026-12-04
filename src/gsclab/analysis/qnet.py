"""E058 (docs/experiments/E058_quantised_networks.md): E052's A stage on O3's 18 development runs with the sent
networks quantised (gsclab.models.cosa_orbit_qnet: QN8 8-bit, QN4 4-bit integer weights with fp16 row scales,
trained with fake quantisation), against the same A stage with fp16 networks (E053's O3, the same sources, seeds
and recipe). Lists the queue's jobs and writes the note's results block with the verdicts:
  H58-8 / H58-4: the arm vs O3 + A over the 18 points, matched size (k: O3 + A's curve of the scene and seed),
    mean > 2 SE and the mean stays > 0 without any one point (two_seeds.noise_aware); and the PSNR, SSIM and LPIPS
    BD-rates of the average curves (both seeds, 3 scenes) <= 0.

    python -m gsclab.analysis.qnet           # write the results block
    python -m gsclab.analysis.qnet --jobs    # the queue's jobs: arm scene lambda seed source output
"""
import argparse
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd, point
from .rd import bd_psnr

NOTE = NOTES / "E058_quantised_networks.md"
EXP = "E058"
ARMS = {"QN8": 8, "QN4": 4}
SCENES, LAMBDAS = ts.SCENES, ts.LAMBDAS[ts.DATASET]
QUEUE_LAMBDAS = ("0.002", "0.008", "0.0006")
STREAMS = ("entropy_model", "render_mlp", "feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent",
           "offset_mask", "geom")


def source(scene: str, lam: str, seed: int):
    return OUTPUTS / ("E023" if seed == 0 else "E039") / ts.DATASET / scene / f"orbit_lmb{lam}_rotsteps_seed{seed}"


def reference(scene: str, lam: str, seed: int):
    return OUTPUTS / "E053" / ts.DATASET / scene / f"orbit_lmb{lam}_rotsteps_seed{seed}_anneal"


def run(arm: str, scene: str, lam: str, seed: int):
    return OUTPUTS / EXP / ts.DATASET / scene / f"orbit_lmb{lam}_rotsteps_seed{seed}_qnet{ARMS[arm]}"


def jobs(arms=tuple(ARMS)) -> list:
    out = []
    for arm in arms:
        for lam in QUEUE_LAMBDAS:
            for scene in SCENES:
                for seed in ts.SEEDS:
                    src = source(scene, lam, seed)
                    if (src / "results.json").exists():
                        out.append((arm, scene, lam, seed, src, run(arm, scene, lam, seed)))
    return out


def curve(path_of, scene: str, seed: int) -> list | None:
    points = [point(path_of(scene, lam, seed)) for lam in LAMBDAS]
    return None if any(p is None for p in points) else points


def paired(arm: str) -> dict | None:
    values = []
    for scene in SCENES:
        for seed in ts.SEEDS:
            test = curve(lambda s, l, e: run(arm, s, l, e), scene, seed)
            ref = curve(reference, scene, seed)
            if test is None or ref is None:
                return None
            values += ts.matched_differences(test, ref)
    return {**ts.summarise(values), "values": values}


def average(path_of) -> list | None:
    curves = [curve(path_of, s, seed) for s in SCENES for seed in ts.SEEDS]
    if any(c is None for c in curves):
        return None
    return [{k: float(np.mean([c[j][k] for c in curves])) for k in ("bytes", *METRICS)} for j in range(len(LAMBDAS))]


def verdict(arm: str) -> dict | None:
    p = paired(arm)
    test, ref = average(lambda s, l, e: run(arm, s, l, e)), average(reference)
    if p is None or test is None or ref is None:
        return None
    bd = {m: metric_bd(ref, test, m) for m in METRICS}
    psnr_db = bd_psnr([q["bytes"] for q in ref], [q["PSNR"] for q in ref], [q["bytes"] for q in test],
                      [q["PSNR"] for q in test])
    quality = all(bd[m] is not None and bd[m] <= 0 for m in METRICS)
    return {"paired": p, "bd": bd, "bd_psnr": psnr_db, "noise_aware": ts.noise_aware(p),
            "holds": ts.noise_aware(p) and quality}


def done(arm: str) -> int:
    return sum((run(arm, s, l, e) / "results.json").exists() for s in SCENES for l in LAMBDAS for e in ts.SEEDS)


def point_rows(arm: str) -> list[str]:
    lines = ["| シーン | λ | seed | O3 ＋ A：PSNR / MB | この系：PSNR / MB | PSNRの差 | サイズの差 | ネットワーク（KB） | 同じサイズでの差 dB | W&B |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for lam in LAMBDAS:
        for scene in SCENES:
            for seed in ts.SEEDS:
                t, r = point(run(arm, scene, lam, seed)), point(reference(scene, lam, seed))
                if t is None or r is None:
                    continue
                ref_curve = curve(reference, scene, seed)
                k = ts.slopes(ref_curve)[LAMBDAS.index(lam)] if ref_curve else float("nan")
                matched = (t["PSNR"] - r["PSNR"]) - k * np.log(t["bytes"] / r["bytes"])
                lt = json.loads((run(arm, scene, lam, seed) / "ledger.json").read_text())
                lr = json.loads((reference(scene, lam, seed) / "ledger.json").read_text())
                nets = lambda l: (l["entropy_model"] + l["render_mlp"]) / 1e3          # noqa: E731
                launch = json.loads((run(arm, scene, lam, seed) / "launch.json").read_text())
                url = launch.get("wandb", {}).get("url", "")
                lines.append(f"| {scene} | {lam} | {seed} | {r['PSNR']:.3f} / {r['bytes'] / 1e6:.3f} | "
                             f"{t['PSNR']:.3f} / {t['bytes'] / 1e6:.3f} | {t['PSNR'] - r['PSNR']:+.3f} | "
                             f"{100 * (t['bytes'] / r['bytes'] - 1):+.2f}% | {nets(lr):.1f} → {nets(lt):.1f} | "
                             f"{matched:+.3f} | {f'[run]({url})' if url else ''} |")
    return lines


def streams(arm: str) -> str:
    diffs = {s: [] for s in STREAMS}
    for scene in SCENES:
        for lam in LAMBDAS:
            for seed in ts.SEEDS:
                t, r = run(arm, scene, lam, seed) / "ledger.json", reference(scene, lam, seed) / "ledger.json"
                if t.exists() and r.exists():
                    lt, lr = json.loads(t.read_text()), json.loads(r.read_text())
                    for s in STREAMS:
                        diffs[s].append((lt[s] - lr[s]) / 1e3)
    if not diffs[STREAMS[0]]:
        return "—"
    return " / ".join(f"{np.mean(v):+.1f}" for v in diffs.values())


def block() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.qnet` が自動生成。比べる相手はE053のO3 ＋ A）", "",
             "runの数：" + "、".join(f"{a} {done(a)}/18" for a in ARMS), ""]
    for arm, bits in ARMS.items():
        lines += [f"#### {arm}（{bits}ビット）", ""] + point_rows(arm)
        lines += ["", f"- streamの差の平均（{' / '.join(STREAMS)}、KB）：{streams(arm)}"]
        v = verdict(arm)
        if v is None:
            lines += [f"- H58-{bits}：18本が揃ってから判定する。", ""]
            continue
        p = v["paired"]
        bd = "、".join(f"{m} {v['bd'][m]:+.2f}%" for m in METRICS)
        lines += [f"- **H58-{bits}：{'成立' if v['holds'] else '不成立'}**（同じサイズでの差 {p['mean']:+.4f} ± {p['se']:.4f} dB、"
                  f"{p['positive']}/{p['n']}が正、drop-oneの最小 {p['drop_one_min']:+.4f}、雑音を見る条件："
                  f"{'満たす' if v['noise_aware'] else '満たさない'}。平均の曲線のBD-rate：{bd}。BD-PSNR {v['bd_psnr']:+.4f} dB）", ""]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true")
    parser.add_argument("--arms", default=",".join(ARMS))
    args = parser.parse_args(argv)
    if args.jobs:
        for arm, scene, lam, seed, src, out in jobs(tuple(args.arms.split(","))):
            print(arm, scene, lam, seed, src.relative_to(ROOT), out.relative_to(ROOT))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
