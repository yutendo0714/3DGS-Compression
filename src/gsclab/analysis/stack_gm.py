"""E066 (docs/experiments/E066_stack_on_gm.md): the training-free container (gsclab.stack_recode --head p3 --exp E066,
outputs/E066/) on E053's O3 and GM A stages, as the note's results block:
  - R1, per arm: the stack vs the run's own container (k: the own container's curve of the scene and seed), over the
    18 points; the average curves' BD-rates;
  - R2: GM + stack vs O3 + stack (k: O3 + stack's curve), beside GM vs O3 with their own containers (E053's reading);
  - R3: per point, R2's difference minus GM vs O3's (the overlap of GM's gain and the container's);
  - H66 (pre-registered): R2 is a visible difference over the 18 points (mean > 2 SE, drop-one min > 0), the average
    curves' BD-rate PSNR < 0 and SSIM, LPIPS <= 0, and all 36 containers pass their checks.
Descriptive: the chosen L, the streams' bytes (stack - own container), the equal-bit gains, GM + stack vs O3's own.

    python -m gsclab.analysis.stack_gm
    python -m gsclab.analysis.stack_gm --jobs      # the runs, in the probe's order
"""
import argparse
import json

import numpy as np

from ..paths import OUTPUTS
from . import anneal_all as aa
from . import two_seeds as ts
from .baselines import NOTES, replace_block
from .orbit_training import METRICS, metric_bd
from .rd import bd_psnr

NOTE = NOTES / "E066_stack_on_gm.md"
EXP = "E066"
ARMS = ("O3", "GM")
SCENES, LAMBDAS = ts.SCENES, ts.LAMBDAS[ts.DATASET]
OWN, STACK = "o3", "stack"                       # the report's keys: the run's own container (scene.bin), the stack
STREAMS = ("feat", "offset", "gaussian_scaling", "position_scaling", "anchor_latent", "offset_mask", "geom")


def jobs():
    """The probe's order: lambda 0.002, 0.008, 0.0006 x scene x seed, O3 then GM (the pairs complete early)."""
    for lam in aa.QUEUE_LAMBDAS:
        for scene in SCENES:
            for seed in ts.SEEDS:
                for arm in ARMS:
                    yield aa.annealed(arm, scene, lam, seed)


def report_of(run) -> dict | None:
    path = OUTPUTS / EXP / run.resolve().relative_to(OUTPUTS.resolve()) / "stack_recode.json"
    return json.loads(path.read_text()) if path.exists() else None


def reports(arm: str) -> dict:
    return {(scene, lam, seed): report_of(aa.annealed(arm, scene, lam, seed))
            for scene in SCENES for lam in LAMBDAS for seed in ts.SEEDS}


def curve(arm: str, scene: str, seed: int, which: str) -> list | None:
    rs = [report_of(aa.annealed(arm, scene, lam, seed)) for lam in LAMBDAS]
    if any(r is None for r in rs):
        return None
    return [{"bytes": r[which]["bytes"], **{m: r[which][m] for m in METRICS}} for r in rs]


def paired(test: tuple, ref: tuple, seeds=ts.SEEDS) -> dict | None:
    """(arm, which) against (arm, which): the matched differences of every scene and seed (k: ref's curve)."""
    values = []
    for scene in SCENES:
        for seed in seeds:
            t, r = curve(*test[:1], scene, seed, test[1]), curve(*ref[:1], scene, seed, ref[1])
            if t is None or r is None:
                return None
            values += ts.matched_differences(t, r)
    return {**ts.summarise(values), "values": values}


def average(arm: str, which: str) -> list | None:
    cs = [curve(arm, scene, seed, which) for scene in SCENES for seed in ts.SEEDS]
    if any(c is None for c in cs):
        return None
    return [{k: float(np.mean([c[j][k] for c in cs])) for k in ("bytes", *METRICS)} for j in range(len(LAMBDAS))]


def bd(test: tuple, ref: tuple) -> dict:
    r, t = average(*ref), average(*test)
    out = {m: metric_bd(r, t, m) for m in METRICS}
    out["BD-PSNR"] = bd_psnr([q["bytes"] for q in r], [q["PSNR"] for q in r], [q["bytes"] for q in t],
                             [q["PSNR"] for q in t])
    return out


def bd_text(b: dict) -> str:
    return " / ".join(f"{b[m]:+.2f}%" for m in METRICS) + f"、BD-PSNR {b['BD-PSNR']:+.4f} dB"


def summary_text(p: dict) -> str:
    return (f"{p['mean']:+.4f} ± {p['se']:.4f} dB（{p['positive']}/{p['n']}が正、drop-oneの最小 {p['drop_one_min']:+.4f}"
            f"{'、見える差' if ts.noise_aware(p) else ''}）")


def run_rows() -> list[str]:
    lines = ["| シーン | λ | seed | 系 | L | 元の容器：PSNR / B | stack：PSNR / B | stack − 元：PSNR / サイズ | "
             "同じビット：ReCo-P | 確認 | W&B |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lam in aa.QUEUE_LAMBDAS:
        for scene in SCENES:
            for seed in ts.SEEDS:
                for arm in ARMS:
                    r = report_of(aa.annealed(arm, scene, lam, seed))
                    if r is None:
                        continue
                    own, stack, eq = r[OWN], r[STACK], r["equal_bits"]
                    link = f"[run]({r['wandb']['url']})" if "wandb" in r else ""
                    lines.append(
                        f"| {scene} | {lam} | {seed} | {arm} | {r['levels']} | {own['PSNR']:.3f} / {own['bytes']:,} | "
                        f"{stack['PSNR']:.3f} / {stack['bytes']:,} | {stack['PSNR'] - own['PSNR']:+.4f} / "
                        f"{100 * (stack['bytes'] / own['bytes'] - 1):+.3f}% | {eq['psnr_stack'] - eq['psnr_zero']:+.4f} | "
                        f"{'OK' if r['all_ok'] else '失敗'} | {link} |")
    return lines


def decomposition_rows(r2: dict, own: dict) -> list[str]:
    """Descriptive (written after the results): R1 split into the side (E059's snap with E057's and E056's coders; k:
    the own container's curve) and ReCo-P on top of it (stack vs side; k: the side's curve), GM - O3 per part, and the
    per-point table of R2, E053's reading and R3 with each arm's side part."""
    parts = {arm: (paired((arm, "side"), (arm, OWN)), paired((arm, STACK), (arm, "side"))) for arm in ARMS}
    lines = ["", "R1の内訳（記述。結果を見た後に足した読み）：sideは寄せ ＋ E057の座標 ＋ E056のmaskの容器、ReCo-Pはstack vs side：", "",
             "| 部分 | O3 | GM | GM − O3（点ごと） |", "|---|---|---|---|"]
    for i, name in enumerate(("side vs 元の容器（kは元の容器の曲線）", "stack vs side（ReCo-P。kはsideの曲線）")):
        gap = ts.summarise(np.asarray(parts["GM"][i]["values"]) - np.asarray(parts["O3"][i]["values"]))
        lines.append(f"| {name} | {summary_text(parts['O3'][i])} | {summary_text(parts['GM'][i])} | "
                     f"{gap['mean']:+.4f} ± {gap['se']:.4f} dB（{gap['positive']}/{gap['n']}が正） |")
    lines += ["", "点ごと（記述）：", "", "| シーン | seed | λ | R2 | E053の読み | R3 | side vs 元の容器：O3 / GM |", "|---|---|---|---|---|---|---|"]
    i = 0
    for scene in SCENES:
        for seed in ts.SEEDS:
            for lam in LAMBDAS:
                lines.append(f"| {scene} | {seed} | {lam} | {r2['values'][i]:+.4f} | {own['values'][i]:+.4f} | "
                             f"{r2['values'][i] - own['values'][i]:+.4f} | {parts['O3'][0]['values'][i]:+.4f} / "
                             f"{parts['GM'][0]['values'][i]:+.4f} |")
                i += 1
    largest = np.argsort(own["values"])[-2:]
    lines += ["", f"- E053の読みの大きい2点（{', '.join(f'{SCENES[j // 6]} seed {j // 3 % 2} λ{LAMBDAS[j % 3]}' for j in sorted(largest))}）"
              f"を除いた平均（記述）：R2 {np.delete(r2['values'], largest).mean():+.4f} dB、"
              f"E053の読み {np.delete(own['values'], largest).mean():+.4f} dB"]
    return lines


def block() -> str:
    done = {arm: {k: r for k, r in reports(arm).items() if r is not None} for arm in ARMS}
    lines = ["### 集計（`python -m gsclab.analysis.stack_gm` が自動生成）", "",
             f"runの数：O3 {len(done['O3'])}/18、GM {len(done['GM'])}/18", ""]
    lines += run_rows()
    if any(len(done[arm]) < 18 for arm in ARMS):
        return "\n".join(lines + ["", "- 読み：36本が揃ってから。"]) + "\n"
    lines += ["", "R1（容器の得、系ごと。stack vs 元の容器、kは元の容器の曲線）：", "",
              "| 系 | 同じサイズでの差（18点） | 平均の曲線のBD-rate PSNR / SSIM / LPIPS | 選ばれたL（0 / 1 / 2） | 同じビットでのReCo-Pの得 |",
              "|---|---|---|---|---|"]
    for arm in ARMS:
        rs = list(done[arm].values())
        levels = [sum(r["levels"] == L for r in rs) for L in (0, 1, 2)]
        gain = np.mean([r["equal_bits"]["psnr_stack"] - r["equal_bits"]["psnr_zero"] for r in rs])
        lines.append(f"| {arm} | {summary_text(paired((arm, STACK), (arm, OWN)))} | {bd_text(bd((arm, STACK), (arm, OWN)))} | "
                     f"{' / '.join(map(str, levels))} | {gain:+.4f} dB |")
    r2 = paired(("GM", STACK), ("O3", STACK))
    own = paired(("GM", OWN), ("O3", OWN))
    b2 = bd(("GM", STACK), ("O3", STACK))
    gap = ts.summarise(np.asarray(r2["values"]) - np.asarray(own["values"]))
    lines += ["", "R2・R3（GMの得。kはO3の、同じ容器の曲線）：", "",
              "| 比べ | 同じサイズでの差（18点） | 平均の曲線のBD-rate PSNR / SSIM / LPIPS |", "|---|---|---|",
              f"| GM ＋ stack vs O3 ＋ stack（R2） | {summary_text(r2)} | {bd_text(b2)} |",
              f"| GM vs O3（元の容器どうし。E053の読み） | {summary_text(own)} | {bd_text(bd(('GM', OWN), ('O3', OWN)))} |",
              f"| R3：R2 − 元の容器どうし（点ごと） | {gap['mean']:+.4f} ± {gap['se']:.4f} dB（{gap['positive']}/{gap['n']}が正） | — |",
              f"| 参考：GM ＋ stack vs O3（元の容器） | {summary_text(paired(('GM', STACK), ('O3', OWN)))} | "
              f"{bd_text(bd(('GM', STACK), ('O3', OWN)))} |"]
    lines += decomposition_rows(r2, own)
    lines += ["", "streamごとのバイトの差（stack − 元の容器、18本の平均、KB）：", "",
              "| 系 | " + " | ".join(STREAMS) + " | mask_head | ファイル全体 |", "|---|" + "---|" * (len(STREAMS) + 2)]
    for arm in ARMS:
        rs = list(done[arm].values())
        own_ledgers = [json.loads((aa.annealed(arm, *k) / "ledger.json").read_text()) for k in done[arm]]
        cells = [np.mean([r["ledger"].get(s, 0) - o.get(s, 0) for r, o in zip(rs, own_ledgers)]) / 1e3 for s in STREAMS]
        head = np.mean([r["ledger"].get("mask_head", 0) for r in rs]) / 1e3
        total = np.mean([r["ledger"]["total"] - o["total"] for r, o in zip(rs, own_ledgers)]) / 1e3
        lines.append(f"| {arm} | " + " | ".join(f"{c:+.1f}" for c in cells) + f" | +{head:.1f} | {total:+.1f} |")
    checks = all(r["all_ok"] for arm in ARMS for r in done[arm].values())
    h66 = ts.noise_aware(r2) and b2["PSNR"] < 0 and b2["SSIM"] <= 0 and b2["LPIPS"] <= 0 and checks
    lines += ["", f"- H66の条件：R2の見える差 {'○' if ts.noise_aware(r2) else '×'}、BD-rate PSNR < 0 "
              f"{'○' if b2['PSNR'] < 0 else '×'}、SSIM ≤ 0 {'○' if b2['SSIM'] <= 0 else '×'}、LPIPS ≤ 0 "
              f"{'○' if b2['LPIPS'] <= 0 else '×'}、36本の確認 {'○' if checks else '×'} → "
              f"**{'成立' if h66 else '不成立'}**（規則の自動の当てはめ。判定は結論に書く）"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", action="store_true")
    args = parser.parse_args(argv)
    if args.jobs:
        for run in jobs():
            print(run.relative_to(OUTPUTS.parent))
        return 0
    replace_block(NOTE, block())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
