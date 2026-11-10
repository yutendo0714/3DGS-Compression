"""E018 tables (Orbit-T + ReCo-T in one codec) on playroom.

Arms: O0 and O3 (E012, 3 seeds), R1 (E016, 2 seeds) and OR = O3's gauge + R1's region codes
(E018, 2 seeds). H18 (ReCo-T adds on top of Orbit-T) is OR vs O3 under the rule of H14-H17, decided
as soon as OR's six runs exist; OR vs O0 and OR vs R1 are descriptive (own bootstrap stream), as are
the stream shares, the code usage and the number of live anchor-latent channels.
Rules: docs/experiments/E018_orbit_reco.md.

    python -m gsclab.analysis.orbit_reco
"""
import json

import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_replicates import run_dir as e012_dir
from .orbit_training import LAMBDAS, SCENE, point
from . import reco_training as e016
from . import set_training as e014

NOTE = NOTES / "E018_orbit_reco.md"
SEEDS = {"O0": (0, 1, 2), "O3": (0, 1, 2), "R1": (0, 1), "OR": (0, 1)}
STREAMS = ("anchor_latent", "feat", "offset", "gaussian_scaling", "reco_codes")
LIVE_CHANNEL_BYTES = 2000      # an anchor-latent channel with a smaller stream has collapsed (E016's conclusion)


def run_dir(arm: str, lam: str, seed: int):
    if arm in ("O0", "O3"):
        return e012_dir(arm, lam, seed)
    if arm == "R1":
        return e016.run_dir("R1", lam, seed)
    return OUTPUTS / "E018" / SCENE[0] / SCENE[1] / f"orbit_reco_lmb{lam}_rotsteps_regions_seed{seed}"


def cells() -> dict:
    return {(arm, lam): [point(run_dir(arm, lam, s)) for s in SEEDS[arm]] for arm in SEEDS for lam in LAMBDAS}


def ledger(run) -> dict:
    return json.loads((run["dir"] / "ledger.json").read_text())


def live_channels(run) -> int:
    parts = ledger(run)
    return sum(value >= LIVE_CHANNEL_BYTES for name, value in parts.items()
               if name.startswith("anchor_latent_") and name[len("anchor_latent_"):].isdigit())


def stream_rows(data) -> list[str]:
    lines = ["| λ | 系 | " + " | ".join(f"{s} %" for s in STREAMS) + " | 生きたlatentのチャネル（seedごと） |",
             "|---|---|" + "---|" * (len(STREAMS) + 1)]
    for lam in LAMBDAS:
        for arm in SEEDS:
            runs = [r for r in data[(arm, lam)] if r]
            if not runs:
                continue
            ledgers = [ledger(r) for r in runs]
            share = lambda k: np.mean([100 * l.get(k, 0) / l["total"] for l in ledgers])
            lines.append(f"| {lam} | {arm} | " + " | ".join(f"{share(s):.2f}" for s in STREAMS)
                         + f" | {[live_channels(r) for r in runs]} |")
    return lines + [""]


def done(data, arm) -> bool:
    return all(r is not None for lam in LAMBDAS for r in data[(arm, lam)])


def table() -> str:
    data = cells()
    lines = ["### 集計（`python -m gsclab.analysis.orbit_reco` が自動生成）", ""]
    lines += e014.arm_rows(data, SEEDS, SEEDS)
    lines += ["streamの割合（全体に対する%、seed平均）と、生きたlatentのチャネルの数"
              f"（streamが{LIVE_CHANNEL_BYTES:,} B以上）：", ""] + stream_rows(data)
    usage = [(lam, seed, e016.code_usage(r)) for lam in LAMBDAS for seed, r in zip(SEEDS["OR"], data[("OR", lam)]) if r]
    if usage:
        lines += ["コードの使われ方（OR、levelごと、送られるブロックについて：ブロック数／0でないシンボルの割合／学習したσ／streamのバイト数）：", ""]
        for lam, seed, u in usage:
            if u:
                lines.append(f"- λ={lam} seed {seed}：" + "；".join(
                    f"level {i}：{lv['blocks']:,}ブロック、{100 * lv['nonzero']:.1f}%、σ={lv['sigma']}、{lv['bytes']:,} B"
                    for i, lv in enumerate(u["levels"])))
        lines.append("")
    if not done(data, "OR"):
        return "\n".join(lines + ["- H18：ORの6 runが揃ってから（事前規則）", ""]) + "\n"
    header = ["| 比較 | PSNR（5〜95%） | SSIM（5〜95%） | LPIPS（5〜95%） |", "|---|---|---|---|"]
    bd, q = e014.compare(data, "OR", "O3", SEEDS, np.random.default_rng(0))
    h18, small = e014.set_rule(bd, q)
    lines += header + [e014.comparison_row("OR vs O3", bd, q), "",
                       f"- H18（OR vs O3：PSNR BD ≤ −5%、その95パーセンタイル < 0、SSIM・LPIPS ≤ 0）：{'成立' if h18 else '不成立'}",
                       "- 判定：" + ("**ReCo-TはOrbit-Tの上に得を足す → 組み合わせ（OR）をG3の候補へ**" if h18 else
                                    "**Orbit-Tの上の小さい改善**（ORを候補として記録）" if small else
                                    "**ReCo-Tの得はOrbit-Tの得と重なる**（次のReCoは、Orbit-Tが触らないstreamを狙う）"), ""]
    rng = np.random.default_rng(1)
    lines += ["記述（判定には使わない）：", ""] + header
    for test, ref in (("OR", "O0"), ("OR", "R1")):
        lines.append(e014.comparison_row(f"{test} vs {ref}", *e014.compare(data, test, ref, SEEDS, rng)))
    return "\n".join(lines + [""]) + "\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
