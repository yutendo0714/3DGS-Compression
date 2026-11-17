"""E027 summary: headroom of a channel-group AR prior in Orbit-T's coordinates (room, nothing trained).

Rewrites the results block of docs/experiments/E027_orbit_ar.md from outputs/E027/**/orbit_ar.json:
G_AR = the best variant's mean net saving (bits saved minus the fp16 weights) over the six O3 runs; H27 if >= 2%.

    python -m gsclab.analysis.orbit_ar
"""
import json

from ..paths import OUTPUTS, ROOT
from .baselines import replace_block
from .reco_oracle import DESCRIPTIVE, POPULATION, mean, run_name

NOTE = ROOT / "docs" / "experiments" / "E027_orbit_ar.md"
THRESHOLD = 2.0


def report(arm: str, lam: str, seed: int) -> dict | None:
    path = OUTPUTS / "E027" / "E013" / "mipnerf360" / "room" / run_name(arm, lam, seed) / "orbit_ar.json"
    return json.loads(path.read_text()) if path.exists() else None


def validated(r: dict) -> bool:
    return abs(r["feat"]["model_bytes"] / r["feat"]["actual_bytes"] - 1) <= 0.005


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.orbit_ar` が自動生成）", "",
             "| 系 | λ | seed | 再現の確認 | 特徴のstream | linear | mlp32 | mlp32_scale |", "|---|---|---|---|---|---|---|---|"]
    o3 = {}
    for arm, cases in (("O3", POPULATION), ("O0", DESCRIPTIVE)):
        for lam, seed in cases:
            r = report(arm, lam, seed)
            if r is None:
                lines.append(f"| {arm} | {lam} | {seed} | — | — | — | — | — |")
                continue
            if arm == "O3":
                o3[(lam, seed)] = r
            cells = [f"{100 * v['net_saving']:+.2f}%（特徴の{100 * v['feat_saving']:.1f}%減、重み {v['weight_bytes']:,} B）"
                     for v in r["variants"]]
            lines.append(f"| {arm} | {lam} | {seed} | {'OK' if validated(r) else '**NG**'} "
                         f"| {r['feat']['actual_bytes']:,} B | " + " | ".join(cells) + " |")
    lines.append("")
    if len(o3) < len(POPULATION):
        lines.append(f"- 判定：O3の6 runが揃ってから（事前規則。{len(o3)}/6）")
        return "\n".join(lines) + "\n\n"
    names = [v["name"] for v in next(iter(o3.values()))["variants"]]
    means = {name: 100 * mean(next(v for v in r["variants"] if v["name"] == name)["net_saving"] for r in o3.values())
             for name in names}
    lines.append("| 系 | 正味の節約（O3の6 runの平均） |")
    lines.append("|---|---|")
    lines += [f"| {name} | {value:+.2f}% |" for name, value in means.items()]
    lines.append("")
    best = max(means, key=means.get)
    if not all(validated(r) for r in o3.values()):
        lines.append("- 判定：再現の確認に通らないrunがある。原因を直してから判定する（事前規則）")
    else:
        verdict = "H27成立（学習で試す価値がある）" if means[best] >= THRESHOLD else "H27不成立"
        lines.append(f"- G_AR = {means[best]:+.2f}%（{best}）→ **{verdict}**")
    return "\n".join(lines) + "\n\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
