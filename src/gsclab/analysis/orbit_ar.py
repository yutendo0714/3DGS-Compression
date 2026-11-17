"""E027 / E028 summaries: headroom of a channel-group AR prior in Orbit-T's coordinates (room, nothing trained).

Rewrites the results blocks of docs/experiments/E027_orbit_ar.md and E028_orbit_ar_hard.md from
outputs/E027/**/orbit_ar.json and outputs/E028/**/orbit_ar_hard.json: G_AR = the best variant's mean net saving
(bits saved minus the fp16 weights) over the six O3 runs; H27 / H28 if >= 2%.

    python -m gsclab.analysis.orbit_ar
"""
import json

from ..paths import OUTPUTS, ROOT
from .baselines import replace_block
from .reco_oracle import DESCRIPTIVE, POPULATION, mean, run_name

NOTES = {"E027": ROOT / "docs" / "experiments" / "E027_orbit_ar.md",
         "E028": ROOT / "docs" / "experiments" / "E028_orbit_ar_hard.md"}
FILES = {"E027": "orbit_ar.json", "E028": "orbit_ar_hard.json"}
THRESHOLD = 2.0


def report(exp: str, arm: str, lam: str, seed: int) -> dict | None:
    path = OUTPUTS / exp / "E013" / "mipnerf360" / "room" / run_name(arm, lam, seed) / FILES[exp]
    return json.loads(path.read_text()) if path.exists() else None


def validated(r: dict) -> bool:
    return abs(r["feat"]["model_bytes"] / r["feat"]["actual_bytes"] - 1) <= 0.005


def table(exp: str) -> str:
    first = next((r for arm, cases in (("O3", POPULATION), ("O0", DESCRIPTIVE)) for lam, seed in cases
                  if (r := report(exp, arm, lam, seed)) is not None), None)
    names = [v["name"] for v in first["variants"]] if first else []
    lines = ["### 集計（`python -m gsclab.analysis.orbit_ar` が自動生成）", "",
             "| 系 | λ | seed | 再現の確認 | 特徴のstream | " + " | ".join(names) + " |",
             "|---|---|---|---|---|" + "---|" * len(names)]
    o3 = {}
    for arm, cases in (("O3", POPULATION), ("O0", DESCRIPTIVE)):
        for lam, seed in cases:
            r = report(exp, arm, lam, seed)
            if r is None:
                lines.append(f"| {arm} | {lam} | {seed} | — | — | " + " | ".join("—" for _ in names) + " |")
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
        rule = "H27" if exp == "E027" else "H28"
        verdict = f"{rule}成立（学習で試す価値がある）" if means[best] >= THRESHOLD else f"{rule}不成立"
        lines.append(f"- G_AR{'' if exp == 'E027' else '′'} = {means[best]:+.2f}%（{best}）→ **{verdict}**")
    return "\n".join(lines) + "\n\n"


def main():
    for exp, note in NOTES.items():
        replace_block(note, table(exp))
        print(f"updated {note.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
