"""E024 / E025 / E026 summaries: the oracle allocations of per-anchor steps on trained Orbit-T (room).

Rewrites the results blocks of docs/experiments/E024_reco_oracle.md, E025_reco_lagrangian.md and
E026_reco_sources.md from outputs/E024/**/step_oracle.json, outputs/E025/**/step_lagrangian.json and
outputs/E026/**/step_sources.json:

- E024: S = the larger of the two R = 2 oracles' mean equal-PSNR savings over the six O3 runs (H24-A >= 5%,
  H24-B 2-5%, H24-0 < 2%); E025: S_L = the anchor Lagrangian oracle's mean saving (H25-A/B/0, same thresholds);
- E026: G_stream (one step per stream), G_pred = max over alpha of pred(alpha), G_region = max over (B, alpha) of the
  region code's net saving; Delta = max(G_pred, G_region) - G_stream (H26-S >= 2%, H26-0 < 2%);
- descriptive: the gain in dB at equal bits (independent of the slope), and the saving converted with the slope of
  the retrained curve instead (the arm's E013 curve, seed means: centred at lambda = 0.002, one-sided at the ends).

    python -m gsclab.analysis.reco_oracle
"""
import json
import math
from pathlib import Path

from ..paths import OUTPUTS, ROOT
from .baselines import replace_block

LAMBDAS = ("0.0006", "0.002", "0.008")
SEEDS = (0, 1)
ARMS = {"O3": "orbit_lmb{lam}_rotsteps_seed{seed}", "O0": "float_lmb{lam}_seed{seed}"}
SCENE = OUTPUTS / "E013" / "mipnerf360" / "room"
NOTES = {"E024": ROOT / "docs" / "experiments" / "E024_reco_oracle.md",
         "E025": ROOT / "docs" / "experiments" / "E025_reco_lagrangian.md",
         "E026": ROOT / "docs" / "experiments" / "E026_reco_sources.md"}
FILES = {"E024": "step_oracle.json", "E025": "step_lagrangian.json", "E026": "step_sources.json"}
POPULATION = [(lam, seed) for seed in SEEDS for lam in LAMBDAS]        # the six O3 runs that decide
DESCRIPTIVE = [(lam, 0) for lam in LAMBDAS]                             # O0, seed 0
LARGE, SMALL = 5.0, 2.0


def run_name(arm: str, lam: str, seed: int) -> str:
    return ARMS[arm].format(lam=lam, seed=seed)


def report(exp: str, arm: str, lam: str, seed: int) -> dict | None:
    path = OUTPUTS / exp / "E013" / "mipnerf360" / "room" / run_name(arm, lam, seed) / FILES[exp]
    return json.loads(path.read_text()) if path.exists() else None


def retrained_slopes(arm: str) -> dict:
    """{lambda: dB per ln(size)} of the arm's E013 curve on room (seed means)."""
    points = {}
    for lam in LAMBDAS:
        rows = []
        for seed in SEEDS:
            run = SCENE / run_name(arm, lam, seed)
            psnr = next(iter(json.loads((run / "results.json").read_text()).values()))["PSNR"]
            rows.append((math.log((run / "scene.bin").stat().st_size), psnr))
        points[lam] = tuple(sum(v) / len(v) for v in zip(*rows))
    slope = lambda a, b: (points[a][1] - points[b][1]) / (points[a][0] - points[b][0])
    return {"0.0006": slope("0.0006", "0.002"), "0.002": slope("0.0006", "0.008"), "0.008": slope("0.002", "0.008")}


def validated(r: dict) -> bool:
    v = r["validation"]
    return abs(v["psnr"] - v["reported_psnr"]) <= 0.01 and all(
        abs(s["model_bytes"] / s["actual_bytes"] - 1) <= 0.005 for s in v["streams"].values())


def pct(value: float) -> str:
    return f"{100 * value:+.2f}%"


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def level(value_pct: float) -> str:
    return "A（余地は大きい）" if value_pct >= LARGE else ("B（余地は中くらい）" if value_pct >= SMALL else "0（余地は小さい）")


def oracle_key(exp: str, oracle: dict) -> str:
    return oracle["granularity"] if exp == "E025" else f"α={oracle['alpha']:g}, R={oracle['range']:g}"


def run_rows(exp: str, arm: str, cases, slopes) -> tuple[list[str], dict]:
    """Table rows and {oracle: [(saving, retrained-slope saving)] over the complete runs}."""
    rows, savings = [], {}
    for lam, seed in cases:
        r = report(exp, arm, lam, seed)
        if r is None:
            rows.append(f"| {arm} | {lam} | {seed} | — | — | — |")
            continue
        check = "OK" if validated(r) else "**NG**"
        cells = []
        for o in r["oracles"]:
            key = oracle_key(exp, o)
            refit = 1.0 - math.exp(-o["d_psnr"] / slopes[arm][lam])
            savings.setdefault(key, []).append((o["equal_psnr_saving"], refit))
            extra = f"、高レートの予測 {pct(o['high_rate_saving'])}" if "high_rate_saving" in o else ""
            cells.append(f"{key}：{o['d_psnr']:+.4f} dB → {pct(o['equal_psnr_saving'])}（学習し直した傾きで {pct(refit)}{extra}）")
        rows.append(f"| {arm} | {lam} | {seed} | {check} | {r['uniform_slope_db_per_ln_size']:.3f} | " + "<br>".join(cells) + " |")
    return rows, savings


def table(exp: str) -> str:
    slopes = {arm: retrained_slopes(arm) for arm in ARMS}
    head = ["| 系 | λ | seed | 再現の確認 | 一様な曲線の傾き（dB / ln サイズ） | 理想の割り当て：同じビットでのΔPSNR → 同じPSNRでの節約 |",
            "|---|---|---|---|---|---|"]
    o3_rows, o3 = run_rows(exp, "O3", POPULATION, slopes)
    o0_rows, _ = run_rows(exp, "O0", DESCRIPTIVE, slopes)
    complete = sum(report(exp, "O3", lam, seed) is not None for lam, seed in POPULATION)
    lines = [f"### 集計（`python -m gsclab.analysis.reco_oracle` が自動生成。O3 {complete}/6 run）", "", *head, *o3_rows, *o0_rows, ""]
    for arm, values in slopes.items():
        lines.append(f"- 学習し直した曲線（E013の{arm}、seedの平均）の傾き：" + "、".join(f"λ={lam} {s:.3f}" for lam, s in values.items())
                     + " dB / ln サイズ（記述）")
    lines.append("")
    if complete < len(POPULATION):
        lines.append(f"- 判定：O3の6 runが揃ってから（事前規則）")
        return "\n".join(lines) + "\n\n"
    all_valid = all(validated(report(exp, "O3", lam, seed)) for lam, seed in POPULATION)
    means = {key: (100 * mean(s for s, _ in v), 100 * mean(r for _, r in v)) for key, v in o3.items()}
    lines.append("| 理想の割り当て | 同じPSNRでの節約（6 runの平均） | 学習し直した傾きで直した値（記述） |")
    lines.append("|---|---|---|")
    lines += [f"| {key} | {m:+.2f}% | {r:+.2f}% |" for key, (m, r) in means.items()]
    lines.append("")
    if exp == "E024":
        decisive = {key: m for key, (m, _) in means.items() if key.endswith("R=2")}
        best = max(decisive, key=decisive.get)
        value, name = decisive[best], "S"
    else:
        best, value, name = "anchor", means["anchor"][0], "S_L"
    rule = "H24" if exp == "E024" else "H25"
    if not all_valid:
        lines.append("- 判定：再現の確認に通らないrunがある。原因を直してから判定する（事前規則）")
    else:
        lines.append(f"- {name} = {value:+.2f}%（{best}）→ **{rule}-{level(value)}**")
    return "\n".join(lines) + "\n\n"


def sources_table() -> str:
    """E026: the stream control, the true-w ceiling, the decoder-side predictor and the region codes."""
    slopes = retrained_slopes("O3")
    reports = {(lam, seed): report("E026", "O3", lam, seed) for lam, seed in POPULATION}
    done = [r for r in reports.values() if r is not None]
    lines = [f"### 集計（`python -m gsclab.analysis.reco_oracle` が自動生成。O3 {len(done)}/6 run）", "",
             "| λ | seed | 再現の確認 | 一様な曲線の傾き | ridgeのR²（offset / Gaussのスケール / 特徴） | stream | w(0.25) / w(0.5) | pred(0.25) / pred(0.5) | 最良のregion（副情報を引いた値） |",
             "|---|---|---|---|---|---|---|---|---|"]
    names = None
    for (lam, seed), r in reports.items():
        if r is None:
            lines.append(f"| {lam} | {seed} | — | — | — | — | — | — | — |")
            continue
        v = {x["name"]: x for x in r["variants"]}
        names = list(v)
        region = max((x for x in r["variants"] if x["name"].startswith("region")), key=lambda x: x["net_saving"])
        r2 = " / ".join(f"{r['prediction_r2'][s]:.2f}" for s in ("offset", "gaussian_scaling", "feat"))
        lines.append(f"| {lam} | {seed} | {'OK' if validated(r) else '**NG**'} | {r['uniform_slope_db_per_ln_size']:.3f} | {r2} "
                     f"| {pct(v['stream']['equal_psnr_saving'])}（{v['stream']['d_psnr']:+.4f} dB） "
                     f"| {pct(v['w(0.25)']['equal_psnr_saving'])} / {pct(v['w(0.5)']['equal_psnr_saving'])} "
                     f"| {pct(v['pred(0.25)']['equal_psnr_saving'])} / {pct(v['pred(0.5)']['equal_psnr_saving'])} "
                     f"| {region['name']}：{pct(region['net_saving'])}（副情報 {region['side_bytes']:,.0f} B） |")
    lines.append("")
    if len(done) < len(POPULATION):
        lines.append("- 判定：O3の6 runが揃ってから（事前規則）")
        return "\n".join(lines) + "\n\n"
    def average(name, key="equal_psnr_saving"):
        return 100 * mean(next(x for x in r["variants"] if x["name"] == name)[key] for r in done)
    def refit(name):
        values = []
        for (lam, _), r in reports.items():
            x = next(x for x in r["variants"] if x["name"] == name)
            values.append(1.0 - math.exp(-x["d_psnr"] / slopes[lam]) - x["side_bytes"] / r["total_bytes"])
        return 100 * mean(values)
    lines.append("| 形 | 同じPSNRでの節約（6 runの平均、副情報を引いた値） | 学習し直した傾きで直した値（記述） |")
    lines.append("|---|---|---|")
    for name in names:
        lines.append(f"| {name} | {average(name, 'net_saving'):+.2f}% | {refit(name):+.2f}% |")
    lines.append("")
    g_stream = average("stream", "net_saving")
    g_pred = max(average(f"pred({a})", "net_saving") for a in ("0.25", "0.5"))
    g_region = max(average(n, "net_saving") for n in names if n.startswith("region"))
    delta = max(g_pred, g_region) - g_stream
    all_valid = all(validated(r) for r in done)
    if not all_valid:
        lines.append("- 判定：再現の確認に通らないrunがある。原因を直してから判定する（事前規則）")
    else:
        verdict = "H26-S（学習で試す価値がある）" if delta >= SMALL else "H26-0（試す価値がない）"
        lines.append(f"- G_stream = {g_stream:+.2f}%、G_pred = {g_pred:+.2f}%、G_region = {g_region:+.2f}% → "
                     f"Δ = {delta:+.2f}% → **{verdict}**")
        lines.append(f"- G_stream {'≥' if g_stream >= SMALL else '<'} 2%（ReCoとは別の記録）")
    return "\n".join(lines) + "\n\n"


def main():
    for exp, note in NOTES.items():
        replace_block(note, sources_table() if exp == "E026" else table(exp))
        print(f"updated {note.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
