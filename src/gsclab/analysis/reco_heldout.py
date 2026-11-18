"""E029 summary: E026's per-anchor step headroom on the Orbit-T runs of the held-out scenes (E023).

Reads outputs/E029/E023/<dataset>/<scene>/orbit_lmb<lambda>_rotsteps_seed0/step_sources.json (written by
gsclab.probes.step_sources_heldout) and writes the results block of docs/experiments/E029_reco_heldout.md:

- one row per run: the validation, the uniform slope, the ridge R2, stream, w(alpha), pred(alpha), the best region;
- per dataset: every form's net saving averaged over each scene's three runs, then over the scenes; G_stream,
  G_pred = max over alpha of pred(alpha), G_region = max over (B, alpha) of region(B, alpha) and
  delta = max(G_pred, G_region) - G_stream. H29-M (mipnerf360) and H29-T (tandt): delta >= 2 %, decided once all of
  the dataset's runs exist and pass the validation;
- descriptive: per-scene delta (room beside them: E026's six runs, and the same six runs through E029's probe,
  i.e. the coder's bits and all six block sizes) and the values converted with the slopes of the retrained
  three-point O3 curve of each scene.

    python -m gsclab.analysis.reco_heldout
"""
import json
import math

from ..paths import OUTPUTS
from ..probes.step_sources_heldout import output_path
from .baselines import NOTES, replace_block
from .heldout import HELDOUT, LAMBDAS, run_dir
from .reco_oracle import POPULATION as ROOM_RUNS
from .reco_oracle import report as room_report
from .reco_oracle import validated

NOTE = NOTES / "E029_reco_heldout.md"
THRESHOLD = 2.0                                      # % of the whole file
RULES = {"mipnerf360": "H29-M", "tandt": "H29-T"}
STREAMS = ("offset", "gaussian_scaling", "feat")


def load(dataset: str, scene: str, lam: str) -> dict | None:
    path = output_path(run_dir(dataset, scene, "O3", lam))
    return json.loads(path.read_text()) if path.exists() else None


def room_e029(lam: str, seed: int) -> dict | None:
    """E029's probe on one of room's six O3 runs of E026 (descriptive)."""
    path = output_path(OUTPUTS / "E013" / "mipnerf360" / "room" / f"orbit_lmb{lam}_rotsteps_seed{seed}")
    return json.loads(path.read_text()) if path.exists() else None


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def variant(report: dict, name: str) -> dict:
    return next(x for x in report["variants"] if x["name"] == name)


def summarise(scene_reports: dict, value=lambda report, x: x["net_saving"]) -> dict:
    """{form: % saving}: `value` of every form averaged over each scene's runs, then over the scenes."""
    names = [x["name"] for x in next(iter(scene_reports.values()))[0]["variants"]]
    return {name: 100 * mean(mean(value(r, variant(r, name)) for r in reports) for reports in scene_reports.values())
            for name in names}


def decide(forms: dict) -> dict:
    """G_stream, G_pred, G_region (and its form) and delta from the averaged forms (in %)."""
    region = max((name for name in forms if name.startswith("region(")), key=forms.get)
    g_pred = max(value for name, value in forms.items() if name.startswith("pred("))
    return {"stream": forms["stream"], "pred": g_pred, "region": forms[region], "region_form": region,
            "delta": max(g_pred, forms[region]) - forms["stream"]}


def retrained_slopes(dataset: str, scene: str) -> dict | None:
    """{lambda: dB per ln(size)} of the scene's three-point O3 curve (E023, seed 0), or None before it exists."""
    points = {}
    for lam in LAMBDAS[dataset]:
        run = run_dir(dataset, scene, "O3", lam)
        if not (run / "results.json").exists():
            return None
        psnr = next(iter(json.loads((run / "results.json").read_text()).values()))["PSNR"]
        points[lam] = (math.log((run / "scene.bin").stat().st_size), psnr)
    high, mid, low = LAMBDAS[dataset]
    slope = lambda a, b: (points[a][1] - points[b][1]) / (points[a][0] - points[b][0])
    return {high: slope(high, mid), mid: slope(high, low), low: slope(mid, low)}


def refitted(slopes: dict):
    """A `value` for summarise(): the saving converted with the retrained slope of the report's lambda."""
    def value(report: dict, x: dict) -> float:
        lam = report["run"].split("_lmb")[1].split("_")[0]
        return 1.0 - math.exp(-x["d_psnr"] / slopes[report["run"]][lam]) - x["side_bytes"] / report["total_bytes"]
    return value


def run_row(dataset: str, scene: str, lam: str, r: dict | None) -> str:
    if r is None:
        return f"| {dataset} | {scene} | {lam} | — | — | — | — | — | — | — |"
    v = {x["name"]: x for x in r["variants"]}
    region = max((x for x in r["variants"] if x["name"].startswith("region")), key=lambda x: x["net_saving"])
    r2 = " / ".join(f"{r['prediction_r2'][s]:.2f}" for s in STREAMS)
    pct = lambda x: f"{100 * x:+.2f}%"
    return (f"| {dataset} | {scene} | {lam} | {'OK' if validated(r) else '**NG**'} | {r['uniform_slope_db_per_ln_size']:.3f} "
            f"| {r2} | {pct(v['stream']['net_saving'])} "
            f"| {pct(v['w(0.25)']['net_saving'])} / {pct(v['w(0.5)']['net_saving'])} "
            f"| {pct(v['pred(0.25)']['net_saving'])} / {pct(v['pred(0.5)']['net_saving'])} "
            f"| {region['name']}：{pct(region['net_saving'])}（副情報 {region['side_bytes']:,.0f} B） |")


def table() -> str:
    reports = {(dataset, scene, lam): load(dataset, scene, lam)
               for dataset, scenes in HELDOUT.items() for scene in scenes for lam in LAMBDAS[dataset]}
    done = sum(r is not None for r in reports.values())
    lines = [f"### 集計（`python -m gsclab.analysis.reco_heldout` が自動生成。O3 {done}/{len(reports)} run）", "",
             "| データセット | シーン | λ | 再現の確認 | 一様な曲線の傾き | ridgeのR²（offset / Gaussのスケール / 特徴） "
             "| stream | w(0.25) / w(0.5) | pred(0.25) / pred(0.5) | 最良のregion（副情報を引いた値） |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [run_row(*key, r) for key, r in reports.items()]
    lines.append("")
    lines.append("（どの値も、副情報を引いた、同じPSNRでのファイル全体の節約）")
    lines.append("")

    scene_rows, decisions = [], {}
    for dataset, scenes in HELDOUT.items():
        rule = RULES[dataset]
        complete = {scene: [reports[(dataset, scene, lam)] for lam in LAMBDAS[dataset]] for scene in scenes
                    if all(reports[(dataset, scene, lam)] is not None for lam in LAMBDAS[dataset])}
        for scene, rs in complete.items():
            d = decide(summarise({scene: rs}))
            scene_rows.append(f"| {dataset} | {scene} | {d['stream']:+.2f}% | {d['pred']:+.2f}% "
                              f"| {d['region_form']}：{d['region']:+.2f}% | {d['delta']:+.2f}% |")
        count = len(scenes) * len(LAMBDAS[dataset])
        lines.append(f"#### {dataset}（開発に使っていない{len(scenes)}シーン、seed 0、完了 "
                     f"{sum(reports[(dataset, s, lam)] is not None for s in scenes for lam in LAMBDAS[dataset])}/{count}）")
        lines.append("")
        if len(complete) < len(scenes):
            lines.append(f"- {rule}：{dataset}の{count} runが揃ってから（事前規則）")
            lines.append("")
            continue
        forms = summarise(complete)
        slopes = {r["run"]: retrained_slopes(dataset, scene) for scene, rs in complete.items() for r in rs}
        refit = summarise(complete, refitted(slopes))
        lines.append("| 形 | 節約（シーンの平均、副情報を引いた値） | 学習し直した傾きで直した値（記述） |")
        lines.append("|---|---|---|")
        lines += [f"| {name} | {value:+.2f}% | {refit[name]:+.2f}% |" for name, value in forms.items()]
        lines.append("")
        d = decide(forms)
        valid = all(validated(r) for rs in complete.values() for r in rs)
        if not valid:
            lines.append(f"- {rule}：再現の確認に通らないrunがある。原因を直してから判定する（事前規則）")
        else:
            decisions[dataset] = d
            lines.append(f"- G_stream = {d['stream']:+.2f}%、G_pred = {d['pred']:+.2f}%、G_region = {d['region']:+.2f}%"
                         f"（{d['region_form']}） → Δ = {d['delta']:+.2f}% → **{rule}"
                         f"{'成立' if d['delta'] >= THRESHOLD else '不成立'}**（Δ ≥ {THRESHOLD:g}%）")
            lines.append(f"- G_stream {'≥' if d['stream'] >= THRESHOLD else '<'} {THRESHOLD:g}%（ReCoとは別の記録）")
        lines.append("")

    room = [room_report("E026", "O3", lam, seed) for lam, seed in ROOM_RUNS]
    if all(r is not None for r in room):
        d = decide(summarise({"room": room}))
        scene_rows.append(f"| mipnerf360（開発、E026） | room（6 run） | {d['stream']:+.2f}% | {d['pred']:+.2f}% "
                          f"| {d['region_form']}：{d['region']:+.2f}% | {d['delta']:+.2f}% |")
    room = [room_e029(lam, seed) for lam, seed in ROOM_RUNS]
    if all(r is not None for r in room):
        d = decide(summarise({"room": room}))
        scene_rows.append(f"| mipnerf360（開発、E029の調査） | room（6 run{'' if all(map(validated, room)) else '、**再現の確認NG**'}） "
                          f"| {d['stream']:+.2f}% | {d['pred']:+.2f}% "
                          f"| {d['region_form']}：{d['region']:+.2f}% | {d['delta']:+.2f}% |")
    lines.append("シーンごと（記述。3 runの平均。roomは6 run：E026の値（厳密なガウスのビット、ブロックは8・16・32だけ）と、"
                 "同じ6 runをE029の調査（符号器のビット、ブロック6つ）で測った値）：")
    lines.append("")
    lines.append("| データセット | シーン | stream | 最良のpred | 最良のregion | Δ |")
    lines.append("|---|---|---|---|---|---|")
    lines += scene_rows
    lines.append("")

    if len(decisions) == len(HELDOUT):
        passed = [RULES[k] for k, d in decisions.items() if d["delta"] >= THRESHOLD]
        if passed:
            forms = "、".join(f"{k}：{'予測の形' if d['pred'] >= d['region'] else '領域コードの形（' + d['region_form'] + '）'}"
                             for k, d in decisions.items() if d["delta"] >= THRESHOLD)
            lines.append(f"- 判定：**{'・'.join(passed)}成立** → 成立したデータセットで、ReCo-S2の学習の実験を別のノートで設計する（{forms}）")
        else:
            lines.append("- 判定：**H29-M・H29-Tとも不成立** → roomと開発に使っていない9シーンで、復号器が実現できる"
                         "anchorごとのステップの割り当ては2%に届かない。ReCoのステップの方向は閉じたまま")
    else:
        lines.append("- 判定：両方のデータセットが揃ってから")
    return "\n".join(lines) + "\n\n"


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE}")


if __name__ == "__main__":
    main()
