"""E023 tables (Orbit-T on the scenes not used to develop it, float codec).

Held-out scenes: mipnerf360 bicycle, bonsai, counter, flowers, kitchen, stump, treehill and tandt train,
truck; one seed (0), three rates per dataset, O0 (official float) and O3 (Orbit-T, rotation + channel steps).
Each dataset is judged on its average curve (at every λ the mean size and the mean PSNR / SSIM / LPIPS over
its held-out scenes, as RD tables of the literature average a dataset), BD-rate O3 vs O0 by PCHIP over the
common interval. The interval is a bootstrap over the dataset's scenes (descriptive). H23-M (mipnerf360) and
H23-T (tandt) are decided once all of that dataset's runs exist. The scenes used during development (playroom,
drjohnson, room, garden; E012/E013, seed means) are added in a descriptive table of all 13 scenes.
Rules: docs/experiments/E023_orbit_heldout.md.

    python -m gsclab.analysis.heldout
"""
import numpy as np

from ..paths import OUTPUTS, ROOT
from .baselines import NOTES, replace_block
from .orbit_g3 import run_dir as e013_dir
from .orbit_replicates import run_dir as e012_dir
from .orbit_training import METRICS, metric_bd, point

NOTE = NOTES / "E023_orbit_heldout.md"
EXP = "E023"
HELDOUT = {"mipnerf360": ("bicycle", "bonsai", "counter", "flowers", "kitchen", "stump", "treehill"),
           "tandt": ("train", "truck")}
DEVELOPMENT = {"mipnerf360": ("room", "garden"), "deep_blending": ("playroom", "drjohnson")}
LAMBDAS = {"mipnerf360": ("0.0006", "0.002", "0.008"), "tandt": ("0.001", "0.004", "0.016"),
           "deep_blending": ("0.001", "0.004", "0.016")}
ARMS = {"O0": ("float", ""), "O3": ("orbit", "_rotsteps")}
ORBIT_OVERRIDES = ("model.orbit_rotation=true", "model.orbit_channel_steps=true")
SEED = 0
H23_PCT = -5.0
SMALL_PCT = -2.0
DRAWS = 2000
RULES = {"mipnerf360": ("H23-M", 0), "tandt": ("H23-T", 1)}       # label, bootstrap stream


def run_dir(dataset: str, scene: str, arm: str, lam: str):
    variant, suffix = ARMS[arm]
    return OUTPUTS / EXP / dataset / scene / f"{variant}_lmb{lam}{suffix}_seed{SEED}"


def development_runs(dataset: str, scene: str, arm: str, lam: str) -> list:
    """The development scenes' finished runs (all seeds) at one point."""
    if scene == "playroom":
        paths = [e012_dir(arm, lam, s) for s in (0, 1, 2)]
    else:
        paths = [e013_dir(dataset, scene, arm, lam, s) for s in (0, 1)]
    return [r for r in (point(p) for p in paths) if r is not None]


def scene_point(dataset: str, scene: str, arm: str, lam: str) -> dict | None:
    """One point of a scene's curve: the E023 run, or the seed mean of a development scene."""
    if scene in HELDOUT.get(dataset, ()):
        return point(run_dir(dataset, scene, arm, lam))
    runs = development_runs(dataset, scene, arm, lam)
    if not runs:
        return None
    return {k: float(np.mean([r[k] for r in runs])) for k in ("bytes", *METRICS)}


def curves(dataset: str, scenes) -> dict:
    """{(arm, scene): [point per λ]} (None where a run is missing)."""
    return {(arm, s): [scene_point(dataset, s, arm, lam) for lam in LAMBDAS[dataset]] for arm in ARMS for s in scenes}


def complete(data: dict, scenes) -> bool:
    return all(p is not None for arm in ARMS for s in scenes for p in data[(arm, s)])


def average_curve(data: dict, arm: str, scenes) -> list[dict]:
    """At every λ, the mean over `scenes` of the size and the metrics (scenes may repeat: bootstrap)."""
    n = len(data[(arm, scenes[0])])
    return [{k: float(np.mean([data[(arm, s)][j][k] for s in scenes])) for k in ("bytes", *METRICS)} for j in range(n)]


def dataset_bd(data: dict, scenes) -> dict:
    return {m: metric_bd(average_curve(data, "O0", scenes), average_curve(data, "O3", scenes), m) for m in METRICS}


def scene_bootstrap(data: dict, scenes, rng) -> dict:
    draws = {m: [] for m in METRICS}
    for _ in range(DRAWS):
        pick = [scenes[i] for i in rng.integers(0, len(scenes), len(scenes))]
        for m, v in dataset_bd(data, pick).items():
            if v is not None:
                draws[m].append(v)
    return {m: (np.percentile(v, (5, 95)) if v else (np.nan, np.nan)) for m, v in draws.items()}


def passes(bd: dict, threshold: float) -> bool:
    return all(bd[m] is not None for m in METRICS) and bd["PSNR"] <= threshold and bd["SSIM"] <= 0 and bd["LPIPS"] <= 0


def fmt(v) -> str:
    return "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:+.2f}%"


def verdict(results: dict) -> str:
    """The pre-registered branch, from {dataset: BD dict} of both held-out datasets."""
    go = {d: passes(bd, H23_PCT) for d, bd in results.items()}
    small = {d: passes(bd, SMALL_PCT) for d, bd in results.items()}
    if all(go.values()):
        return ("**Orbit-Tは、開発に使っていないシーンでも、両方のデータセットでGo基準（−5%）を満たす** "
                "→ 整数版の全シーンでの評価（Phase 3）を、別のノートで設計する")
    if any(go.values()):
        good = next(d for d, ok in go.items() if ok)
        return (f"**Orbit-Tの改善はデータセットに限られる**（Go基準を満たすのは{good}だけ） "
                "→ 満たさないデータセットを、シーンごとに調べてからPhase 3を設計する")
    if all(small.values()):
        return "**開発に使っていないシーンでは、小さい改善**（両方とも−2%以下、Go基準には届かない） → シーンごとの差を調べる"
    return "**Orbit-Tの得は、開発に使っていないシーンへ持ち越されない** → シーンごとに、曲線の形とstreamを調べる"


def scene_rows(dataset: str, data: dict, scenes) -> list[str]:
    rows = []
    for s in scenes:
        for j, lam in enumerate(LAMBDAS[dataset]):
            o0, o3 = data[("O0", s)][j], data[("O3", s)][j]
            cell = lambda p: (f"{p['PSNR']:.3f} / {p['SSIM']:.4f} / {p['LPIPS']:.4f} / {p['bytes'] / 1e6:.3f}"
                              if p else "—")
            ratio = f"{100 * (o3['bytes'] / o0['bytes'] - 1):+.2f}%" if o0 and o3 else "—"
            dpsnr = f"{o3['PSNR'] - o0['PSNR']:+.3f}" if o0 and o3 else "—"
            rows.append(f"| {s} | {lam} | {cell(o0)} | {cell(o3)} | {ratio} | {dpsnr} |")
    return rows


def table() -> str:
    lines = ["### 集計（`python -m gsclab.analysis.heldout` が自動生成）", ""]
    results, verdicts = {}, []
    for dataset, scenes in HELDOUT.items():
        data = curves(dataset, scenes)
        done = sum(p is not None for arm in ARMS for s in scenes for p in data[(arm, s)])
        total = len(ARMS) * len(scenes) * len(LAMBDAS[dataset])
        lines += [f"#### {dataset}（開発に使っていない{len(scenes)}シーン、seed {SEED}、完了 {done}/{total}）", "",
                  "| シーン | λ | O0：PSNR / SSIM / LPIPS / MB | O3：PSNR / SSIM / LPIPS / MB | サイズ O3/O0 − 1 | ΔPSNR dB |",
                  "|---|---|---|---|---|---|"] + scene_rows(dataset, data, scenes) + [""]
        per_scene = []
        for s in scenes:
            if all(p is not None for arm in ARMS for p in data[(arm, s)]):
                bd = {m: metric_bd(data[("O0", s)], data[("O3", s)], m) for m in METRICS}
                per_scene.append(f"| {s} | " + " | ".join(fmt(bd[m]) for m in METRICS) + " |")
        if per_scene:
            lines += ["シーンごとのBD-rate（O3 vs O0、記述。曲線が平らなシーンでは大きく揺れる）：", "",
                      "| シーン | PSNR | SSIM | LPIPS |", "|---|---|---|---|"] + per_scene + [""]
        label, stream = RULES[dataset]
        if complete(data, scenes):
            bd = dataset_bd(data, list(scenes))
            q = scene_bootstrap(data, list(scenes), np.random.default_rng(stream))
            results[dataset] = bd
            lines += ["平均曲線のBD-rate（O3 vs O0。括弧はシーンのブートストラップの5〜95%、記述）：", "",
                      "| PSNR | SSIM | LPIPS |", "|---|---|---|",
                      "| " + " | ".join(f"{fmt(bd[m])}（{fmt(q[m][0])} 〜 {fmt(q[m][1])}）" for m in METRICS) + " |", ""]
            verdicts.append(f"- {label}（{dataset}の平均曲線：PSNR BD ≤ −5%、SSIM・LPIPS ≤ 0）："
                            f"{'成立' if passes(bd, H23_PCT) else '不成立'}")
        else:
            verdicts.append(f"- {label}：{dataset}の{total} runが揃ってから（事前規則）")
    lines += verdicts
    lines.append("- 判定：" + (verdict(results) if len(results) == len(HELDOUT) else "両方のデータセットが揃ってから"))
    lines.append("")
    lines += all_scenes_table()
    return "\n".join(lines) + "\n"


def all_scenes_table() -> list[str]:
    """Descriptive: the average curves of every dataset over all its scenes, development scenes included."""
    rows = []
    for dataset in ("mipnerf360", "tandt", "deep_blending"):
        scenes = tuple(HELDOUT.get(dataset, ())) + tuple(DEVELOPMENT.get(dataset, ()))
        data = curves(dataset, scenes)
        if not complete(data, scenes):
            continue
        bd = dataset_bd(data, list(scenes))
        rows.append(f"| {dataset} | {len(scenes)}（開発 {len(DEVELOPMENT.get(dataset, ()))}） | "
                    + " | ".join(fmt(bd[m]) for m in METRICS) + " |")
    if not rows:
        return []
    return ["記述（判定に使わない）：開発に使ったシーン（E012・E013、seedの平均）も入れた、データセットの平均曲線のBD-rate（O3 vs O0）", "",
            "| データセット | シーン | PSNR | SSIM | LPIPS |", "|---|---|---|---|---|"] + rows + [""]


def main():
    replace_block(NOTE, table())
    print(f"updated {NOTE.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
