"""E094's figure: the whole file's size against the PSNR on FCGS's own test list (100 scenes of DL3DV-GS), what is measured here beside the values that others report.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/analysis/figures/e094_rate_quality.py <out.png> [--interim]

Sizes: FCGS and FM from E069's records (the coder's bits and the shared streams), the head from E094's second stage once a rate is complete; until then its line is the calculation of
hand_probes/E094/e094_projection.py (dev's savings a stream at lambda 4e-4, put on every rate and scene), drawn hollow and named so. The decoded Gaussians are the same for all three, so a rate has one PSNR.
--interim: the scenes whose pictures the running measurement has stored so far, sizes of the same scenes (the figure then says so).
Outside values: FCGS's paper (arXiv 2410.08017, tables C and L), LocoMoco's (arXiv 2512.00877 v1, tables 3 and 6); their "MB" are MiB (E094's note, 2026-12-28 03:40).
PSNR here is `psnr_channels` (FCGS's validation script: a picture's three colours apart, then their mean), as in both papers; E094's own tables use the whole picture's error (0.02 dB lower)."""
import json
import sys
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gsclab.analysis import fcgs_combined_rates as R

SURFACE, INK, SOFT, GRID, OUTSIDE = "#ffffff", "#191919", "#666666", "#e6e6e6", "#8c8c8c"
HEAD, BASE, PLAIN = "#257de0", "#f47230", "#00b894"
STILL = {"fea": 23.575, "feq": 33.708, "geo": 16.880}                   # % of FM's bits, dev, lambda 4e-4 (E093's head, seed 0)
FCGS_OWN = [(27.44, 29.26), (24.15, 29.22), (21.12, 29.17), (18.14, 29.05), (15.83, 28.86)]
LOCO_FCGS, LOCO = [(27.96, 29.178), (15.85, 28.692)], [(26.07, 29.186), (19.92, 29.12), (14.72, 28.789)]


def pictures(interim: bool) -> dict:
    folder = R.E094 / "quality" / "official"
    if interim:
        return {d["scene"]: d["record"] for d in map(json.loads, (folder / "scenes.jsonl").read_text().splitlines())}
    return R.scenes_of(folder / "results.json", "scenes")


def main() -> int:
    interim = "--interim" in sys.argv
    shown = pictures(interim)
    rates, scenes = {r: R.load(r) for r in R.RATES}, sorted(shown)
    judged = R.ways()["arms"][R.ways()["judged"]]
    measured = all(R.complete(rates[r]) for r in R.RATES) and not interim
    curves = {k: [] for k in ("FCGS", "FM", "head")}
    for r in R.RATES:
        psnr, of = mean(shown[s][r]["psnr_channels"] for s in scenes), {k: [] for k in curves}
        for seed in R.SEEDS:
            f = R.files(rates[r], seed) if measured else None
            for s in scenes:
                side, fm = sum(rates[r]["F0"][s]["side"].values()), rates[r]["FM"][seed][s]
                of["FCGS"].append(side + R.main_bits(rates[r]["F0"][s]))
                of["FM"].append(side + R.main_bits(fm))
                of["head"].append(f[judged][s] if measured else side + sum(fm[k]["coded"] * (1 - STILL[k] / 100) for k in STILL))
        for k, v in of.items():
            curves[k].append((mean(v) / R.MIB, psnr))
    print(json.dumps({k: [[round(a, 3), round(b, 3)] for a, b in v] for k, v in curves.items()}))

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(8.6, 5.0), dpi=150, facecolor=SURFACE)
    for pts, name, style in ((FCGS_OWN, "FCGSの論文のFCGS", (0, (1, 1.6))), (LOCO_FCGS, "LocoMocoの論文のFCGS", (0, (5, 3))), (LOCO, "LocoMocoの論文のLocoMoco", "solid")):
        ax.plot(*zip(*pts), color=OUTSIDE, lw=1.4, ls=style, marker="o", ms=5, mfc=SURFACE, mec=OUTSIDE, mew=1.2, zorder=2, label=name)
    for key, name, colour, there in (("FCGS", "FCGS（公開の重み、手元で測定）", BASE, True), ("FM", "文脈モデルを学び直したFCGS（FM）", PLAIN, True),
                                     ("head", "復号済みの行を読む頭" + ("（測定）" if measured else "（計算。まだ測っていない）"), HEAD, measured)):
        ax.plot(*zip(*curves[key]), color=colour, lw=2, ls="solid" if there else (0, (4, 2)), marker="o", ms=8, mfc=colour if there else SURFACE, mec=colour if not there else SURFACE,
                mew=1.6 if not there else 1.0, zorder=4, label=name, solid_capstyle="round")
    raw = mean(shown[s]["uncompressed"]["psnr_channels"] for s in scenes)
    ax.axhline(raw, color=SOFT, lw=1, zorder=1)
    ax.text(0.005, raw + 0.006, f"圧縮しない3DGS（372 MiB）：{raw:.2f} dB", ha="left", va="bottom", color=SOFT, fontsize=9, transform=ax.get_yaxis_transform())
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SOFT)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)
    ax.set_xlabel("1シーンのファイルの大きさ（MiB）", color=SOFT)
    ax.set_ylabel("PSNR（dB）", color=SOFT)
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=9, handlelength=2.6)
    many = f"{len(scenes)}シーンの平均" + ("（途中まで。論文の値は100シーン）" if interim else "")
    fig.text(0.012, 0.015, f"FCGSの公式のtest（DL3DV-GS）、{many}。手元の3本は、復号されるGaussianが同じなので、同じPSNRに並ぶ。PSNRは、両論文と同じく色ごとの平均", fontsize=8, color=SOFT)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.97, bottom=0.155)
    fig.savefig([a for a in sys.argv[1:] if not a.startswith("--")][0], facecolor=SURFACE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
