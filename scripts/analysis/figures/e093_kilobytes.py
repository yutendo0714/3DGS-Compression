"""E093's figure: what the shared start of the head is worth (learning against fresh) and what going on learning is worth (learning against still), in kB a scene against the rows of the stream.

    CUDA_VISIBLE_DEVICES= PYTHONPATH=src .venv/bin/python scripts/analysis/figures/e093_kilobytes.py <out.png> [--interim]

Every scene of heldout100f, the coder's bits, the two seeds averaged, and the straight lines of the note's block (gsclab.analysis.fcgs_learning_head.kilobytes, straight).
--interim: the scenes of seed 0 that the running measurement has stored so far (the figure then says so)."""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gsclab.analysis import fcgs_learning_head as H

SURFACE, INK, SOFT, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
STREAMS = (("feq", "feq（色）", "#257de0"), ("fea", "fea（色の潜在表現）", "#f47230"), ("geo", "geo（形）", "#00b894"))
PANELS = (("fresh", "学んだ頭から始める値打ち（learning − fresh）"), ("still", "復号しながら学び続ける値打ち（learning − still）"))


def interim() -> dict:
    read = lambda folder: {d["scene"]: d["record"] for d in map(json.loads, (H.ROOT / folder / "seed0" / "scenes.jsonl").read_text().splitlines())}      # noqa: E731
    own, fresh = read("scenes"), read("fresh")
    for sid, rec in fresh.items():
        for s in H.STREAMS if sid in own else ():
            own[sid][s]["coded"].update({a: b for a, b in rec[s]["coded"].items() if a not in own[sid][s]["coded"]})
    return {0: own}


def main() -> int:
    early = "--interim" in sys.argv
    per, names = interim() if early else H.runs(), H.arms()
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), dpi=150, facecolor=SURFACE, sharey=True)
    count, top, wide = 0, 0.0, 0.0
    for ax, (ref, title) in zip(axes, PANELS):
        for stream, name, colour in STREAMS:
            points = H.kilobytes(per, names[ref], names["learning"], stream)
            x, y = [p[0] for p in points], [p[1] for p in points]
            a, b, _ = H.straight(x, y)
            count, top, wide = max(count, len(points)), max(top, *y), max(wide, *x)
            ax.plot([min(x), max(x)], [a + b * min(x), a + b * max(x)], color=colour, lw=2, zorder=2, solid_capstyle="round")
            ax.scatter(x, y, s=26, color=colour, edgecolor=SURFACE, linewidth=0.9, zorder=3, label=name)
        ax.set_title(title, loc="left", fontsize=10.5, color=INK, pad=10)
        ax.set_xlabel("その種類の行の数（100万）", color=SOFT)
    for ax in axes:
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, wide * 1.04), ax.set_ylim(0, top * 1.08)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=SOFT)
        for side, spine in ax.spines.items():
            spine.set_visible(side == "bottom")
            spine.set_color(GRID)
    axes[0].set_ylabel("1シーンで減るkB", color=SOFT)
    axes[1].legend(frameon=False, loc="upper left", labelcolor=INK, handletextpad=0.3, fontsize=9.5)
    seeds = "seed 0の、途中までの" if early else "seed 0と1の平均。"
    fig.text(0.012, 0.015, f"点は1シーン（{seeds}{count}シーン）、線は最小二乗の直線。FCGSの算術符号器のビットで数えた", fontsize=8.5, color=SOFT)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.90, bottom=0.185, wspace=0.06)
    fig.savefig([a for a in sys.argv[1:] if not a.startswith("--")][0], facecolor=SURFACE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
