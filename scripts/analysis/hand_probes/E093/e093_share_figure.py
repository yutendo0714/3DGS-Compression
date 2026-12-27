"""The figure of the draft's section 4.5: how much the final head takes off FM's bits against the share of the scene that is decoded already (the numbers of e093_where_share.py).

    e093_share_figure.py <where_share.json> <out.png>"""
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE, INK, SOFT, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
LINES = (("feq", "feq（色）", "#257de0"), ("fea", "fea（色の潜在表現）", "#f47230"), ("geo", "geo（形）", "#00b894"))


def main() -> int:
    d = json.load(open(sys.argv[1]))
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10, "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    for stream, name, colour in LINES:
        x, y = [100 * r["mean_share"] for r in d[stream]], [100 * r["saved"] for r in d[stream]]
        ax.plot(x, y, color=colour, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        ax.scatter(x, y, s=36, color=colour, edgecolor=SURFACE, linewidth=1.4, zorder=4)
        ax.annotate(f"{y[-1]:.1f} %  {name}", (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points", va="center", color=INK, annotation_clip=False)
        ax.annotate(f"{y[0]:.1f} %", (x[0], y[0]), xytext=(-2, 14 if stream == "feq" else 7), textcoords="offset points", ha="left", color=INK)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.set_xticks(range(20, 101, 20), [f"{v} %" for v in range(20, 101, 20)])
    ax.set_yticks(range(0, 51, 10), [f"{v} %" for v in range(0, 51, 10)])
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=SOFT)
    for side, spine in ax.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(GRID)
    ax.set_xlabel("そのシーンですでに復号した割合", color=SOFT)
    ax.set_title("復号した行が増えるほど、辞書（最後のヘッド）の得は大きくなる", loc="left", color=INK, fontsize=11, pad=22)
    ax.text(0, 1.035, "FMのビットから減った割合。開発用20シーン、λ=4e-4、seed 0の静止したヘッド", transform=ax.transAxes, color=SOFT, fontsize=8.5)
    fig.subplots_adjust(left=0.085, right=0.745, top=0.83, bottom=0.14)
    fig.savefig(sys.argv[2], facecolor=SURFACE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
