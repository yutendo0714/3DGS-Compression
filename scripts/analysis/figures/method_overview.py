"""The draft's overview of the method (docs/reports/shared_knowledge_draft.md, section 4): the order of decoding and which rows may be read, the near rows, the head, the mixture, the coder and the ways back.
A drawing: the points and the curves are made up to show the idea (the figure says so).

    .venv/bin/python scripts/analysis/figures/method_overview.py <out.png>"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

SURFACE, INK, SOFT, GRID = "#ffffff", "#191919", "#5f5f5f", "#dcdcdc"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"                    # decoded rows, the row (file) in work, the shared head
PALE_BLUE, PALE_GREEN, LATER = "#dbe9fb", "#dff5ef", "#f3f3f3"


def box(ax, x, y, w, h, text="", fill=SURFACE, edge=GRID, size=9.5, ink=INK, lw=1.0, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.6", facecolor=fill, edgecolor=edge, linewidth=lw, zorder=2))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=ink, zorder=4, linespacing=1.45, **kw)


def arrow(ax, a, b, colour=SOFT, style="-", bend=0.0, lw=1.5):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, color=colour, linewidth=lw, linestyle=style, connectionstyle=f"arc3,rad={bend}", zorder=5, shrinkA=0, shrinkB=0))


def order_of_decoding(ax):
    ax.text(2, 97.5, "1  復号の順番：それまでに復号した、同じ種類の記号の行を、全部読める", fontsize=11, color=INK, va="top", weight="bold")
    y, h = 82, 7
    box(ax, 2, y, 13, h, "位置（全部）", fill=PALE_BLUE, edge=BLUE)
    x = 17
    for part, state in (("部分1（100万個）", "ddd"), ("部分2", "ddn"), ("部分3 …", "lll")):
        for name, s in zip(("fea", "feq", "geo"), state):
            box(ax, x, y, 7.6, h, name, fill={"d": PALE_BLUE, "n": SURFACE, "l": LATER}[s], edge={"d": BLUE, "n": ORANGE, "l": GRID}[s], ink=INK if s != "l" else SOFT, lw=1.6 if s == "n" else 1.0)
            x += 8.2
        ax.text(x - 12.7, y - 2.6, part, ha="center", va="center", fontsize=8.5, color=SOFT)
        x += 1.6
    # the stream in work, opened: four stages of 1/6, 1/6, 1/3 and 1/3 of its rows, coded in files of 8,192 rows
    left, width, zy = 17, 76.2, 68.2
    ax.plot([59.4 - 0.4, left], [y, zy + 5.4], color=ORANGE, lw=0.8, ls=":", zorder=1)
    ax.plot([67.0 - 0.4, left + width - 0.5], [y, zy + 5.4], color=ORANGE, lw=0.8, ls=":", zorder=1)
    at = left
    for k, share in enumerate((1 / 6, 1 / 6, 1 / 3, 1 / 3)):
        w = share * width
        done = k < 2
        ax.add_patch(Rectangle((at, zy), w - 0.5, 5.4, facecolor=PALE_BLUE if done else LATER, edgecolor=BLUE if done else GRID, linewidth=1.0, zorder=2))
        if k == 2:                                                       # files: some read, one in work, the rest to come
            n, f = 9, (w - 0.5) / 9
            for i in range(n):
                fill, edge = (PALE_BLUE, BLUE) if i < 4 else (ORANGE, ORANGE) if i == 4 else (LATER, GRID)
                ax.add_patch(Rectangle((at + i * f, zy), f, 5.4, facecolor=fill, edgecolor=edge, linewidth=0.9, zorder=3))
        else:
            ax.text(at + (w - 0.5) / 2, zy + 2.7, f"段{k}", ha="center", va="center", fontsize=9, color=INK if done else SOFT, zorder=4)
        at += w
    ax.text(left - 1.2, zy + 2.7, "部分2のgeoの中", ha="right", va="center", fontsize=8.5, color=SOFT)
    ax.text(left + width * (1 / 3 + 4.5 / 27), zy - 1.8, "段2：8,192行ずつのファイル", ha="center", va="center", fontsize=8.5, color=SOFT)
    for at, (fill, edge, text) in zip((68.2, 77.0, 90.0), ((PALE_BLUE, BLUE, "復号ずみ"), (ORANGE, ORANGE, "いま復号している行"), (LATER, GRID, "まだ"))):
        ax.add_patch(Rectangle((at, 95.0), 1.7, 2.6, facecolor=fill, edgecolor=edge, linewidth=1.0))
        ax.text(at + 2.3, 96.3, text, fontsize=8.5, color=SOFT, va="center")


def near_rows(ax):
    ax.text(2, 60, "2  近い64行を引く", fontsize=11, color=INK, va="center", weight="bold")
    rng = np.random.default_rng(5)
    c, r = np.array([12.0, 38.0]), 9.4
    pts = np.stack([rng.uniform(2.6, 21.4, 150), rng.uniform(20.5, 55.5, 150)], 1)
    keep = [0]
    for i in range(1, len(pts)):
        if np.min(np.hypot(*(pts[keep] - pts[i]).T * np.array([[1.9], [1.0]]))) > 2.6:
            keep.append(i)
    pts = pts[keep]
    d = np.hypot((pts[:, 0] - c[0]) * 1.86, pts[:, 1] - c[1])            # (the axes' units are not square)
    pts, d = pts[d > 2.6], d[d > 2.6]
    done = rng.random(len(pts)) < 0.72
    near = done & (d < r * 1.3)
    ax.scatter(*pts[~done].T, s=20, facecolor=SURFACE, edgecolor="#b5b5b5", linewidth=1.0, zorder=3)
    ax.scatter(*pts[done & ~near].T, s=20, color="#9cc4f2", zorder=3)
    for p in pts[near]:
        ax.plot([c[0], p[0]], [c[1], p[1]], color=BLUE, lw=0.7, alpha=0.55, zorder=2)
    ax.scatter(*pts[near].T, s=30, color=BLUE, edgecolor=SURFACE, linewidth=0.8, zorder=4)
    ax.scatter(*c, s=95, color=ORANGE, edgecolor=SURFACE, linewidth=1.2, zorder=5)
    ax.text(12, 16.8, "位置は先に全部わかっているので、\n候補の番号は送らない", ha="center", va="center", fontsize=8.5, color=SOFT, linespacing=1.5)


def head(ax):
    ax.text(27, 60, "3  頭：どのシーンにも同じ、小さな網で読む", fontsize=11, color=INK, va="center", weight="bold")
    ax.add_patch(FancyBboxPatch((27, 22), 26, 34, boxstyle="round,pad=0,rounding_size=0.8", facecolor=PALE_GREEN, edgecolor=GREEN, linewidth=1.4, zorder=1))
    for y, title, text in ((45.4, "写し元の推定", "先に復号したチャネルで、似た行へ重みを寄せる"), (34.6, "平均と回帰", "近い行をまとめて、中心と幅を出す"), (23.8, "FMの直し", "FMの混合の平均と幅をずらす")):
        box(ax, 28.2, y, 23.6, 9.4, edge=GREEN)
        ax.text(40, y + 6.3, title, ha="center", va="center", fontsize=9.5, color=INK, zorder=4)
        ax.text(40, y + 2.9, text, ha="center", va="center", fontsize=7.8, color=SOFT, zorder=4)
    ax.text(40, 16.8, "重みは57万個。\n動くチャネルを、1つずつ順に進める", ha="center", va="center", fontsize=8.5, color=SOFT, linespacing=1.5)


def mixture(ax):
    ax.text(58, 60, "4  次の記号の確率", fontsize=11, color=INK, va="center", weight="bold")
    x = np.linspace(-9, 9, 600)
    bell = lambda m, s, w: w * np.exp(-0.5 * ((x - m) / s) ** 2) / s     # noqa: E731
    fm = bell(-0.6, 3.4, 1.0)
    memory = bell(2.1, 0.75, 0.42) + bell(1.2, 1.7, 0.40)
    whole = 0.35 * fm + memory
    sx, sy = lambda v: 58.4 + (v + 9) / 18 * 20.0, lambda v: 28.5 + v * 27.0      # noqa: E731
    ax.plot([58, 78.8], [28.5, 28.5], color=GRID, lw=1.0, zorder=1)
    for k in range(-8, 9):
        ax.plot([sx(k)] * 2, [28.5, 27.9], color="#b5b5b5", lw=0.8, zorder=1)
    ax.fill_between(sx(x), 28.5, sy(whole), color=PALE_BLUE, zorder=1.5, linewidth=0)
    ax.plot(sx(x), sy(fm), color="#8c8c8c", lw=1.6, ls=(0, (4, 2)), zorder=3)
    ax.plot(sx(x), sy(whole), color=BLUE, lw=2.0, zorder=3)
    ax.plot([sx(2)] * 2, [28.5, sy(np.interp(2, x, whole))], color=ORANGE, lw=2.4, zorder=4)
    ax.text(sx(2.9), sy(0.80), "頭の混合", fontsize=8.8, color=INK, ha="left", va="center")
    ax.text(sx(-8.9), sy(0.42), "FMだけ", fontsize=8.8, color=SOFT, ha="left", va="center")
    ax.text(sx(2), 25.3, "実際の記号", fontsize=8.5, color=SOFT, ha="center", va="center")
    ax.text(68.4, 16.8, "山が実際の記号に寄るほど、\nビットが減る", ha="center", va="center", fontsize=8.5, color=SOFT, linespacing=1.5)


def coder(ax):
    ax.text(83.4, 60, "5  算術符号", fontsize=11, color=INK, va="center", weight="bold")
    box(ax, 84, 41.6, 13.6, 9.2, "ビット列\n0110…", edge=SOFT, size=9)
    box(ax, 84, 26.0, 13.6, 9.2, "記号 x", fill=ORANGE, edge=ORANGE, size=10, ink=SURFACE)
    arrow(ax, (90.8, 41.4), (90.8, 35.6))
    ax.text(90.8, 16.8, "符号器と復号器が、\n同じ計算をする", ha="center", va="center", fontsize=8.5, color=SOFT, linespacing=1.5)


def main() -> int:
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(13, 7.0), dpi=150, facecolor=SURFACE)
    ax.set_xlim(0, 100), ax.set_ylim(0, 100), ax.axis("off")
    order_of_decoding(ax), near_rows(ax), head(ax), mixture(ax), coder(ax)
    for a, b in (((22.6, 38.5), (26.6, 38.5)), ((53.4, 38.5), (57.6, 38.5)), ((79.4, 38.5), (83.4, 38.5))):
        arrow(ax, a, b, lw=1.8)
    # the ways back: the symbol to the row's own later channels and to the memory; its lesson to the head's weights (learning only)
    ax.plot([90.8, 90.8], [13.4, 10.6], color=ORANGE, lw=1.6), ax.plot([90.8, 12], [10.6, 10.6], color=ORANGE, lw=1.6)
    arrow(ax, (40, 10.6), (40, 13.6), colour=ORANGE), arrow(ax, (12, 10.6), (12, 13.6), colour=ORANGE)
    ax.text(41, 12.0, "同じ行の、次のチャネルの手がかりに", fontsize=8.5, color=INK, va="center")
    ax.text(13, 12.0, "あとの行が引く記憶に", fontsize=8.5, color=INK, va="center")
    ax.plot([90.8, 90.8], [10.6, 5.2], color=GREEN, lw=1.6, ls=(0, (4, 2))), ax.plot([90.8, 25.2, 25.2], [5.2, 5.2, 30], color=GREEN, lw=1.6, ls=(0, (4, 2)))
    arrow(ax, (25.2, 30), (26.8, 30), colour=GREEN)
    ax.text(41, 6.9, "復号しながら学ぶ形（learning）だけ：1,024行ごとに、頭の重みを1歩学ぶ", fontsize=8.5, color=INK, va="center")
    ax.text(98, 1.2, "模式図（点と曲線は、考えを示すための例）", fontsize=8, color=SOFT, ha="right", va="center")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(sys.argv[1], facecolor=SURFACE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
