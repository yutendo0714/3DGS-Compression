"""E091 hand probe 4 on dev, beside probes 2 and 3 (the same rows): each comparison in points of FM's main bits (paired over the
scenes, mean +- SE, scenes with a gain), the streams each in points of their own FM bits; then the readings fixed on 12-26 02:59.

Usage: python e091_finer_blocks_summary.py e091_learnt_combined.json e091_row_context.json e091_finer_blocks.json
"""
import statistics as st
import sys

from e091_learnt_combined_summary import STREAMS, row, text
from e091_row_context_summary import merged

PAIRS = [("EPA", "EPA fine"), ("EPA fine", "EPA one"), ("EPA", "EPA one"), ("EPA", "EPA att"), ("VPA", "EPA"),
         ("M", "VPA"), ("M", "EPA one"), ("FM", "EPA"), ("FM", "EPA fine"), ("FM", "EPA one"), ("FM", "EPA att"), ("FM", "VPA")]


def main() -> None:
    dev = merged(sys.argv[1:])
    print(f"{len(dev)} dev scenes, {sum(len(p) for p in dev.values())} parts (FM's and M's bits of the files equal)")
    print("| less than | arm | main | fea | feq | geo |\n|---|---|---|---|---|---|")
    for over, arm in PAIRS:
        print(f"| {over} | {arm} | " + " | ".join(text(row(dev, over, arm, g)) for g in (STREAMS, *((s,) for s in STREAMS))) + " |")
    print("\nmain bits by stage (points of FM's bits of the stage)")
    for over, arm in PAIRS[:5]:
        print(f"  {over} -> {arm}: " + ", ".join(f"stage {k} {text(row(dev, over, arm, STREAMS, k))}" for k in (1, 2, 3)))
    print("\nreadings fixed on 12-26 02:59")
    for i, (over, arm, yes, no) in enumerate((("EPA", "EPA fine", "the finer blocks", "the default blocks stay"),
                                              ("EPA fine", "EPA one", "one channel at a time", "no single channels"),
                                              ("EPA", "EPA att", "the form att joins the main experiment", "att stays out")), 1):
        v = row(dev, over, arm, STREAMS)
        holds = st.mean(v) >= 0.1 and st.mean(v) > 2 * st.stdev(v) / len(v) ** 0.5
        print(f"  {i}. {arm} - {over}: {text(v)}, mark 0.1: {yes if holds else no}")
    print(f"  4. EPA - VPA: {text(row(dev, 'VPA', 'EPA', STREAMS))} (descriptive)")
    order = sorted(dev, key=lambda k: row({k: dev[k]}, "EPA", "EPA one", STREAMS)[0])
    print("\nsmallest and largest EPA one - EPA:",
          ", ".join(f"{k[:8]} {row({k: dev[k]}, 'EPA', 'EPA one', STREAMS)[0]:+.3f}" for k in (*order[:3], *order[-3:])))


if __name__ == "__main__":
    main()
