"""E091 hand probe 7 on dev, beside probes 2 to 4 (the same rows): each comparison in points of FM's main bits (paired over the scenes,
mean +- SE, scenes with a gain), the streams each in points of their own FM bits; then the readings fixed on 12-26 04:40.

Usage: python e091_without_m_summary.py e091_learnt_combined.json e091_row_context.json e091_finer_blocks.json e091_without_m.json
"""
import statistics as st
import sys

from e091_learnt_combined_summary import STREAMS, row, text
from e091_row_context_summary import merged

PAIRS = [("EPA one", "EPA one att"), ("EPAD one att", "EPA one att"), ("EPAD one", "EPAD one att"), ("EPAD one", "EPA one"), ("M", "EPAD one"),
         ("M", "EPAD one att"), ("M", "EPA one att"), ("FM", "EPAD one"), ("FM", "EPAD one att"), ("FM", "EPA one att")]


def main() -> None:
    dev = merged(sys.argv[1:])
    print(f"{len(dev)} dev scenes, {sum(len(p) for p in dev.values())} parts (FM's and M's bits of the files equal)")
    print("| less than | arm | main | fea | feq | geo |\n|---|---|---|---|---|---|")
    for over, arm in PAIRS:
        print(f"| {over} | {arm} | " + " | ".join(text(row(dev, over, arm, g)) for g in (STREAMS, *((s,) for s in STREAMS))) + " |")
    print("\nmain bits by stage (points of FM's bits of the stage)")
    for over, arm in PAIRS[:4]:
        print(f"  {over} -> {arm}: " + ", ".join(f"stage {k} {text(row(dev, over, arm, STREAMS, k))}" for k in (1, 2, 3)))
    print("\nreadings fixed on 12-26 04:40")
    v = row(dev, "EPAD one att", "EPA one att", STREAMS)
    mean, two = st.mean(v), 2 * st.stdev(v) / len(v) ** 0.5
    print(f"  1. EPA att - EPAD att: {text(v)}: "
          + ("below 0.1: the head without M's becomes the candidate base from E092 on" if mean < 0.1 else "keep M's head" if mean > two else "neither"))
    v = row(dev, "EPA one", "EPA one att", STREAMS)
    holds = st.mean(v) >= 0.1 and st.mean(v) > 2 * st.stdev(v) / len(v) ** 0.5
    print(f"  2. EPA att - EPA one: {text(v)}: " + ("att with one-channel blocks too" if holds else "att is not needed with one-channel blocks"))


if __name__ == "__main__":
    main()
