"""E091 hand probe 3 on dev, beside probe 2's arms (the same rows): each comparison in points of FM's main bits (paired over the
scenes, mean +- SE, scenes with a gain), the streams each in points of their own FM bits; then the readings fixed on 12-26 02:39.

Usage: python e091_row_context_summary.py e091_learnt_combined.json e091_row_context.json [more.json ...]
"""
import json
import statistics as st
import sys

from e091_learnt_combined_summary import STREAMS, row, text

PAIRS = [("FM", "M"), ("FM", "F"), ("FM", "FA"), ("FM", "E"), ("FM", "EA"), ("FM", "EP"), ("FM", "EPA"), ("F", "FA"), ("E", "EO"), ("E", "EA"), ("E", "EP"),
         ("EA", "EPA"), ("EP", "EPA"), ("M", "EPA"), ("FA", "EA"), ("FA", "EPA")]


def merged(files: list) -> dict:
    dev, *more = (json.load(open(f))["dev"] for f in files)
    for other in more:
        assert set(other) == set(dev), "the scenes differ"
        for k, parts in dev.items():
            for p, q in zip(parts, other[k], strict=True):
                for s in STREAMS:
                    assert all(p[s]["bits"][n] == q[s]["bits"][n] for n in ("FM", "M")) and p[s]["fm0"] == q[s]["fm0"], (k, s)
                    p[s]["bits"].update(q[s]["bits"])
    return dev


def main() -> None:
    dev = merged(sys.argv[1:])
    print(f"{len(dev)} dev scenes, {sum(len(p) for p in dev.values())} parts (FM's and M's bits of the files equal)")
    print("| less than | arm | main | fea | feq | geo |\n|---|---|---|---|---|---|")
    for over, arm in PAIRS:
        print(f"| {over} | {arm} | " + " | ".join(text(row(dev, over, arm, g)) for g in (STREAMS, *((s,) for s in STREAMS))) + " |")
    print("\nmain bits by stage (points of FM's bits of the stage)")
    for over, arm in (("EA", "EPA"), ("FA", "EPA"), ("M", "EPA")):
        print(f"  {over} -> {arm}: " + ", ".join(f"stage {k} {text(row(dev, over, arm, STREAMS, k))}" for k in (1, 2, 3)))
    print("\nreadings fixed on 12-26 02:39")
    for i, (over, arm, yes, no) in enumerate((("EA", "EPA", "the inferred source stays", "the plain context replaces it"),
                                              ("EP", "EPA", "the plain context joins the head", "the head goes without it")), 1):
        v = row(dev, over, arm, STREAMS)
        holds = st.mean(v) >= 0.1 and st.mean(v) > 2 * st.stdev(v) / len(v) ** 0.5
        print(f"  {i}. {arm} - {over}: {text(v)}, mark 0.1: {yes if holds else no}")
    best = max(("EA", "EPA"), key=lambda a: st.mean(row(dev, "FM", a, STREAMS)))
    print(f"  3. {best} - FA: {text(row(dev, 'FA', best, STREAMS))}: what the memory is worth beyond the row's own context")
    print(f"  4. EO - E: {text(row(dev, 'E', 'EO', STREAMS))}")


if __name__ == "__main__":
    main()
