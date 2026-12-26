"""E091 hand probe 2, dev: each comparison in points of FM's main bits (paired over the scenes, mean +- SE, scenes with a gain), the
streams each in points of their own FM bits, stage by stage for the main bits; then the three readings fixed on 12-26 02:06.

Usage: python e091_learnt_combined_summary.py e091_learnt_combined.json [arms.json]
"""
import json
import statistics as st
import sys

STREAMS = ("fea", "feq", "geo")
PAIRS = [("M", "E"), ("M", "EP"), ("E", "EP"), ("EP fixed", "EP"), ("EP detach", "EP"), ("E", "EP fixed"), ("E", "EP detach")]   # (over, arm)


def bits(parts: list, name: str, stream: str, stage=None) -> float:
    """The scene's bits of a stream under `name`: each part's drawn rows scaled to its rows; stage 0 is FM's own (fm0)."""
    total = 0.0
    for p in parts:
        r = p[stream]
        b = r["bits"][name]
        total += ((sum(b) + r["fm0"]) if stage is None else b[stage]) * r["part_rows"] / r["drawn"]
    return total


def row(dev: dict, over: str, arm: str, streams, stage=None) -> list:
    out = []
    for parts in dev.values():
        fm = sum(bits(parts, "FM", s, stage) for s in streams)
        out.append(100 * sum(bits(parts, over, s, stage) - bits(parts, arm, s, stage) for s in streams) / fm if fm else 0.0)
    return out


def text(v: list) -> str:
    return f"{st.mean(v):+.3f} ± {st.stdev(v) / len(v) ** 0.5:.3f} ({sum(x > 0 for x in v)}/{len(v)})"


def main() -> None:
    res = json.load(open(sys.argv[1]))
    dev = res["dev"]
    print(f"{len(dev)} dev scenes, {sum(len(p) for p in dev.values())} parts; {len(res['train_files'])} training files, {res['steps']} steps of {res['batch']} rows")
    print("| less than | arm | main | fea | feq | geo |\n|---|---|---|---|---|---|")
    for over, arm in PAIRS:
        print(f"| {over} | {arm} | " + " | ".join(text(row(dev, over, arm, g)) for g in (STREAMS, *((s,) for s in STREAMS))) + " |")
    print("\nmain bits by stage (points of FM's bits of the stage)")
    for over, arm in PAIRS:
        print(f"  {over} -> {arm}: " + ", ".join(f"stage {k} {text(row(dev, over, arm, STREAMS, k))}" for k in (1, 2, 3)))
    print("\nreadings fixed on 12-26 02:06")
    for i, (over, bound, yes, no) in enumerate((("E", 0.7, "adds up with a learnt head", "does not reach the mark"),
                                                ("EP fixed", 0.05, "learn the temperatures, read the row's own numbers", "temperature 0.5, no own numbers"),
                                                ("EP detach", 0.02, "the gradient goes through the first pass", "the first pass without a gradient")), 1):
        v = row(dev, over, "EP", STREAMS)
        mean, se = st.mean(v), st.stdev(v) / len(v) ** 0.5
        holds = mean >= bound and (i == 1 or mean > 2 * se)
        print(f"  {i}. EP - {over}: {text(v)}, mark {bound}: {yes if holds else no}")
    order = sorted(dev, key=lambda k: row({k: dev[k]}, "E", "EP", STREAMS)[0])
    print("\nsmallest and largest EP - E:", ", ".join(f"{k[:8]} {row({k: dev[k]}, 'E', 'EP', STREAMS)[0]:+.3f}" for k in (*order[:3], *order[-3:])))


if __name__ == "__main__":
    main()
