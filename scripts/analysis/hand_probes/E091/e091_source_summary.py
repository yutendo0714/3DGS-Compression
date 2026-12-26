"""E091 hand probes 8 (geo: the decoded colours in the inferred source) and 9 (feq: the fea rows among the sources) on dev: each
comparison in points of FM's main bits (all three streams', from the earlier probes' files of the same rows; paired over the scenes,
mean +- SE, scenes with a gain) and in points of the stream's own FM bits; then the readings fixed on 12-26 04:36 and 04:40.

Usage: python e091_source_summary.py geo|feq e091_learnt_combined.json e091_row_context.json e091_finer_blocks.json probe.json
"""
import json
import statistics as st
import sys

from e091_learnt_combined_summary import STREAMS, bits, text
from e091_row_context_summary import merged

PAIRS = {"geo": [("one", "src"), ("one", "own"), ("src", "both"), ("own", "both"), ("one", "both"), ("M", "one"), ("M", "both"), ("FM", "both")],
         "feq": [("A", "AB"), ("A", "B"), ("B", "AB"), ("EPA one", "A"), ("M", "A"), ("M", "AB"), ("FM", "AB")]}
MARKS = {"geo": [("one", "both", "try the decoded colours in geo's next head", "the colours stay out"),
                 ("one", "src", "the colours in the source's weights reach the mark", "they do not by themselves"),
                 ("one", "own", "the row's own colours as a context reach the mark", "they do not by themselves")],
         "feq": [("A", "AB", "put the fea rows into feq's memory in the reach experiment", "feq's memory keeps its own rows")]}


def main() -> None:
    stream, *before, now = sys.argv[1:]
    dev, probe = merged(before), json.load(open(now))
    assert set(dev) == set(probe["dev"]), "the scenes differ"
    off = 0.0
    for k, parts in dev.items():
        for p, q in zip(parts, probe["dev"][k], strict=True):
            p, q = p[stream], q[stream]
            assert p["fm0"] == q["fm0"] and p["part_rows"] == q["part_rows"] and p["drawn"] == q["drawn"], k
            off = max(off, *(abs(sum(p["bits"][n]) / sum(q["bits"][n]) - 1) for n in ("FM", "M")))
            p["bits"].update({n: b for n, b in q["bits"].items() if n not in ("FM", "M")})
    print(f"{len(dev)} dev scenes, {sum(len(p) for p in dev.values())} parts; FM's and M's bits against the earlier files: at most {off:.1e} off; "
          f"{len(probe['train_files'])} training files, {probe['steps']} steps of {probe['batch']} rows")

    def points(over, arm, stage=None, of=STREAMS):
        return [100 * (bits(v, over, stream, stage) - bits(v, arm, stream, stage)) / sum(bits(v, "FM", s, stage) for s in of) for v in dev.values()]

    if stream == "geo":
        d = [abs(bits(v, "EPA one", stream) / bits(v, "one", stream) - 1) for v in dev.values()]
        print(f"'one' against hand probe 4's 'EPA one' (geo): at most {max(d):.1e} off")
    print(f"| less than | arm | points of FM's main bits | of {stream}'s own | stage 1 | stage 2 | stage 3 |\n|---|---|---|---|---|---|---|")
    for over, arm in PAIRS[stream]:
        print(f"| {over} | {arm} | {text(points(over, arm))} | {text(points(over, arm, of=(stream,)))} | "
              + " | ".join(text(points(over, arm, k)) for k in (1, 2, 3)) + " |")
    if stream == "feq":
        share = [[p["feq"]["fea_share"][k] for v in probe["dev"].values() for p in v] for k in (1, 2, 3)]
        print("share of fea rows among AB's 64 nearest, by stage:", ", ".join(f"{st.mean(v):.3f} ({min(v):.2f} to {max(v):.2f})" for v in share))
    else:
        ch = {a: [sum(p["geo"]["channels"][a][c] * p["geo"]["part_rows"] / p["geo"]["drawn"] for v in probe["dev"].values() for p in v) for c in range(8)] for a in ("FM", "one", "both")}
        print("geo's channels, both less than one, % of FM's bits of the channel:", ", ".join(f"{100 * (o - b) / f:+.3f}" for f, o, b in zip(ch["FM"], ch["one"], ch["both"])))
    print("\nreadings fixed on 12-26 " + ("04:36" if stream == "geo" else "04:40"))
    for i, (over, arm, yes, no) in enumerate(MARKS[stream], 1):
        v = points(over, arm)
        holds = st.mean(v) >= 0.1 and st.mean(v) > 2 * st.stdev(v) / len(v) ** 0.5
        print(f"  {i}. {arm} - {over}: {text(v)}, mark 0.1 and 2 SE: {yes if holds else no}")


if __name__ == "__main__":
    main()
