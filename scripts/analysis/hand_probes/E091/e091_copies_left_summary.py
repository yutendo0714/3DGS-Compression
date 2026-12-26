"""E091 hand probe 10 on dev's first parts: what the choice and the width of the copies leave, in points of FM's main bits (the streams
each in % of their own FM bits; stage 0's bits in the base); then the readings fixed on 12-26 05:53.

Usage: python e091_copies_left_summary.py <json of a head> [more ...]   (the chosen head first)
"""
import json
import statistics as st
import sys

STREAMS = ("fea", "feq", "geo")


def text(v: list) -> str:
    return f"{st.mean(v):+.3f} ± {st.stdev(v) / len(v) ** 0.5:.3f} ({sum(x > 0 for x in v)}/{len(v)})"


def main() -> None:
    print("| head | picked − chosen before: main | fea | feq | geo | the exact copy's bound: main | fea | feq | geo | likeliest outside the 16 |")
    print("|---|" + "---|" * 9)
    first = None
    for name in sys.argv[1:]:
        res = json.load(open(name))
        streams, n = res["streams"], len(res["files"])

        def fm(s: str, i: int) -> float:
            v = streams[s]["scenes"][i]
            return (v["bits"]["FM"] + v["fm0"]) * v["part_rows"] / v["drawn"]

        def picked(ss) -> list:
            out = []
            for i in range(n):
                got = 0.0
                for s in ss:
                    v = streams[s]["scenes"][i]
                    got += (v["bits"]["chosen before"] - v["bits"]["picked"]) * v["part_rows"] / v["drawn"]
                out.append(100 * got / sum(fm(s, i) for s in ss))
            return out

        share = {s: st.mean(fm(s, i) / sum(fm(q, i) for q in STREAMS) for i in range(n)) for s in STREAMS}
        bound = {}
        for s in STREAMS:                                               # over all scenes' rows: % of FM's bits of the stream, stage 0 in the base
            coded = sum(v["bits"]["FM"] for v in streams[s]["scenes"])
            bound[s] = 100 * sum(streams[s]["gain_bits"]) / coded * st.mean(v["bits"]["FM"] / (v["bits"]["FM"] + v["fm0"]) for v in streams[s]["scenes"])
        whole = sum(share[s] * bound[s] for s in STREAMS)
        outside = {s: 100 * st.mean(st.mean(v["outside"]) for v in streams[s]["scenes"]) for s in STREAMS}
        print(f"| {res['arm']} | {text(picked(STREAMS))} | " + " | ".join(text(picked((s,))) for s in STREAMS) + f" | {whole:.3f} | "
              + " | ".join(f"{bound[s]:.3f}" for s in STREAMS) + " | " + ", ".join(f"{s} {v:.1f} %" for s, v in outside.items()) + " |")
        first = first or (res["arm"], whole, picked(STREAMS))
    arm, whole, v = first
    print(f"\nreadings fixed on 12-26 05:53, the chosen head {arm}")
    print(f"  1. the exact copy's bound {whole:.3f}, mark 0.1: " + ("try a component of the exact copy by training" if whole >= 0.1 else "no such component"))
    holds = st.mean(v) >= 0.1 and st.mean(v) > 2 * st.stdev(v) / len(v) ** 0.5
    print(f"  2. picked - chosen before {text(v)}, mark 0.1: " + ("try it by training" if holds else "with these weights it adds nothing"))


if __name__ == "__main__":
    main()
