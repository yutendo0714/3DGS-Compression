"""E091 hand probe 11 (e092_adapt_probe.py's results): what the head that goes on learning takes away, in points of FM's bits, paired over the
scenes (mean +- SE, scenes with a gain); by stream, and by how many files of its stream the head had learnt from.

Usage: python e092_adapt_summary.py results.json [variant to read against `still` and `other`]
"""
import json
import statistics as st
import sys

STREAMS = ("fea", "feq", "geo")
AFTER = ((0, 8), (8, 16), (16, 32), (32, 64), (64, 1000))                # files learnt from before the file


def text(v: list) -> str:
    se = f" ± {st.stdev(v) / len(v) ** 0.5:.3f}" if len(v) > 1 else ""
    return f"{st.mean(v):+.3f}{se} ({sum(x > 0 for x in v)}/{len(v)})"


def main() -> None:
    r = json.load(open(sys.argv[1]))
    scenes, variants = r["scenes"], [v for v in r["variants"] if v != "still"]

    def bits(rec: dict, v: str, streams=STREAMS, files=slice(None)) -> float:
        return sum(sum(rec[s][v][files]) for s in streams)

    def less(v: str, ref="still", streams=STREAMS, files=slice(None)) -> list:
        out = [(bits(rec, "FM", streams, files), bits(rec, ref, streams, files) - bits(rec, v, streams, files)) for rec in scenes.values()]
        return [100 * d / fm for fm, d in out if fm > 0]

    n = len(scenes)
    print(f"{n} dev scenes' first parts ({r['arm']}, {r['checkpoint']}); the head as it is: {text(less('still', 'FM'))} fewer bits than FM")
    print("rows of a part:", ", ".join(f"{k[:8]} {sum(rec['geo']['rows'])}" for k, rec in scenes.items()))
    print("| less than the head as it is | main | fea | feq | geo |\n|---|---|---|---|---|")
    for v in variants:
        print(f"| {v} {json.dumps(r['variants'][v])} | " + " | ".join(text(less(v, streams=ss)) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |")
    print("\nby the files of the stream learnt from before (points of these files' FM bits)")
    print("| variant | stream | " + " | ".join(f"{a}-{b - 1}" if b < 1000 else f"{a} on" for a, b in AFTER) + " |\n|---|---|" + "---|" * len(AFTER))
    for v in variants:
        for s in STREAMS:
            cells = [less(v, streams=(s,), files=slice(a, b)) for a, b in AFTER]
            print(f"| {v} | {s} | " + " | ".join(text(c) if c else "-" for c in cells) + " |")
    print("\nseconds a part: " + ", ".join(f"{k[:8]} " + "/".join(str(rec[s]["seconds"]) for s in STREAMS) for k, rec in scenes.items()))
    if len(sys.argv) > 2:
        v = sys.argv[2]
        a, b = less(v), less(v, "other")
        print(f"\nthe reading: {v} less than still {text(a)}, than other {text(b)}")


if __name__ == "__main__":
    main()
