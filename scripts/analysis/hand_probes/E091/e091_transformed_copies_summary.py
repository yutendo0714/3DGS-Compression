"""E091 hand probe 6 on dev: what copies up to a transformation save over EPA, in points of FM's bits of the main symbols' rows with a
memory (each stream's rows scaled to its real ones), paired over the scenes (mean +- SE, scenes with a gain), and the readings fixed
on 12-26 03:46.

Usage: python e091_transformed_copies_summary.py e091_transformed_copies.json [first.json: its geo, the only stream valid there]
"""
import json
import statistics as st
import sys

import math


def text(v: list) -> str:
    return f"{st.mean(v):+.4f} ± {st.stdev(v) / len(v) ** 0.5:.4f} ({sum(x > 0 for x in v)}/{len(v)})"


def main() -> None:
    res = json.load(open(sys.argv[1]))
    streams, scenes = res["streams"], res["scenes"]
    if len(sys.argv) > 2:
        first = json.load(open(sys.argv[2]))
        assert first["scenes"] == scenes and "geo" not in streams
        for s in streams:                                               # the same rows (EPA up to rounding: its averages were rewritten)
            for i in scenes:
                x, y = first["streams"][s][i], streams[s][i]
                assert all(x[k] == y[k] for k in ("fm", "scale", "rows")) and all(math.isclose(p, q, rel_tol=1e-5) for p, q in zip(x["epa"], y["epa"], strict=True))
        streams = {"geo": first["streams"]["geo"], **streams}
    total = [sum(streams[s][i]["scale"] * sum(streams[s][i]["fm"]) for s in streams) for i in scenes]

    def points(s: str, kind: str, over: str | None = None) -> list:
        """Per scene, percent of FM's main bits."""
        return [100 * streams[s][i]["scale"] * (sum(streams[s][i][kind]) - (sum(streams[s][i][over]) if over else 0)) / t for i, t in zip(scenes, total)]

    def holds(v: list) -> bool:
        return st.mean(v) >= 0.1 and st.mean(v) > 2 * st.stdev(v) / math.sqrt(len(v))

    print("share of FM's main bits: " + ", ".join(f"{s} {st.mean(100 * streams[s][i]['scale'] * sum(streams[s][i]['fm']) / t for i, t in zip(scenes, total)):.1f} %" for s in streams))
    print("\npoints of FM's main bits\n| stream | components | less than EPA | less than the control id |\n|---|---|---|---|")
    for s, per in streams.items():
        for kind in ("id", "turn", "norm", "both", "factor", "factorhue"):
            if kind in per[scenes[0]]:
                print(f"| {s} | {kind} | {text(points(s, kind))} | {text(points(s, kind, 'id')) if kind != 'id' else ''} |")
    print("\nbits a row of each channel, FM / EPA (mean over the scenes)")
    for s, per in streams.items():
        n = len(per[scenes[0]]["fm"])
        rows = [[st.mean(per[i][k][c] / per[i]["rows"] for i in scenes) for c in range(n)] for k in ("fm", "epa")]
        print(f"  {s}: " + " ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(*rows)))
    print("\nreadings fixed on 12-26 03:46 (0.1 points and 2 SE)")
    for name, v in (("1. geo: turn - id", points("geo", "turn", "id")), ("   geo: norm - id", points("geo", "norm", "id")), ("   geo: both - turn", points("geo", "both", "turn")),
                    ("2. feq and fea: factor - id", [a + b for a, b in zip(points("feq", "factor", "id"), points("fea", "factor", "id"))])):
        print(f"  {name}: {text(v)}: {'into the next head' if holds(v) else 'no'}")
    whole = [sum(p) for p in zip(*(points(s, "id") for s in streams))]
    print(f"  3. id alone, the three streams: {text(whole)}: {'the short training has not used the copies up' if holds(whole) else 'below the mark'}")


if __name__ == "__main__":
    main()
