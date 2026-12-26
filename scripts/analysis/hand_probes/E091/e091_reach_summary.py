"""E091 hand probe 12 on dev: the head EPAD.att over the memory of everything decoded before (R: gsclab.fcgs_combined_train's results over
the row files with memory=R) beside probe 7's over M's candidates, on the same drawn rows, those of stage 0 included (over M they are
FM's). In points of FM's main bits, paired over the scenes (mean +- SE, scenes with a gain); then the reading fixed on 12-26 06:08.

Usage: python e091_reach_summary.py e091_without_m.json <R's results.json>
"""
import json
import statistics as st
import sys

from e091_learnt_combined_summary import STREAMS, text

OVER_M, OVER_R = "EPAD one att", ("EPAD.att", "EPADK.att")


def bits(parts: list, name: str, streams, stages=range(4)) -> float:
    """A scene's bits under `name`, each part's drawn rows scaled to its rows. The files over M hold FM's bits of stage 0 apart (fm0)."""
    out = 0.0
    for p in parts:
        for s in streams:
            v = p[s]
            out += (sum(v["bits"][name][t] for t in stages) + (v["fm0"] if 0 in stages else 0.0)) * v["part_rows"] / v["drawn"]
    return out


def main() -> None:
    m, r = json.load(open(sys.argv[1]))["dev"], json.load(open(sys.argv[2]))["fcgs"]["dev_rows"]
    assert set(m) == set(r) and all(len(m[k]) == len(r[k]) for k in m), "the scenes or parts differ"
    fm = {k: bits(m[k], "FM", STREAMS) for k in m}
    off = max(abs(bits(r[k], "FM", STREAMS) - fm[k]) / fm[k] for k in m)
    assert off < 1e-5, f"FM's bits of the two sets of files differ by {off:.1e}: not the same rows"
    print(f"{len(m)} dev scenes, {sum(len(p) for p in m.values())} parts; FM's bits of the rows equal within {off:.1e}")
    arms = [a for a in OVER_R if a in r[next(iter(r))][0]["geo"]["bits"]]

    def less(k: str, over: tuple, arm: tuple, streams=STREAMS, stages=range(4)) -> float:
        base = bits(m[k], "FM", streams, stages)
        return 100 * (bits(over[0][k], over[1], streams, stages) - bits(arm[0][k], arm[1], streams, stages)) / base

    one = {"M": (m, OVER_M), "FM": (m, "FM"), "M's head": (m, "M")}
    print("| less than | arm | main | fea | feq | geo |\n|---|---|---|---|---|---|")
    rows = [(f"{OVER_M} (M)", one["M"], "FM", one["FM"])] + [(f"{a} (R)", (r, a), name, one[key]) for a in arms for name, key in ((f"{OVER_M} (M)", "M"), ("FM", "FM"))]
    rows += [("EPADK.att (R)", (r, "EPADK.att"), "EPAD.att (R)", (r, "EPAD.att"))] if len(arms) == 2 else []
    for label, arm, ref_label, ref in rows:
        print(f"| {ref_label} | {label} | " + " | ".join(text([less(k, ref, arm, ss) for k in m]) for ss in (STREAMS, *((s,) for s in STREAMS))) + " |")
    a = arms[0]
    print("\nby stage (points of FM's main bits of the stage): " + ", ".join(
        f"stage {t} {text([less(k, one['M'], (r, a), STREAMS, [t]) for k in m])}" for t in range(4)))
    share = {t: st.mean(bits(m[k], "FM", STREAMS, [t]) / fm[k] for k in m) for t in range(4)}
    print("the stages' share of FM's main bits: " + ", ".join(f"{t} {100 * v:.1f} %" for t, v in share.items()))
    for label, keep in (("one part", lambda n: n == 1), ("two or more parts", lambda n: n > 1)):
        v = [less(k, one["M"], (r, a)) for k in m if keep(len(m[k]))]
        print(f"scenes of {label}: {text(v)}")
    print("scene by scene (parts): " + ", ".join(f"{k[:8]} ({len(m[k])}) {less(k, one['M'], (r, a)):+.2f}" for k in m))
    v = [less(k, one["M"], (r, a)) for k in m]
    holds = st.mean(v) >= 0.5 and st.mean(v) > 2 * st.stdev(v) / len(v) ** 0.5
    print("\nreading fixed on 12-26 06:08\n  1. EPAD att (R) - EPAD att (M): " + f"{text(v)}, mark 0.5: "
          + ("E092 is designed on R from the start" if holds else "E092 stays on M's candidates"))


if __name__ == "__main__":
    main()
