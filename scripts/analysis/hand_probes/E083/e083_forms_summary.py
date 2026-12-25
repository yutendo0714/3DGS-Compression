"""E083's hand probes 1 and 2 on E083's own quantity: per dev scene, the main symbols' bits with every stream's sampled
rows scaled to its rows in the scene (gsclab.analysis.fcgs_knn_room.main_saving), as the note's readings ask. The probes'
own printed totals add the samples unscaled.

    .venv/bin/python scripts/analysis/hand_probes/E083/e083_forms_summary.py probe1.json [probe2.json]
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
STREAMS = ("fea", "feq", "geo")


def ms(v):
    m = sum(v) / len(v)
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)), sum(x > 0 for x in v)


def text(v):
    m, se, n = ms(v)
    return f"{m:+.3f} ± {se:.3f} ({n}/{len(v)})"


def main():
    report = json.load(open(ROOT / "outputs/E083/memory_locality.json"))["scenes"]
    one = json.load(open(sys.argv[1]))["streams"]
    ids = list(one["fea"]["scenes"])
    scale = {(s, i): report[i]["streams"][s]["part_rows"] / report[i]["streams"][s]["rows"] for s in STREAMS for i in ids}
    bits = {}                                                 # [form][stream][scene] -> bits by stage
    for s in STREAMS:
        for i in ids:
            sc = one[s]["scenes"][i]
            bits.setdefault("FM", {}).setdefault(s, {})[i] = sc["base_by_stage"]
            for f, v in sc["held_out_by_stage"].items():
                bits.setdefault(f, {}).setdefault(s, {})[i] = v
    if len(sys.argv) > 2:
        two = json.load(open(sys.argv[2]))
        for s in STREAMS:
            for i in ids:
                bits.setdefault("GS", {}).setdefault(s, {})[i] = two["streams"][s][i]["GS"]
    forms = [f for f in ("G", "GS", "GA", "G1") if f in bits]

    def total(form, streams, i, stages=range(4)):
        return sum(scale[s, i] * bits[form][s][i][t] for s in streams for t in stages)

    was = max(abs(sum(report[i]["streams"][s]["held_out"]["G"] * scale[s, i] for s in STREAMS) / total("G", STREAMS, i) - 1)
              for i in ids)
    print(f"G against E083's report: largest relative difference {was:.1e}")
    for name, streams in (("main", STREAMS), *((s, (s,)) for s in STREAMS)):
        fm = {i: total("FM", streams, i) for i in ids}
        print(f"{name:5s} saving vs FM (%):", "  ".join(f"{f} {text([100 * (1 - total(f, streams, i) / fm[i]) for i in ids])}" for f in forms))
        print("      G fewer than (points of FM):", "  ".join(
            f"{f} {text([100 * (total(f, streams, i) - total('G', streams, i)) / fm[i] for i in ids])}" for f in forms if f != "G"))
        if "GS" in bits:
            print("      GS fewer than GA:", text([100 * (total("GA", streams, i) - total("GS", streams, i)) / fm[i] for i in ids]))
    for t in range(1, 4):
        print(f"stage {t} saving vs FM (%):", "  ".join(
            f"{f} {text([100 * (1 - total(f, STREAMS, i, [t]) / total('FM', STREAMS, i, [t])) for i in ids])}" for f in forms))


if __name__ == "__main__":
    main()
