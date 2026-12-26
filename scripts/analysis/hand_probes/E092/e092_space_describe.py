"""E091 hand probe 14, described: what the search in the real space gives scene by scene (EPADK.att over R against the same head over Rn, the same
drawn rows of dev, points of FM's main bits), beside how far the scales of FCGS's three axes lie apart in the scene's first part and how many of its
rows the frame cuts onto its box (scripts/analysis/hand_probes/E091/e091_search_space.txt's quantities, here for all 20 scenes).

Usage (PYTHONPATH src): python e092_space_describe.py <R's results.json> <Rn's results.json> [arm, default EPADK.att]
"""
import json
import statistics as st
import sys

import torch

from gsclab import fcgs_bridge as fb
from gsclab.fcgs_error_memory import STREAMS
from gsclab.fcgs_train import parts_of, scene_id, splits


def bits(parts: list, name: str) -> float:
    return sum(sum(p[s]["bits"][name]) * p[s]["part_rows"] / p[s]["drawn"] for p in parts for s in STREAMS)


def ranks(v: list) -> list:
    order = sorted(range(len(v)), key=v.__getitem__)
    return [order.index(i) for i in range(len(v))]


def main() -> None:
    real, frame = (json.load(open(f))["fcgs"]["dev_rows"] for f in sys.argv[1:3])
    arm, rows = sys.argv[3] if len(sys.argv) > 3 else "EPADK.att", []
    for ply in splits()["dev"]:
        sid = scene_id(ply)
        xyz = parts_of(ply, device="cpu")[0][: fb.STEP].double()
        dev = xyz.std(0)
        cut = float((((xyz - xyz.mean(0)) / dev).abs() > 3).any(1).double().mean())
        gain = 100 * (bits(frame[sid], arm) - bits(real[sid], arm)) / bits(frame[sid], "FM")
        rows.append((sid, len(real[sid]), float(dev.max() / dev.min()), 100 * cut, gain))
    print("| scene | parts | axes' scales, largest / smallest | rows cut onto the box (%) | real space less than FCGS's frame |\n|---|---|---|---|---|")
    for sid, n, spread, cut, gain in sorted(rows, key=lambda r: r[2]):
        print(f"| {sid[:10]} | {n} | {spread:.2f} | {cut:.2f} | {gain:+.3f} |")
    gains = [r[4] for r in rows]
    for k, name in ((2, "the axes' spread"), (3, "the rows cut")):
        print(f"rank correlation of the gain with {name}: {st.correlation(ranks([r[k] for r in rows]), ranks(gains)):+.2f}")


if __name__ == "__main__":
    main()
