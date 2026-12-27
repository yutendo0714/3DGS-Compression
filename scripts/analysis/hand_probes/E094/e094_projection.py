"""What E094 would read if every stream's saving were dev's at lambda 4e-4 at every rate and on every scene: a calculation from E069's records of FCGS's test list, not a measurement of any head there.

    .venv/bin/python scripts/analysis/hand_probes/E094/e094_projection.py [points that learning adds, of FM's main bits]

The still head's savings come from E093's head run of seed 0 (W&B mj22051v; 20 dev scenes, drawn rows, ideal bits). Learning's come from probe 18's looks at two dev scenes, as points of FM's bits.
"""
import json
import statistics as st
import sys
from pathlib import Path

TEST = Path("outputs/E069/test")
STILL = {"fea": 23.575, "feq": 33.708, "geo": 16.880}
LEARNING = float(sys.argv[1]) if len(sys.argv) > 1 else 0.740


def main_bits(run: dict, stream_saving: dict | None = None) -> float:
    return sum(run[s]["coded"] * (1.0 - (stream_saving or {}).get(s, 0.0) / 100.0) for s in STILL)


for lam in ("0.0001", "0.0004", "0.0016"):
    f0, *fm = (json.loads((TEST / f"lmb{lam}" / name / "results.json").read_text())["fcgs"]["test"] for name in ("F0", "FM_seed0_80k", "FM_seed1_80k"))
    rows = {k: [] for k in ("main still", "main learning", "file FM", "file still", "file learning")}
    for scene, f in f0.items():
        side = sum(f["side"].values())
        base = side + main_bits(f)
        plain = st.mean(main_bits(r[scene]) for r in fm)
        still = st.mean(main_bits(r[scene], STILL) for r in fm)
        learning = still - LEARNING / 100.0 * plain
        rows["main still"].append(100 * (1 - still / plain))
        rows["main learning"].append(100 * (1 - learning / plain))
        for name, main in (("FM", plain), ("still", still), ("learning", learning)):
            rows["file " + name].append(100 * ((side + main) / base - 1))
    print(f"lambda {lam}, {len(f0)} scenes: " + "; ".join(f"{k} {st.mean(v):+.2f}" for k, v in rows.items()))
