"""files_vs.py <lambda> <arm> <arm to compare with> ...: what the first saves of the others' files, scene by scene (mean +- 2 SE), whole file and main symbols."""
import json, sys, math
from pathlib import Path
R = Path(__file__).resolve().parents[2] / "outputs/E094/rapid"
MAIN = ("fea", "feq", "geo", "apart", "ranges", "lanes")
def of(lam, arm):
    r = json.loads((R / f"lmb{lam}" / arm / "encode" / "results.json").read_text())
    return next(iter(r.values()))["scenes"]
def main(rec):
    return sum(rec["ledger"][k] for k in MAIN)
lam, ours, others = sys.argv[1], sys.argv[2], sys.argv[3:]
a = of(lam, ours)
def st(v):
    n = len(v); m = sum(v) / n; s = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)
    return f"{m:.3f} +- {2 * s:.3f} ({min(v):.2f}..{max(v):.2f}), {sum(x > 0 for x in v)}/{n}"
print(ours, len(a), "MiB", round(sum(x["bytes"] for x in a.values()) / len(a) / 2 ** 20, 3), "wall s", round(sum(x["wall_seconds"] for x in a.values())), "peak", max(x["peak_gib"] for x in a.values()))
for o in others:
    b = of(lam, o)
    assert set(a) == set(b)
    print(" vs", o, "MiB", round(sum(x["bytes"] for x in b.values()) / len(b) / 2 ** 20, 3), "whole", st([100 * (1 - a[k]["bytes"] / b[k]["bytes"]) for k in a]), "| main", st([100 * (1 - main(a[k]) / main(b[k])) for k in a]))
