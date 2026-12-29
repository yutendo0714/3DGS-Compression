"""The table of e094_heads_across_rates.json: what each rate's head takes off FM's bits on every rate's rows (dev's scenes, mean +- 2 SE), and what a head of another rate loses against the rows' own."""
import json, math, statistics as st
from pathlib import Path

got = json.loads(Path(__file__).with_name("e094_heads_across_rates.json").read_text())
STREAMS = ("fea", "feq", "geo")
said = lambda v: f"{st.mean(v):+.3f} +- {2 * st.stdev(v) / math.sqrt(len(v)):.3f}"


def saved(rec: dict, head: str, streams=STREAMS) -> float:
    fm, own = (sum(rec[h][s] for s in streams) for h in ("FM", head))
    return 100 * (fm - own) / fm


print("rows of  head of   all streams, % of FM's bits    fea                 feq                 geo                 scenes")
for lam in sorted(got):
    for head in sorted({h for r in got[lam].values() for h in r} - {"FM"}):
        recs = [r for r in got[lam].values() if head in r]
        print(f"{lam:8s} {head:8s} {said([saved(r, head) for r in recs]):30s} " + " ".join(f"{said([saved(r, head, (s,)) for r in recs]):19s}" for s in STREAMS) + f" {len(recs)}")
print("\nless than the rows' own head, points (all, fea, feq, geo; +- 2 SE; share of the own head's gain that stays)")
for lam in sorted(got):
    for head in sorted({h for r in got[lam].values() for h in r} - {"FM", lam}):
        recs = [r for r in got[lam].values() if head in r and lam in r]
        if recs:
            own, other = st.mean(saved(r, lam) for r in recs), st.mean(saved(r, head) for r in recs)
            print(f"{lam:8s} {head:8s} " + " ".join(f"{said([saved(r, lam, s) - saved(r, head, s) for r in recs]):19s}" for s in (STREAMS, *((x,) for x in STREAMS))) + f" {other / own:.2f}")
