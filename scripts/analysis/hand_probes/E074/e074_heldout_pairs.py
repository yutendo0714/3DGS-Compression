"""E074's held-out runs that exist so far, compared pair by pair at each rate and seed (description: the verdict is gsclab.analysis.fcgs_geo_heldout's block, from all 24 runs).

Per scene 100 (B_ref - B_arm) / B_ref; geo alone, and the main symbols (fea and feq from FM's run at the same rate and seed). Usage: python e074_heldout_pairs.py [ideal]"""
import statistics as st
import sys

from gsclab.analysis import fcgs_geo_heldout as H

PAIRS = (("FM", "G0"), ("G0", "VM"), ("VM", "VD"), ("VR", "VD"), ("G0", "VD"))
kind = sys.argv[1] if len(sys.argv) > 1 else "coded"
runs, mismatches = H.heldout_runs()
print(f"runs: {len(runs)}; scenes a run: {sorted({len(v) for v in runs.values()})}; mismatches with FM's Gaussians: {len(mismatches)}; bits: {kind}")
print("| rate | seed | less than | arm | geo % | main symbols % | geo, all bits together % |\n|---|---|---|---|---|---|---|")
for lam in H.LAMBDAS:
    for seed in H.SEEDS:
        for ref, arm in PAIRS:
            if (ref, lam, seed) not in runs or (arm, lam, seed) not in runs:
                continue
            a, b = runs[(arm, lam, seed)], runs[(ref, lam, seed)]
            assert a.keys() == b.keys()
            cells = []
            for streams in (("geo",), ("fea", "feq", "geo")):
                v = [100 * (1 - sum(a[k][s][kind] for s in streams) / sum(b[k][s][kind] for s in streams)) for k in a]
                cells.append(f"{st.mean(v):+.3f} ± {st.stdev(v) / len(v) ** 0.5:.3f} ({sum(x > 0 for x in v)}/{len(v)})")
            total = 100 * (1 - sum(r["geo"][kind] for r in a.values()) / sum(r["geo"][kind] for r in b.values()))
            print(f"| {lam} | {seed} | {ref} | {arm} | " + " | ".join(cells) + f" | {total:+.3f} |")
