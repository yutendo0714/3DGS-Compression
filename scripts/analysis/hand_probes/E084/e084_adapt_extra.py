"""E084 hand probe 7, extra descriptive numbers (written after the full run's summary, CPU only).

Reads e084_adapt_*.json (scenes[sid][part][stream][stage] -> rows, fm, M and each variant's bits) and prints:
  - each stage's share of the rows and of FM's bits, and each stream's share of FM's bits;
  - the gain by part index (0, 1, ...: the weights carry over the scene, so a later part has seen more decoded rows);
  - each scene's gains (M against FM; the H forms against their targets) and the correlation, over the scenes,
    between M's gain and the adaptation's gain;
  - each stream's best variant per target, and the total with each stream's best picked afterwards (post hoc, on dev:
    descriptive only);
  - with E069's and E077's results (two more paths): FM's bits against E069's dev evaluation of FM, and E077's sent
    token (FMpT seed 0) against the adaptation on the same scenes.
Gains are 100 * (1 - variant / base) %: positive means fewer bits.

    python e084_adapt_extra.py e084_adapt_M_seed0.json \
        outputs/E069/lmb0.0004/FM_seed0_80k/results.json outputs/E077/explore/lmb0.0004/FMpT_seed0/results.json
"""
import json
import sys
from collections import defaultdict

import numpy as np

STREAMS = ("fea", "feq", "geo")


def gain(new, base):
    return 100.0 * (1.0 - new / base)


def main(path):
    d = json.load(open(path))
    variants, scenes = d["variants"], d["scenes"]
    tot = defaultdict(float)
    for parts in scenes.values():
        for p in parts:
            for s, stages in p.items():
                for g, r in stages.items():
                    tot[("rows", g)] += r["rows"]
                    tot[("fm", g)] += r["fm"]
                    tot[("fm", s)] += r["fm"]
                    tot[("rows", "all")] += r["rows"]
                    tot[("fm", "all")] += r["fm"]
    print("shares:")
    for g in sorted({k[1] for k in tot if k[0] == "rows" and k[1] != "all"}):
        print(f"  stage {g}: rows {100 * tot[('rows', g)] / tot[('rows', 'all')]:.1f} %, "
              f"FM bits {100 * tot[('fm', g)] / tot[('fm', 'all')]:.1f} %")
    print("  " + ", ".join(f"{s} {100 * tot[('fm', s)] / tot[('fm', 'all')]:.1f} %" for s in STREAMS) + " of FM's bits")

    print("by part index (scenes with that part):")
    pairs = [(v, "fm" if v.startswith("FMa_") else "M") for v in variants if "_H_" in v]
    for v, base in pairs:
        byp = defaultdict(lambda: [0.0, 0.0])
        for parts in scenes.values():
            for i, p in enumerate(parts):
                for stages in p.values():
                    for r in stages.values():
                        byp[i][0] += r[base]
                        byp[i][1] += r[v]
        cells = [f"{i}: {gain(b[1], b[0]):+.3f} % ({sum(len(ps) > i for ps in scenes.values())})"
                 for i, b in sorted(byp.items())]
        print(f"  {v:<14} " + ", ".join(cells))

    print("per scene: parts, M against FM, then each H variant against its target:")
    print("  scene     parts  M/FM     " + "  ".join(f"{v:>13}" for v, _ in pairs))
    table = []
    for sid, parts in scenes.items():
        t = defaultdict(float)
        for p in parts:
            for stages in p.values():
                for r in stages.values():
                    for k in ["fm", "M"] + list(variants):
                        t[k] += r[k]
        row = [gain(t["M"], t["fm"])] + [gain(t[v], t[base]) for v, base in pairs]
        table.append(row)
        print(f"  {sid[:8]}  {len(parts)}  " + "  ".join(f"{x:+.3f}" if i == 0 else f"{x:>+13.3f}"
                                                         for i, x in enumerate(row)))
    a = np.array(table)
    print("  correlation over scenes between M's gain and: "
          + ", ".join(f"{v} {np.corrcoef(a[:, 0], a[:, 1 + i])[0, 1]:+.2f}" for i, (v, _) in enumerate(pairs)))

    print("each stream's best variant per target (post hoc, descriptive):")
    for target, base in (("FMa", "fm"), ("Ma", "M")):
        names = [v for v in variants if v.startswith(target + "_")]
        tb = defaultdict(float)
        for parts in scenes.values():
            for p in parts:
                for s, stages in p.items():
                    for r in stages.values():
                        tb[(s, "base")] += r[base]
                        for v in names:
                            tb[(s, v)] += r[v]
        picked = 0.0
        for s in STREAMS:
            best = min(names, key=lambda v: tb[(s, v)])
            picked += tb[(s, best)]
            print(f"  {target} {s}: {best} {gain(tb[(s, best)], tb[(s, 'base')]):+.3f} %")
        allbase = sum(tb[(s, "base")] for s in STREAMS)
        print(f"  {target} all, each stream's best: {gain(picked, allbase):+.3f} %")
    return d


def against(d, e069_path, e077_path, variant="FMa_H_0.0001"):
    """FM's bits against E069's dev evaluation of FM (seed 0, 80k), and E077's sent token (FMpT seed 0: ideal bits
    plus the token's bits, every part) against the adaptation `variant`, on the same scenes."""
    e069 = json.load(open(e069_path))["fcgs"]["dev"]
    e077 = json.load(open(e077_path))["fcgs_token"]["scenes"]
    worst = 0.0
    tot = defaultdict(float)
    per = []
    for sid, parts in d["scenes"].items():
        sc = defaultdict(float)
        for s in STREAMS:
            fm = sum(r["fm"] for p in parts for r in p[s].values())
            ad = sum(r[variant] for p in parts for r in p[s].values())
            worst = max(worst, abs(e069[sid][s]["ideal"] / fm - 1.0))
            tok = e077[sid][s]["ideal"] + e077[sid][s]["token_bits"]
            for k, v in (("fm", fm), ("ad", ad), ("tok", tok)):
                sc[k] += v
                tot[(s, k)] += v
                tot[k] += v
        per.append((gain(sc["tok"], sc["fm"]), gain(sc["ad"], sc["fm"])))
    print(f"FM's bits against E069's dev evaluation of FM: worst relative difference {worst:.1e}")
    print(f"E077's FMpT (seed 0, token bits included) against FM: {gain(tot['tok'], tot['fm']):+.3f} % ("
          + ", ".join(f"{s} {gain(tot[(s, 'tok')], tot[(s, 'fm')]):+.3f} %" for s in STREAMS) + f"); {variant}: "
          f"{gain(tot['ad'], tot['fm']):+.3f} %")
    a = np.array(per)
    diff = a[:, 1] - a[:, 0]
    n = len(a)
    print(f"per scene: FMpT {a[:, 0].mean():+.3f} +- {a[:, 0].std(ddof=1) / np.sqrt(n):.3f} %, {variant} "
          f"{a[:, 1].mean():+.3f} +- {a[:, 1].std(ddof=1) / np.sqrt(n):.3f} %, difference {diff.mean():+.3f} +- "
          f"{diff.std(ddof=1) / np.sqrt(n):.3f} % ({variant} larger in {(diff > 0).sum()}/{n}), correlation "
          f"{np.corrcoef(a[:, 0], a[:, 1])[0, 1]:+.2f}")


if __name__ == "__main__":
    data = main(sys.argv[1])
    if len(sys.argv) > 3:          # E069's FM seed 0 80k results.json, E077's FMpT seed 0 results.json
        against(data, sys.argv[2], sys.argv[3])
