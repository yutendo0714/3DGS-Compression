"""Summary of E084 hand probe 8 (e084_token_adapt_probe.py; descriptive). Gains are 100 * (1 - variant / base) %:
positive means fewer bits.

    python e084_token_adapt_summary.py full.json [smoke.json time_none.json time_FMa.json]

Prints the checks (FM against E084's evaluation, pT against E077's, To's start, FMa_H_0.0001 against probe 7, the
learnt states' digests of the same scene across the runs given), the timed passes, then per variant against FM (all,
per stream, per stage, part 0 and later parts, per scene), and the two questions' comparisons:
  1. pTa_H_0.0001 against pT, beside FMa_H_0.0001 against FM (how much of the adaptation remains on the sent token);
  2. To against FM, against pT and against FMa_H_0.0001 (a token-sized adaptation learnt at the decoder);
both also per part index and per scene (paired over the scenes: mean +- SE, how many scenes, range).
The sent token's own bits (E077: 256 x 8 + 16 = 2,064 per part and stream) are not in pT's and pTa's bits; the rows
"pT+bits" and "pTa+bits" add them (to stage 0 of each part and stream), for the comparisons with FM and To.
"""
import json
import sys
from collections import defaultdict

import numpy as np

STREAMS = ("fea", "feq", "geo")
TOKEN_BITS = 256 * 8 + 16                      # gsclab.fcgs_token.token_bits(256)


def gain(new, base):
    return 100.0 * (1.0 - new / base)


def totals(parts, key_filter=lambda i, s, g: True):
    t = defaultdict(float)
    for i, p in enumerate(parts):
        for s, stages in p.items():
            for g, r in stages.items():
                if key_filter(i, s, g):
                    for k, v in r.items():
                        t[k] += v
    return t


def paired(vals):
    a = np.array(vals)
    n = len(a)
    se = a.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
    return f"{a.mean():+.3f} +- {se:.3f} %, {(a > 0).sum()}/{n} below, {a.min():+.3f} .. {a.max():+.3f}"


def main(argv):
    d = json.load(open(argv[0]))
    names = list(d["variants"])
    scenes = d["scenes"]
    for sent, derived in (("pT", "pT+bits"), ("pTa_H_0.0001", "pTa+bits")):
        if sent in names:
            names.append(derived)
            for parts in scenes.values():
                for p in parts:
                    for stages in p.values():
                        for g, r in stages.items():
                            r[derived] = r[sent] + (TOKEN_BITS if str(g) == "0" else 0.0)
    rows = sum(totals(p)["rows"] for p in scenes.values())
    print(f"{len(scenes)} scenes, {sum(len(p) for p in scenes.values())} parts, rows {rows:.0f}; {d.get('seconds')} s")
    print("checks (worst relative difference per scene):")
    for key, what in (("check_vs_e084", "FM and rows against E084's evaluation"),
                      ("check_vs_e077", "pT against E077's FMpT"),
                      ("check_vs_probe7", "FMa_H_0.0001 against probe 7")):
        c = d.get(key, {})
        print(f"  {what}: " + (f"worst {max(c.values()):.1e} over {len(c)} scenes; "
                               + ", ".join(f"{k[:8]} {v:.1e}" for k, v in c.items()) if c else "none"))
    sc = d.get("start_check", {})
    print("  To's start against FM's fourth: worst "
          + (f"{max(v for x in sc.values() for v in x.values()):.1e}" if sc else "none"))
    print("numbers adapted: " + "; ".join(f"{s} " + ", ".join(f"{n} {v:,}" for n, v in d["numbers"][s].items())
                                          for s in STREAMS))
    runs = [("full", d)] + [(path.rsplit("/", 1)[-1], json.load(open(path))) for path in argv[1:]]
    first = next(iter(scenes))
    digests = defaultdict(dict)
    for label, r in runs:
        for s, per in r.get("hashes", {}).get(first, {}).items():
            for n, h in per.items():
                if h is not None:
                    digests[(s, n)][label] = h
    if len(runs) > 1:
        print(f"learnt states at the end of {first[:8]} (SHA-256 prefixes) across the runs:")
        for (s, n), per in sorted(digests.items()):
            same = len(set(per.values())) == 1
            print(f"  {s} {n}: {'equal' if same else 'DIFFERENT'} in {len(per)} runs ({', '.join(per)})")
        for label, r in runs[1:]:
            ss = r.get("scene_seconds", {})
            print(f"  {label}: variants {r['variants'] or 'none'}, {first[:8]} {ss.get(first)} s; checks e084 "
                  f"{r.get('check_vs_e084', {}).get(first)}, probe7 {r.get('check_vs_probe7', {}).get(first)}")
        full_first = d["scene_seconds"].get(first)
        print(f"  full run: {first[:8]} {full_first} s with every variant")

    print("\nvariant         all       fea      feq      geo    stage0  stage1  stage2  stage3   part0  parts1+   "
          "per scene")
    for n in names:
        tot = defaultdict(float)
        for parts in scenes.values():
            for k, v in totals(parts).items():
                tot[k] += v
        cells = [gain(tot[n], tot["fm"])]
        for s in STREAMS:
            t = defaultdict(float)
            for parts in scenes.values():
                for k, v in totals(parts, lambda i, ss, g, s=s: ss == s).items():
                    t[k] += v
            cells.append(gain(t[n], t["fm"]))
        for g in "0123":
            t = defaultdict(float)
            for parts in scenes.values():
                for k, v in totals(parts, lambda i, ss, gg, g=g: str(gg) == g).items():
                    t[k] += v
            cells.append(gain(t[n], t["fm"]))
        for later in (False, True):
            t = defaultdict(float)
            for parts in scenes.values():
                for k, v in totals(parts, lambda i, ss, gg, later=later: (i > 0) == later).items():
                    t[k] += v
            cells.append(gain(t[n], t["fm"]) if t["fm"] else float("nan"))
        per = [gain(totals(p)[n], totals(p)["fm"]) for p in scenes.values()]
        print(f"{n:<14} " + " ".join(f"{c:+7.3f}" for c in cells) + "   " + paired(per))

    def compare(a, b, c, e, label):
        """per scene: gain of a over b, beside gain of c over e."""
        x = [gain(totals(p)[a], totals(p)[b]) for p in scenes.values()]
        y = [gain(totals(p)[c], totals(p)[e]) for p in scenes.values()]
        tot = defaultdict(float)
        for parts in scenes.values():
            for k, v in totals(parts).items():
                tot[k] += v
        r = np.corrcoef(x, y)[0, 1] if len(x) > 2 else float("nan")
        print(f"  {label}: {a} vs {b} {gain(tot[a], tot[b]):+.3f} % (per scene {paired(x)}); {c} vs {e} "
              f"{gain(tot[c], tot[e]):+.3f} % (per scene {paired(y)}); ratio of totals "
              f"{gain(tot[a], tot[b]) / gain(tot[c], tot[e]):.2f}; correlation over scenes {r:+.2f}")
        for s in STREAMS:
            t = defaultdict(float)
            for parts in scenes.values():
                for k, v in totals(parts, lambda i, ss, g, s=s: ss == s).items():
                    t[k] += v
            print(f"      {s}: {a} vs {b} {gain(t[a], t[b]):+.3f} %, {c} vs {e} {gain(t[c], t[e]):+.3f} %")

    print("\nquestion 1 (the adaptation on top of the sent token):")
    if {"pTa_H_0.0001", "pT", "FMa_H_0.0001"} <= set(names):
        compare("pTa_H_0.0001", "pT", "FMa_H_0.0001", "fm", "on the token / on FM")
        compare("pTa+bits", "fm", "FMa_H_0.0001", "fm", "both against FM (the token's bits included)")
    print("question 2 (a token learnt at the decoder):")
    for to in [n for n in names if n.startswith("To_")]:
        compare(to, "fm", "pT+bits", "fm", f"{to} against the sent token (its bits included)")
        compare(to, "fm", "FMa_H_0.0001", "fm", f"{to} against the large adaptation")

    print("\nby part index (scenes with that part), against FM unless named:")
    pairs = [(n, "fm") for n in names] + [("pTa_H_0.0001", "pT")]
    for a, b in pairs:
        if a not in names or (b != "fm" and b not in names):
            continue
        byp = defaultdict(lambda: [0.0, 0.0])
        for parts in scenes.values():
            for i, p in enumerate(parts):
                t = totals([p])
                byp[i][0] += t[b]
                byp[i][1] += t[a]
        cells = [f"{i}: {gain(v[1], v[0]):+.3f} % ({sum(len(ps) > i for ps in scenes.values())})"
                 for i, v in sorted(byp.items())]
        print(f"  {a} vs {b}: " + ", ".join(cells))


if __name__ == "__main__":
    main(sys.argv[1:])
