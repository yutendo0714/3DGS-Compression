"""Extra descriptive numbers for E084 hand probe 8 (e084_token_adapt_probe.py), from its full JSON:
  - pTa+bits against FMa_H_0.0001 (what the sent token adds on top of the large adaptation), paired per scene;
  - the overlap of the two gains (pT+bits + FMa - pTa+bits, against FM);
  - per stream and stage, every variant against FM (stage 1 is where the decoder-side learners lose);
  - pTa against pT per stage.
Gains are 100 * (1 - new / base) %; positive means fewer bits.  python e084_token_adapt_extra.py full.json
"""
import json
import sys
from collections import defaultdict

import numpy as np

STREAMS = ("fea", "feq", "geo")
TOKEN_BITS = 256 * 8 + 16


def gain(new, base):
    return 100.0 * (1.0 - new / base)


def paired(vals):
    a = np.array(vals)
    se = a.std(ddof=1) / np.sqrt(len(a))
    return f"{a.mean():+.3f} +- {se:.3f} %, {(a > 0).sum()}/{len(a)} below, {a.min():+.3f} .. {a.max():+.3f}"


def main(path):
    d = json.load(open(path))
    scenes = d["scenes"]
    names = list(d["variants"])
    tot = defaultdict(lambda: defaultdict(float))       # (scene, stream, stage) -> key -> bits
    for sid, parts in scenes.items():
        for p in parts:
            for s, stages in p.items():
                for g, r in stages.items():
                    for k, v in r.items():
                        tot[(sid, s, int(g))][k] += v
                    for sent, derived in (("pT", "pT+bits"), ("pTa_H_0.0001", "pTa+bits")):
                        tot[(sid, s, int(g))][derived] += r[sent] + (TOKEN_BITS if str(g) == "0" else 0.0)

    def agg(flt):
        t = defaultdict(float)
        for (sid, s, g), r in tot.items():
            if flt(sid, s, g):
                for k, v in r.items():
                    t[k] += v
        return t

    allt = agg(lambda *a: True)
    print("against FM, all:", ", ".join(f"{k} {gain(allt[k], allt['fm']):+.3f}" for k in names + ["pT+bits", "pTa+bits"]))
    print(f"pTa+bits against FMa_H_0.0001, all: {gain(allt['pTa+bits'], allt['FMa_H_0.0001']):+.3f} %")
    per = [gain(agg(lambda a, s, g, x=sid: a == x)["pTa+bits"], agg(lambda a, s, g, x=sid: a == x)["FMa_H_0.0001"])
           for sid in scenes]
    print("  per scene:", paired(per))
    for s in STREAMS:
        t = agg(lambda a, x, g, s=s: x == s)
        print(f"  {s}: {gain(t['pTa+bits'], t['FMa_H_0.0001']):+.3f} %")
    ov = gain(allt["pT+bits"], allt["fm"]) + gain(allt["FMa_H_0.0001"], allt["fm"]) - gain(allt["pTa+bits"], allt["fm"])
    print(f"overlap against FM (pT+bits + FMa - pTa+bits): {ov:.3f} points of pT+bits' "
          f"{gain(allt['pT+bits'], allt['fm']):.3f}")
    print("per stream and stage, against FM (pT and pTa without the token's bits):")
    for s in STREAMS:
        for g in range(4):
            t = agg(lambda a, x, y, s=s, g=g: x == s and y == g)
            print(f"  {s} stage {g}: " + ", ".join(f"{k} {gain(t[k], t['fm']):+.3f}" for k in names)
                  + f"; pTa vs pT {gain(t['pTa_H_0.0001'], t['pT']):+.3f}")
    print("per stage, all streams: pTa vs pT " + ", ".join(
        f"{g}: {gain(agg(lambda a, x, y, g=g: y == g)['pTa_H_0.0001'], agg(lambda a, x, y, g=g: y == g)['pT']):+.3f}"
        for g in range(4)))
    sec = d.get("scene_seconds", {})
    if sec:
        print("scene seconds:", ", ".join(f"{k[:8]} {v:.0f}" for k, v in sec.items()), f"; total {sum(sec.values()):.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
