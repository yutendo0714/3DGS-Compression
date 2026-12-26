"""python e092_by_quarter.py <results of e092_closed_form.py / e092_last_layer.py> [variant ...]: the gain of a variant over the still head (points of FM's bits) in each quarter of a stream's files, and in all."""
import json, sys
r = json.load(open(sys.argv[1]))
r = r.get("scenes", r)                                                # (e092_adapt_probe.py's results keep the scenes one level down)
for sc, rec in r.items():
    names = sys.argv[2:] or [n for n in rec["geo"] if n not in ("FM", "rows", "stage", "seconds", "still")]
    for v in names:
        out = []
        for s in ("fea", "feq", "geo"):
            still, new, fm = rec[s]["still"], rec[s][v], rec[s]["FM"]
            n = len(fm)
            cuts = [round(n * i / 4) for i in range(5)]
            q = [100 * (sum(still[a:b]) - sum(new[a:b])) / sum(fm[a:b]) for a, b in zip(cuts, cuts[1:])]
            out.append(f"{s} " + "/".join(f"{x:+.2f}" for x in q))
        print(sc[:6], f"{v:18s}", "  ".join(out))
