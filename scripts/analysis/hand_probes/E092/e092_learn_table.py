"""e092_learn_table.py <look's json> [more]: every variant's gain over the still head, points of FM's bits, per stream and in all, and by eighths of each stream's files"""
import json, sys
SKIP = ("FM", "rows", "stage", "seconds", "still")
for path in sys.argv[1:]:
    for sid, rec in json.load(open(path)).items():
        print(f"== {path.split('/')[-1]} {sid[:6]}: " + ", ".join(f"{s} {len(v['FM'])} files, still {100 * (1 - sum(v['still']) / sum(v['FM'])):.2f}" for s, v in rec.items()))
        names = [a for a in next(iter(rec.values())) if a not in SKIP]
        for a in names:
            gain = {s: (sum(v["still"]) - sum(v[a]), sum(v["FM"])) for s, v in rec.items() if a in v}
            line = "  ".join(f"{s} {100 * g / fm:+.3f}" for s, (g, fm) in gain.items())
            print(f"{a:12s} all {100 * sum(g for g, _ in gain.values()) / sum(fm for _, fm in gain.values()):+.3f}   {line}")
        for s, v in rec.items():
            n = len(v["FM"])
            for a in names:
                q = [range(g * n // 8, (g + 1) * n // 8) for g in range(8)]
                print(f"  {s} {a:12s} " + " ".join(f"{100 * sum(v['still'][k] - v[a][k] for k in i) / sum(v['FM'][k] for k in i):+.2f}" for i in q if len(i)))
