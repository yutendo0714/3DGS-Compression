"""cmp_same.py: the stored learners' gains on last.json's very files (found by FM's bits), by stage 0 and the later stages"""
import json, glob
from pathlib import Path
S = Path(__file__).parent
ref = next(iter(json.loads((S / "last.json").read_text()).values()))
for s in ("fea", "feq", "geo"):
    want = {round(b, 1): i for i, b in enumerate(ref[s]["FM"])}
    for name in ("replay", "white", "trial4", "grow", "last", "apart_fm", "dict64"):
        r = next(iter(json.loads((S / f"{name}.json").read_text()).values()))
        v = r.get(s)
        if v is None:
            continue
        keep = [(i, want[round(b, 1)]) for i, b in enumerate(v["FM"]) if round(b, 1) in want]
        if not keep:
            print(s, name, "no common files"); continue
        fm = sum(v["FM"][i] for i, _ in keep)
        for a, b in v.items():
            if a in ("FM", "still", "stage", "rows") or not isinstance(b, list) or len(b) != len(v["FM"]) or not a.endswith("~"):
                continue
            g = 100 * sum(v["still"][i] - b[i] for i, _ in keep) / fm
            parts = []
            for zero in (True, False):
                k = [i for i, j in keep if (ref[s]["stage"][j] == 0) == zero]
                f = sum(v["FM"][i] for i in k)
                parts.append(100 * sum(v["still"][i] - b[i] for i in k) / f if f else float("nan"))
            print(f"{s} {name:9s} {len(keep):3d} common files {a:14s} {g:+.3f}  stage 0 {parts[0]:+.3f}, later {parts[1]:+.3f}")
