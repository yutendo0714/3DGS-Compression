"""Join E084 probe 9's two full-run JSONs (12-18): the first full run (12:43, killed by the 13:23 reboot after dev's
first scene) and the resumed run (skip=K, the remaining scenes). Requires the same run, variants, copies, lr, clip,
chunk and numbers; disjoint scenes, the second starting where the first ends (skip = the first's scene count); joins
scenes, start_check, check_vs_e084 and check_vs_probe7 in dev's order; records both runs' seconds.

    python e084_stage_adapt_merge.py first.json rest.json merged.json
"""
import json
import sys

a, b = (json.load(open(p)) for p in sys.argv[1:3])
for k in ("run", "variants", "copies", "lr", "clip", "chunk", "numbers"):
    assert a[k] == b[k], k
assert b.get("skip") == len(a["scenes"]), (b.get("skip"), len(a["scenes"]))
assert not set(a["scenes"]) & set(b["scenes"])
out = {k: v for k, v in a.items() if k not in ("scenes", "start_check", "check_vs_e084", "check_vs_probe7", "seconds")}
for k in ("scenes", "start_check", "check_vs_e084", "check_vs_probe7"):
    out[k] = {**a.get(k, {}), **b.get(k, {})}
out["seconds"] = {"first full run (12:43, killed after its first scene)": a.get("seconds"),
                  "resumed run (the rest)": b.get("seconds")}
out["sources"] = sys.argv[1:3]
json.dump(out, open(sys.argv[3], "w"))
print(f"merged {len(a['scenes'])} + {len(b['scenes'])} scenes; check_vs_e084 worst "
      f"{max(out['check_vs_e084'].values()):.1e}, check_vs_probe7 worst {max(out['check_vs_probe7'].values()):.1e}")
