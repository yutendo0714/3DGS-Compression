"""Merge E084 probe 6's third start (dev's first 5 scenes, complete; its run stopped in the sixth) with the v3 run of
the remaining scenes (skip=5) into one JSON for e084_context_summary.py. Requires the same projections (their records
equal), readers, grid and settings; checks FM's and M's bits and rows of every scene against probe 4 (worst relative
difference, as the probe's own check); keeps both parts' seconds.

    python e084_context_merge.py third.json v3.json probe4.json merged.json
"""
import json
import sys


def main(first_path, rest_path, ref_path, out_path):
    a, b = json.load(open(first_path)), json.load(open(rest_path))
    for key in ("run", "basis_scenes", "basis_keep", "bases", "readers", "lams", "widths"):
        assert json.dumps(a[key], sort_keys=True) == json.dumps(b[key], sort_keys=True), key
    assert b.get("skip") == len(a["scenes"]), (b.get("skip"), len(a["scenes"]))
    assert not set(a["scenes"]) & set(b["scenes"])
    ref = json.load(open(ref_path))["scenes"]
    merged = {k: a[k] for k in ("run", "basis_scenes", "basis_keep", "bases", "readers", "lams", "widths")}
    merged["scenes"] = {**a["scenes"], **b["scenes"]}
    worst = 0.0
    for sid, parts in merged["scenes"].items():
        assert len(parts) == len(ref[sid]), sid
        for k, rec in enumerate(parts):
            for g, v in rec.items():
                for key in ("fm", "M", "rows"):
                    r = ref[sid][k][str(g)][key]
                    worst = max(worst, abs(v[key] - r) / r)
    merged["check_vs_probe4"] = worst
    merged["seconds"] = {"third start (first 5 scenes)": a.get("seconds"), "v3 (the rest)": b.get("seconds")}
    merged["sources"] = [first_path.rsplit("/", 1)[-1], rest_path.rsplit("/", 1)[-1]]
    json.dump(merged, open(out_path, "w"))
    print(f"merged {len(a['scenes'])} + {len(b['scenes'])} scenes; check against probe 4 {worst:.1e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:5]))
