import json
import sys
from pathlib import Path

import torch

base = Path(sys.argv[1])
ok = True
for arm in ("VM", "VD"):
    got = {}
    for run in ("old", "new", "stopped"):
        d = base / f"{arm}_{run}"
        if not (d / "results.json").exists():
            print(arm, run, "missing"); ok = False
            continue
        c = torch.load(d / "checkpoint.pt", map_location="cpu", weights_only=False)
        weights = {**{f"{n}.{k}": v for n, s in c["fcgs"].items() for k, v in s.items()}, **{f"extra.{k}": v for k, v in c["extra"].items()}}
        records = [{k: v for k, v in json.loads(l).items() if k != "seconds"} for l in (d / "metrics.jsonl").read_text().splitlines()]
        r = json.loads((d / "results.json").read_text())["fcgs_geo"]
        got[run] = (weights, records, r)
        print(arm, run, len(records), "records; last", records[-1], "; seconds", r["train_seconds"], "; earlier attempt:", r.get("earlier_attempt"))
    for run in ("new", "stopped"):
        if "old" in got and run in got:
            a, b = got["old"], got[run]
            w = a[0].keys() == b[0].keys() and all(torch.equal(a[0][k], b[0][k]) for k in a[0])
            print(f"{arm}: {run} vs old: weights {'equal' if w else 'DIFFERENT'} ({len(a[0])} tensors), records "
                  f"{'equal' if a[1] == b[1] else 'DIFFERENT'}, dev bits {'equal' if a[2]['dev'] == b[2]['dev'] else 'DIFFERENT'}")
            ok &= w and a[1] == b[1] and a[2]["dev"] == b[2]["dev"]
print("ALL SAME" if ok else "SOME DIFFERENT")
