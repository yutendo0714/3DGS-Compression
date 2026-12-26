"""Are all numbers of E092's row files finite, and how large do they get? One file with a NaN would stop a training of many hours at whatever step draws the row.

    python e092_rows_finite.py <folder with *.pt> <out.json> [threads a file]

The report goes on where a stopped one left off. Per field of a stream: the largest absolute value over all files, and the files that hold a number that is not finite."""
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(1, "/workspace/3DGS-Compression/src")
from gsclab.fcgs_error_train import loaded  # noqa: E402

torch.set_num_threads(2)
folder, out, threads = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 3
files = sorted(folder.glob("*.pt"))
rep = json.loads(out.read_text()) if out.exists() else {"folder": str(folder), "seen": [], "largest": {}, "bad": {}, "rows": {}}
seen, t0 = set(rep["seen"]), time.time()
for i, p in enumerate(files):
    if p.name in seen:
        continue
    item = loaded(p, threads)
    for s, f in item.items():
        if not isinstance(f, dict):
            continue
        fields = {**f.get("f", {}), **{k: v for k, v in f.items() if k != "f"}}
        for k, v in fields.items():
            if not torch.is_tensor(v) or not v.numel():
                continue
            key = f"{s}.{k}"
            if v.is_floating_point():
                n = int((~torch.isfinite(v)).sum())
                if n:
                    rep["bad"].setdefault(p.name, {})[key] = n
                v = torch.nan_to_num(v, 0, 0, 0)
            rep["largest"][key] = max(rep["largest"].get(key, 0.0), float(max(v.max(), -v.min())))
        rep["rows"][s] = rep["rows"].get(s, 0) + len(f["x"])
    rep["seen"].append(p.name)
    if i % 10 == 9 or p is files[-1]:
        out.write_text(json.dumps(rep, indent=1))
        print(f"{len(rep['seen'])}/{len(files)} files, {time.time() - t0:.0f} s, not finite in {len(rep['bad'])}", flush=True)
out.write_text(json.dumps(rep, indent=1))
print("not finite:", rep["bad"] or "none", flush=True)
print("largest:", {k: round(v, 3) for k, v in rep["largest"].items()}, flush=True)
