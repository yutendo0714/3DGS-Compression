"""E084 hand probe (a plumbing check; not part of any verdict), 2026-12-16 after M seed 0's final evaluation ran out
of its 4 GB (07:09; on a dev part heavier than the training curve's first parts). With the evaluation changed to
keep one stream's tensors on the GPU at a time (gsclab.fcgs_memory_train.part_bits / stream_bits / stream_view):
  A. the training curve's evaluation at 20,000 steps (the first part of the first 5 dev scenes) again from M seed 0's
     checkpoint: the bits must equal metrics.jsonl's 20,000-step record exactly (the change moves tensors only);
  B. every part of dev's heaviest scene (index 11, e4ef095f: 85.7 % of its rows in the fea stream, the largest
     share among the 20) under the same cap: each part's peak of allocated GPU memory and seconds.
Usage (CWD third_party/COSA-GS, PYTHONPATH as gsclab.launch): python e084_eval_memory_probe.py [cap_gb] [out.json]
"""
import json
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
CAP = float(sys.argv[1]) if len(sys.argv) > 1 else 3.5
OUT = sys.argv[2] if len(sys.argv) > 2 else "e084_eval_memory_probe.json"
CARD = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
torch.cuda.set_per_process_memory_fraction(CAP / CARD)

from gsclab import fcgs_memory_train as T                        # noqa: E402
from gsclab.fcgs_train import parts_of, scene_id, splits          # noqa: E402

ROOT = "/workspace/3DGS-Compression"
RUN = f"{ROOT}/outputs/E084/phase1/lmb0.0004/M_seed0"
cfg = T.load_config(f"{ROOT}/configs/fcgs/e084.yaml",
                    ["arm=M", "seed=0", "steps=20000", f"checkpoint={RUN}/checkpoint.pt"])
model, extras, heads = T.trained_heads(cfg)
dev = splits()["dev"]
logged = [json.loads(line) for line in open(f"{RUN}/metrics.jsonl") if "test_dev_bits" in line]
logged = [r for r in logged if r["iteration"] == 20000][-1]
out = {"cap_gib": CAP, "card_gib": round(CARD, 3), "A": {}, "B": {}}

t0 = time.time()
first = T.evaluate(model, extras, heads, dev[:5], "M", cfg, first_part_only=True, peaks=True)
ideal = sum(v[s]["ideal"] for v in first.values() for s in T.STREAMS)
fm = sum(v[s]["fm"] for v in first.values() for s in T.STREAMS)
out["A"] = {"seconds": round(time.time() - t0), "ideal": ideal, "fm": fm, "logged_ideal": logged["test_dev_bits"],
            "logged_fm": logged["test_dev_fm_bits"], "equal": ideal == logged["test_dev_bits"]
            and fm == logged["test_dev_fm_bits"],
            "peaks": {sid[:8]: v["peak_gib"] for sid, v in first.items()},
            "rows": {sid[:8]: {s: v[s]["rows"] for s in T.STREAMS} for sid, v in first.items()}}
print("A", json.dumps(out["A"]), flush=True)
json.dump(out, open(OUT, "w"), indent=1)

ply = dev[11]
xyz, fea, count = parts_of(ply, device="cpu")
for k in range(count):
    t1 = time.time()
    try:
        r = T.part_bits(model, extras, heads, xyz, fea, k, "M", cfg, f"{scene_id(ply)}/{k}", peaks=True)
        rec = {"seconds": round(time.time() - t1), "peak_gib": r["peak_gib"], "gaussians": r["gaussians"],
               "rows": {s: r[s]["rows"] for s in T.STREAMS},
               "saving": {s: 100.0 * (1 - r[s]["ideal"] / r[s]["fm"]) for s in T.STREAMS}}
    except torch.OutOfMemoryError as e:
        rec = {"oom": str(e)[:300], "allocated_gib": round(torch.cuda.memory_allocated() / 2 ** 30, 3),
               "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3)}
    out["B"][f"{scene_id(ply)[:8]}/{k}"] = rec
    print("B", k, json.dumps(rec), flush=True)
    json.dump(out, open(OUT, "w"), indent=1)
    if "oom" in rec:
        break
print("done", round(time.time() - t0), flush=True)
