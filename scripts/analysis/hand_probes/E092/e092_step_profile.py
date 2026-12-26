"""Where the time of a training step of the combined readers goes (E092's cost; not an experiment): per stream and batch size, one
arm's forward pass, backward pass and clipping on rows of E091's files: wall time a step (after warm-up, synchronised around 5 steps),
the kernels' own time on the card and their number (torch.profiler, one step), and the time the CPU takes to hand the step over.

Usage (PYTHONPATH src): python e092_step_profile.py cap_gb rows_dir out.json [arms [batches [key=value of the config ...]]]
"""
import json
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from gsclab import fcgs_combined_train as CT
from gsclab import fcgs_memory_train as T
from gsclab.fcgs_error_memory import unpack

STREAMS = ("fea", "feq", "geo")


def main() -> None:
    cap, rows, out = float(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    arms = (sys.argv[4] if len(sys.argv) > 4 else "EPA.net").split(",")
    batches = [int(b) for b in (sys.argv[5] if len(sys.argv) > 5 else "1024,2048,4096").split(",")]
    torch.cuda.set_per_process_memory_fraction(cap / 23.99)
    cfg = T.load_config("/workspace/3DGS-Compression/configs/fcgs/e092.yaml", ["seed=0", *sys.argv[6:]])
    files = sorted((rows / "seed0" / "train").glob("*.pt"))[:2]
    items = [torch.load(f, weights_only=True, map_location="cpu") for f in files]
    res = {"options": sys.argv[6:], "steps": []}
    for arm, batch in ((a, b) for a in arms for b in batches):
        for s in STREAMS:
            torch.manual_seed(0)
            r = CT.reader_of(arm, s, "M", 0, cfg).cuda()
            opt = torch.optim.Adam(r.parameters(), lr=1e-3, fused=True)
            n = batch // len(items)
            packed = {k: torch.cat([p[s]["f"][k][:n] for p in items]) for k in items[0][s]["f"]}
            x = torch.cat([p[s]["x"][:n] for p in items]).cuda().float()
            f = unpack(packed, "cuda")

            def step():
                opt.zero_grad(set_to_none=True)
                loss = r.bits(f, x).sum() / x.shape[0]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(r.parameters(), 1.0)
                opt.step()

            torch.cuda.reset_peak_memory_stats()
            try:
                for _ in range(3):
                    step()
            except torch.OutOfMemoryError:
                print({"batch": batch, "stream": s, "arm": arm, "out of memory at": f"{cap} GB"}, flush=True)
                del r, opt, f, x, packed
                torch.cuda.empty_cache()
                continue
            torch.cuda.synchronize()
            t0, handed = time.perf_counter(), 0.0
            for _ in range(5):
                t1 = time.perf_counter()
                step()
                handed += time.perf_counter() - t1
            torch.cuda.synchronize()
            wall = (time.perf_counter() - t0) / 5
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                step()
                torch.cuda.synchronize()
            kernels = [e for e in prof.events() if e.device_type.name == "CUDA"]
            by_name: dict = {}
            for e in kernels:
                k = by_name.setdefault(e.name, [0, 0.0])
                k[0] += 1
                k[1] += e.device_time / 1000
            top = sorted(by_name.items(), key=lambda v: -v[1][1])[:8]
            line = {"arm": arm, "batch": batch, "stream": s, "wall_ms": round(1000 * wall, 1), "handed_over_ms": round(200 * handed, 1),
                    "kernels": len(kernels), "kernel_ms": round(sum(v[1] for v in by_name.values()), 1), "peak_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 3),
                    "top": [(k[:80], c, round(ms, 2)) for k, (c, ms) in top]}
            res["steps"].append(line)
            print({k: v for k, v in line.items() if k != "top"}, flush=True)
            for t in line["top"]:
                print("    ", t, flush=True)
            del r, opt, f, x, packed
            torch.cuda.empty_cache()
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
