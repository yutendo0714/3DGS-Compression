"""A training step of the memory line as it is now (gsclab.fcgs_memory_train.train's inner loop), on one small part: wall time,
kernels launched, waits, kernel time by operation and by stream. Args: arm, steps to time."""
import sys, time
import torch
from torch.profiler import ProfilerActivity, profile, record_function
from gsclab import fcgs_memory_train as mt
from gsclab.fcgs_dict import STREAMS
from gsclab.fcgs_train import scene_id, splits

arm = sys.argv[1]
torch.cuda.set_per_process_memory_fraction(float(sys.argv[2]) / 23.99)
cfg = mt.load_config("/workspace/3DGS-Compression/configs/fcgs/e084.yaml", [f"arm={arm}", "seed=0"])
chunk = cfg["train_chunk"]
print({k: cfg[k] for k in ("batch", "train_chunk", "candidates", "components", "width")}, flush=True)
model, extras = mt.base(0)
heads = mt.heads_of(arm, 0, cfg)
small = [p for p in splits()["dev"] if scene_id(p).startswith("23a1c81013")]
buf = mt.MemoryBuffer(small, 1, 0, cfg["keep"], arm, cfg["candidates"])
buf.refresh(model, extras)
buf.start(cfg["batch"], torch.Generator().manual_seed(0), pin=True)
trainable = [q for h in heads.values() for q in h.parameters()]
opt = torch.optim.Adam(trainable, lr=cfg["lr"])


def step():
    with record_function("wait for the batch"):
        rows, gaussians = buf.next()
    opt.zero_grad(set_to_none=True)
    sums = torch.zeros(2, len(STREAMS), dtype=torch.float64, device="cuda")
    for si, s in enumerate(STREAMS):
        rb = rows[s]
        n = rb["x"].shape[0]
        with record_function(f"{s} rows and FM"):
            r_all = mt.rows_of(rb, slice(0, n), "cuda")
            comps_all, ys_all = mt.base_components(model, extras[s], s, r_all)
        for a in range(0, n, chunk):
            sl = slice(a, min(a + chunk, n))
            r = {k: v[sl] for k, v in r_all.items()}
            fm_part = ([tuple(t[sl] for t in c) for c in comps_all], [y[sl] for y in ys_all])
            with record_function(f"{s} features"):
                f = mt.feats_of(rb, sl, "cuda")
            with record_function(f"{s} forward"):
                b = mt.rows_bits(model, extras[s], heads[s], s, r, f, base=fm_part).sum() / gaussians
            with record_function(f"{s} backward"):
                b.backward()
            sums[0, si] += b.detach().double() * gaussians
    with record_function("the wait"):
        out = sums.cpu()
    with record_function("clip and Adam"):
        torch.nn.utils.clip_grad_norm_(trainable, cfg["clip"], error_if_nonfinite=True)
        opt.step()
    return {s: rows[s]["x"].shape[0] for s in STREAMS}


for _ in range(3):
    n = step()
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(8):
    step()
torch.cuda.synchronize()
print(f"{arm}: rows {n}; {(time.perf_counter() - t0) / 8:.3f} s a step; peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False) as prof:
    for _ in range(2):
        step()
    torch.cuda.synchronize()
av = prof.key_averages()
kern = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
print("kernels and copies on the GPU in 2 steps:", len(kern), "total ms", round(sum(e.device_time_total if hasattr(e, "device_time_total") else e.cuda_time_total for e in kern) / 1000, 1))
names = [e for e in av if any(w in e.key for w in (*(f"{s} " for s in STREAMS), "the wait", "clip and Adam", "wait for the batch"))]
for e in names:
    print(f"  {e.key:22s} cpu {e.cpu_time_total / 2000:8.1f} ms  gpu {getattr(e, 'device_time_total', 0) / 2000:8.1f} ms a step")
print(av.table(sort_by="self_cuda_time_total", row_limit=16, max_name_column_width=60), flush=True)
buf.close()
