"""Which kernels a learner's fused pass spends its time in: one pass of a stream's learner (gsclab.fcgs_replay with fuse=1, as e098_fused_learner.py makes it), not captured, under torch.profiler.

    e098_fused_kernels.py <out.txt> <stream> [fused | plain]          (a guest of the card: 3 GB; the kernels have to be in ~/.cache/gsclab/compiled already)
"""
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from gsclab import fcgs_fused_kernels as K  # noqa: E402  (sets the compiler's folders before torch is there)
import torch  # noqa: E402
from gsclab import fcgs_combined_train as CT  # noqa: E402
from gsclab import fcgs_error_train as ET  # noqa: E402
from gsclab import fcgs_final as FN  # noqa: E402
from gsclab import fcgs_replay as RP  # noqa: E402
from gsclab.fcgs_error_memory import unpack  # noqa: E402

KINDS = {"matrix products (the libraries')": ("gemm", "gemv"), "the regression's elimination": ("rsqrt", "addcmul", "steps_of"), "copies": ("Memcpy", "Memset")}
ARM, CHECKPOINT = "VPADKGL.att+AT", str(ROOT / "outputs/E093/head/seed0/checkpoint.pt")
WORDS = {"head": 1e-3, "fm": 1e-4, "ramp": 64, "decay": 300, "mean": 1, "white": 1, "const": 10}


def main() -> None:
    out, s, fused = Path(sys.argv[1]), sys.argv[2], (sys.argv[3:] or ["fused"])[0] == "fused"
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    torch.set_num_threads(2)
    FN.install()
    K.settle()
    K.ask(fused)
    trained, cfg = CT.load_readers(CHECKPOINT, [ARM])
    parts = ROOT / "outputs/E092/_parts18"
    shared = torch.load(parts / "shared.pt", map_location="cpu", weights_only=False)
    scene = sorted(d for d in parts.iterdir() if d.is_dir())[0]
    r = RP.ReplayingReader(trained[ARM][s], {**WORDS, **({"fuse": 1} if fused else {})}, CT.file_rows_of(cfg), float(cfg["constants_lr"]), float(cfg["clip"]), rows=RP.ROWS[s],
                           heads_out=shared["heads_out"][s].cuda(), white=FN.coordinates_of(CHECKPOINT, ARM)[s], graphs=False)
    r.begin_stream(0, shared["q"][s].cuda())
    item = ET.loaded(scene / f"{s}_006.pt")
    f, x = unpack({k: v[: RP.ROWS[s]] for k, v in item["f"].items()}, "cuda"), item["x"][: RP.ROWS[s]].cuda().float()
    r.reader, r.fm = r.taught()
    ask = r.fused or r._loss
    one, counted = torch.ones((), device="cuda") * len(x), x.new_ones(len(x), 1)

    def work():
        with torch.enable_grad(), K.tensor_cores() if fused else nullcontext():
            ask(f, x, counted, one).backward()

    t0 = time.time()
    for _ in range(3):
        work()
    torch.cuda.synchronize()
    print(f"{s}: ready after {time.time() - t0:.0f} s", flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
        for _ in range(3):
            work()
        torch.cuda.synchronize()
    events = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and not e.name.startswith("##")]       # (the ranges that hold other kernels left out)
    total = {}
    for e in events:
        n, us = total.get(e.name, (0, 0.0))
        total[e.name] = n + 1, us + e.device_time_total
    whole = sum(us for _, us in total.values())
    lines = [f"{s}, {'fused' if fused else 'plain'}: {len(events) / 3:.0f} kernels and copies a pass of {len(x)} rows, {whole / 3e3:.1f} ms on the card"]
    lines += [f"{us / 3e3:9.2f} ms {100 * us / whole:5.1f} % {n / 3:7.1f} x  {name[:230]}" for name, (n, us) in sorted(total.items(), key=lambda kv: -kv[1][1])[:30]]
    kinds = {}
    for name, (n, us) in total.items():
        kind = next((k for k, words in KINDS.items() if any(w in name for w in words)), "the rest")
        many, of = kinds.get(kind, (0, 0.0))
        kinds[kind] = many + n, of + us
    lines[1:1] = [f"  {us / 3e3:7.2f} ms {100 * us / whole:5.1f} % {n / 3:7.1f} kernels: {kind}" for kind, (n, us) in sorted(kinds.items(), key=lambda kv: -kv[1][1])] + [""]
    products = sorted((e for e in prof.key_averages(group_by_input_shape=True) if e.key.split("::")[-1] in ("mm", "bmm", "addmm", "baddbmm") and e.self_device_time_total), key=lambda e: -e.self_device_time_total)
    lines += ["", "the matrix products by their shapes:"] + [f"{e.self_device_time_total / 3e3:9.2f} ms {e.count / 3:6.1f} x  {e.key} {[s for s in e.input_shapes if s]}" for e in products[:40]]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    out.with_suffix(".json").write_text(json.dumps({name: [n / 3, us / 3e3] for name, (n, us) in total.items()}, indent=1))
    print("\n".join(lines[:16]), flush=True)


if __name__ == "__main__":
    main()
