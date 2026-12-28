"""The heads' matrix products on the card's tensor cores (torch.backends.cuda.matmul.allow_tf32: the factors rounded to 10 bits of mantissa, the sums in single precision) against single precision:
how much faster is a pass that learns and one that only answers, and what does it change: the bits of a trained head on dev's drawn rows, and its gradients. Plain kernels, captured graphs, the two
settings taking turns. Only the heads' products are touched: FM's networks stay as they are.

    e098_tensor_cores.py <out.json> [rounds, default 16] [rows a pass, default 512]                    (a guest of the card: 3.5 GB; a minute or two)
"""
import json
import os
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
from gsclab import fcgs_combined_train as CT  # noqa: E402
from gsclab import fcgs_error_train as ET  # noqa: E402
from gsclab import fcgs_refined_train as RT  # noqa: E402
from gsclab import fcgs_third_stage as TS  # noqa: E402
from gsclab.fcgs_error_memory import STREAMS, unpack  # noqa: E402
from gsclab.fcgs_passes import captured  # noqa: E402

HEAD, CHECKPOINT = "VPADKGL.att+AT", ROOT / "outputs/E093/head/seed0/checkpoint.pt"


@contextmanager
def tensor_cores(on: bool):
    was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = on
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = was


def main() -> None:
    out, rounds, rows = Path(sys.argv[1]), int((sys.argv[2:] or ["16"])[0]), int((sys.argv[3:] or ["512"])[0])
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    torch.set_num_threads(2)
    CT.reader_of = RT.reader_of
    readers, _ = CT.load_readers(str(CHECKPOINT), [HEAD])
    item = ET.loaded(sorted((ROOT / "outputs/E092/rows/R/seed0/dev").glob("67eedb3b82b1*_0.pt"))[0])
    found = {"head": HEAD, "rows": rows, "streams": {}}
    for s in STREAMS:
        f, x = unpack(item[s]["f"], "cuda"), item[s]["x"].cuda().float()
        r, q, rec = readers[HEAD][s].requires_grad_(True), torch.ones(item[s]["x"].shape[1], device="cuda"), {}
        for p in r.parameters():
            p.grad = torch.zeros_like(p)
        bits = {}
        for on in (False, True):                                         # the whole file's bits under the trained head
            with torch.no_grad(), tensor_cores(on):
                bits[on] = torch.cat([TS.answer(r, {k: v[a: a + rows] for k, v in f.items()}, x[a: a + rows], q)[0] for a in range(0, len(x), rows)])
        a, b = bits[False].double(), bits[True].double()
        rec["bits a row"], rec["bits, tensor cores over single precision - 1"] = float(a.sum(1).mean()), float(b.sum() / a.sum() - 1)
        rec["a row's bits apart (rms)"], rec["the furthest symbol's"] = float((b - a).sum(1).pow(2).mean().sqrt()), float((b - a).abs().max())
        some, xs, pool, graphs, grads = {k: v[:rows].clone() for k, v in f.items()}, x[:rows].clone(), torch.cuda.graph_pool_handle(), {}, {}

        def learns():
            torch._foreach_zero_([p.grad for p in r.parameters()])
            with torch.enable_grad():
                (r.bits(some, xs).sum() / rows).backward()

        def answers():
            with torch.no_grad():
                TS.answer(r, some, xs, q)

        for name, work in (("learns", learns), ("answers", answers)):
            for on in (False, True):
                with tensor_cores(on):
                    for _ in range(2):
                        work()
                    graphs[name, on] = captured(work, pool)
        for on in (False, True):
            graphs["learns", on].replay()
            torch.cuda.synchronize()
            grads[on] = torch.cat([p.grad.flatten() for p in r.parameters()]).double()
            graphs["learns", on].replay()
            torch.cuda.synchronize()
            rec[f"the same twice, {'tensor cores' if on else 'single precision'}"] = bool(torch.equal(grads[on], torch.cat([p.grad.flatten() for p in r.parameters()]).double()))
        rec["gradients apart, as a share of their norm"] = float((grads[True] - grads[False]).norm() / grads[False].norm())
        ms = {k: [] for k in graphs}
        for i in range(rounds):
            for k in list(graphs)[:: 1 if i % 2 else -1]:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(4):
                    graphs[k].replay()
                torch.cuda.synchronize()
                ms[k].append(1e3 * (time.perf_counter() - t0) / 4)
        rec["ms a pass"] = {f"{name}, {'tensor cores' if on else 'single precision'}": [round(statistics.median(v), 2), round(statistics.mean(v), 2)] for (name, on), v in ms.items()}
        found["streams"][s] = rec
        print(s, json.dumps(rec, indent=1), flush=True)
        del graphs, f, x, some, xs
        torch.cuda.empty_cache()
    found["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
    print(f"peak {found['peak_gib']:.2f} GiB")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=1))


if __name__ == "__main__":
    main()
