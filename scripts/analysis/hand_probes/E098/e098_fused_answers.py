"""How fast the final head answers for more rows at once, and with its kernels fused by torch.compile, against the way it is asked now (gsclab.fcgs_passes.Answers: 1,024 rows of fea, 512 of feq,
2,048 of geo as a captured CUDA graph). Nothing learns here. For every stream and variant: milliseconds per 1,024 rows (whole captured graphs, the variants taking turns), whether two replays give the
same bits (and, by a digest, whether another process does), and how far the bits are from the present way's.

    e098_fused_answers.py <out.json> [rounds, default 12] [tuned: 1 times the configurations of the kernels that have no choice yet and keeps the choices, default 0]
                                                              (a guest of the card: 4 GB; the first run compiles for minutes, the kernels are kept in ~/.cache/gsclab/compiled)
"""
import hashlib
import json
import os
import statistics
import sys
import time
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
KEPT = Path.home() / ".cache/gsclab/compiled"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(KEPT / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(KEPT / "triton"))
import torch  # noqa: E402

sys.path.insert(0, str(ROOT / "src"))
from gsclab import fcgs_combined_train as CT  # noqa: E402
from gsclab import fcgs_error_train as ET  # noqa: E402
from gsclab import fcgs_fused_kernels as K  # noqa: E402
from gsclab import fcgs_refined_train as RT  # noqa: E402
from gsclab import fcgs_third_stage as TS  # noqa: E402
from gsclab.fcgs_error_memory import STREAMS, unpack  # noqa: E402
from gsclab.fcgs_passes import captured  # noqa: E402

NOW = {"fea": 1024, "feq": 512, "geo": 2048}
HEAD = "VPADKGL.att+AT"


class Way:
    """One stream's head asked for `n` rows at a time, plain or fused, as a captured graph on tensors of its own."""

    def __init__(self, reader, f: dict, x: torch.Tensor, n: int, fused: bool, pool):
        self.n, self.f, self.x = n, {k: v[:n].clone() for k, v in f.items()}, x[:n].clone()
        q = torch.ones(x.shape[1], device=x.device)
        ask = lambda f, x: TS.answer(reader, f, x, q)                  # noqa: E731
        ask = torch.compile(ask, fullgraph=True, dynamic=False) if fused else ask
        self.bits, self.edges = x.new_zeros(n, x.shape[1]), x.new_zeros(2, n, x.shape[1])

        def work():
            with K.tensor_cores() if fused else nullcontext():
                bits, edges = ask(self.f, self.x)
            self.bits.copy_(bits)
            self.edges.copy_(edges)

        t0 = time.time()
        for _ in range(3):                                             # (what compiles, and what CUDA's libraries set up at their first call, comes before the capture)
            work()
        self.ready = time.time() - t0
        self.graph = captured(work, pool)

    def timed(self, rows: int) -> float:
        """Milliseconds for 1,024 rows, over `rows` of them."""
        torch.cuda.synchronize()
        t0, k = time.perf_counter(), max(1, rows // self.n)
        for _ in range(k):
            self.graph.replay()
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - t0) / (k * self.n / 1024)


@torch.no_grad()
def main() -> None:
    out, rounds, tuned = Path(sys.argv[1]), int((sys.argv[2:] or ["12"])[0]), bool(int((sys.argv[3:] or ["0"])[0]))
    if os.environ.get("GSCLAB_GPU_FRACTION"):
        torch.cuda.set_per_process_memory_fraction(float(os.environ["GSCLAB_GPU_FRACTION"]))
    if not tuned:
        K.settle()
    CT.reader_of = RT.reader_of
    readers, _ = CT.load_readers(str(ROOT / "outputs/E093/head/seed0/checkpoint.pt"), [HEAD])
    row_file = sorted((ROOT / "outputs/E092/rows/R/seed0/dev").glob("23a1c8101358*_0.pt"))[0]
    item = ET.loaded(row_file)
    found = {"file": row_file.name, "head": HEAD, "tuned": tuned, "streams": {}}
    for s in STREAMS:
        f = unpack({k: v[:8192] for k, v in item[s]["f"].items()}, "cuda")
        x = item[s]["x"][:8192].cuda().float()
        some = f["bare"] == 0 if "bare" in f else torch.ones(len(x), dtype=torch.bool, device="cuda")       # (rows with candidates, as nearly all are)
        f, x = {k: v[some] for k, v in f.items()}, x[some]
        reader, pool, ways = readers[HEAD][s], torch.cuda.graph_pool_handle(), {}
        for times, fused in ((1, False), (2, False), (1, True), (2, True)):
            n, name = NOW[s] * times, f"{NOW[s] * times} rows{', fused' if fused else ''}"
            if n > len(x):
                continue
            K.ask(fused)
            ways[name] = Way(reader, f, x, n, fused, pool)
            print(f"{s} {name}: made in {ways[name].ready:.0f} s, peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
        first = next(iter(ways.values()))
        rec = {}
        for name, w in ways.items():
            w.graph.replay()
            torch.cuda.synchronize()
            a = w.bits.clone(), w.edges.clone()
            w.graph.replay()
            torch.cuda.synchronize()
            m = min(first.n, w.n)
            rec[name] = {"same_twice": bool(torch.equal(a[0], w.bits) and torch.equal(a[1], w.edges)), "digest": hashlib.sha256(b"".join(v.cpu().numpy().tobytes() for v in a)).hexdigest()[:16],
                         "seconds_to_make": round(w.ready, 1), "ms": []}
            first.graph.replay()
            torch.cuda.synchronize()
            rec[name].update(bits=float(w.bits[:m].double().sum()), bits_now=float(first.bits[:m].double().sum()), furthest_bit=float((w.bits[:m] - first.bits[:m]).abs().max()),
                             furthest_edge=float((w.edges[:, :m] - first.edges[:, :m]).abs().max()))
        for _ in range(rounds):
            for name, w in ways.items():
                rec[name]["ms"].append(w.timed(max(NOW[s] * 4, 4096)))
        for name, r in rec.items():
            r["ms_median"] = statistics.median(r["ms"])
            print(f"{s} {name:22} {r['ms_median']:8.2f} ms per 1,024 rows ({r['ms_median'] / rec[next(iter(rec))]['ms_median']:.2f} of now), the same twice {r['same_twice']} ({r['digest']}), "
                  f"bits {r['bits']:.4f} against {r['bits_now']:.4f}, furthest {r['furthest_bit']:.1e} bits, {r['furthest_edge']:.1e} of the CDF; made in {r['seconds_to_make']} s", flush=True)
        found["streams"][s] = rec
        found["peak_gib"] = torch.cuda.max_memory_allocated() / 2 ** 30
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(found, indent=1))
        del ways, first, f, x
        torch.cuda.empty_cache()
    print(f"peak {found['peak_gib']:.2f} GiB")


if __name__ == "__main__":
    main()
