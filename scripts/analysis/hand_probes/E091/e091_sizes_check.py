"""gsclab.fcgs_coded_sizes against fcgs_dict.encode_mixed_chunks (FCGS's coder and tables), made-up mixtures on the GPU."""
import sys
import tempfile
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.cuda.set_per_process_memory_fraction(0.06)
from gsclab import fcgs_bridge as fb  # noqa: E402
from gsclab.fcgs_coded_sizes import Sizes, intervals, spans  # noqa: E402
from gsclab.fcgs_dict import CODER_CHUNK, encode_mixed_chunks  # noqa: E402

fb.fcgs()                                                       # FCGS's modules on the path

g = torch.Generator(device="cuda").manual_seed(0)
worst = 0
for case in range(14):
    n = [131072, 32768, 16384, 100000, 200000, 9999, 10000, 10001, 1, 131072, 50000, 131072, 32768, 131072][case]
    K = [20, 21, 25, 4, 21, 3, 20, 21, 21, 68, 21, 21, 21, 5][case]
    q = (torch.rand(n, generator=g, device="cuda") * 0.3 + 0.01) if case % 3 else torch.ones(n, device="cuda")
    wide = [1, 3, 30, 200, 0.3, 5, 5, 5, 5, 2, 400, 0.0, 1500, 1][case]                 # the spread of the symbols in steps
    v = torch.round(torch.randn(n, generator=g, device="cuda") * wide)
    if case == 9:
        v[7] = 954                                                                      # one far symbol
    x = v * q
    comp = torch.randn(n, K, generator=g, device="cuda") * (wide + 0.2)
    means = (v[:, None] + comp * torch.rand(n, 1, generator=g, device="cuda")) * q[:, None]
    scales = torch.exp(torch.randn(n, K, generator=g, device="cuda") * 1.5) * q[:, None]
    if case == 5:
        scales[:, 0] = 0.0
    probs = torch.softmax(torch.randn(n, K, generator=g, device="cuda") * 3, -1)
    lists = [[t[:, k].contiguous() for k in range(K)] for t in (means, scales, probs)]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as folder:
        want = encode_mixed_chunks(x, *lists, q, folder, "a", CODER_CHUNK)
    t1 = time.perf_counter()
    s = Sizes(CODER_CHUNK)
    lv = spans(x, q, CODER_CHUNK)
    s.add("a", *intervals(*lv, q, means, scales, probs))
    s.add("b", *intervals(*lv, q, means, scales, probs))
    got = dict(s.flush())
    t2 = time.perf_counter()
    print(f"case {case}: n {n} K {K} spread {wide}: {want} bits, new {got['a']} {got['b']}, off {got['a'] - want}; {1000 * (t1 - t0):.0f} -> {1000 * (t2 - t1):.0f} ms (two)",
          flush=True)
    worst = max(worst, abs(got["a"] - want), abs(got["b"] - want))
print("all equal:", worst == 0)
