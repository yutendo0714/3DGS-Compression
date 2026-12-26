"""The readers' work in the decoder, counted (CPU; descriptive), beside E084's M whose memory they read: floating-point
operations per piece of 2,048 rows and stream, of matrix products (torch.utils.flop_counter.FlopCounterMode) plus the
products it does not see, counted from the shapes: M's attention (n k heads key_dim x 2, as E088's e084_head_flops.py) and
the readers' work on the candidates (below). Fresh weights: the counts do not depend on them. FCGS's own components, the
grids, the coder and the candidate search are not counted, and neither are exponentials and logarithms.

The readers' sums and products that are not matrix products, per row and live channel, by hand from fcgs_error_memory.Reader:
  z, z^2, y, y^2 at 64 candidates and the errors' mean over the channels: 64 x 6; the 16 copies' centres: 16 x 10; the averaged
  kernel's mean and variance over them: 16 x 6; forms net and att: the mean and spread of the 16 symbols: 16 x 6; form att: the
  centres of 64 candidates, their distances from the first kernel and the squares: 64 x 12, and per row and channel group the
  attentions' products: 64 x 4 heads x 16 x 2.
(The means over the ranges and the network are matrix products, which the counter sees.)

    python e091_reader_flops.py
"""
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, "/workspace/3DGS-Compression/src")
sys.path.insert(0, "/workspace/3DGS-Compression/tests")
torch.set_num_threads(2)
torch.nn.Module.cuda = lambda self, *a, **k: self
from gsclab import fcgs_error_memory as EM  # noqa: E402
from gsclab.fcgs_memory import NEAR, MemoryHead  # noqa: E402

N = 2048


def count(fn) -> int:
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn()
    return fc.get_total_flops()


g = torch.Generator().manual_seed(0)
for s in ("geo", "feq", "fea"):
    head = MemoryHead(s, "memory", seed=1).eval()
    col = EM.Columns(s)
    C, G, comps = len(col.live), len(col.here), 3 if s == "geo" else 4
    size = {"geo": 8, "feq": 48, "fea": 256}[s]
    ys = [torch.randn(N, EM.REP, generator=g) for _ in range(G)]
    feats = {"values": torch.randn(N, NEAR, size), "steps": torch.randn(N, NEAR, size), "logd": torch.randn(N, NEAR),
             "offsets": torch.randn(N, NEAR, 3), "gap": torch.randint(0, 3, (N, NEAR)), "stage": torch.randint(1, 4, (N,)),
             "log_d2_1": torch.randn(N), "valid": torch.ones(N, dtype=torch.bool)}
    m = count(lambda: head(ys, feats, torch.ones(size))) + G * N * NEAR * head.heads * head.key_dim * 2
    f = {"m": torch.randn(N, C, comps), "ls": torch.randn(N, C, comps), "lw": torch.log_softmax(torch.randn(N, C, comps), -1),
         "y": torch.randn(N, G, EM.REP), "A": torch.randn(N, C), "h": torch.rand(N, C) + 0.1, "v": torch.randn(N, NEAR, C),
         "e": torch.randn(N, NEAR, C), "lk": torch.randn(N, NEAR, C), "logd": torch.randn(N, NEAR), "offsets": torch.randn(N, NEAR, 3),
         "gap": torch.randint(0, 3, (N, NEAR)), "stage": torch.randint(1, 4, (N,)), "top": torch.randint(0, NEAR, (N, G, 16)),
         "lw_all": torch.randn(N, G, NEAR), "logw": torch.log_softmax(torch.randn(N, G, 16), -1), "stats": torch.randn(N, G, 6)}
    line = [f"{s}: {C} channels in {G} groups; per piece of {N} rows: M {m / 1e9:.2f} GFLOP ({sum(p.numel() for p in head.parameters()):,} parameters)"]
    for form in EM.FORMS:
        r = EM.Reader(s, form, True, seed=1).eval()

        def go():
            shared = r.candidates(f)
            for j in range(G):
                r(f, j, shared)

        flops = count(go) + N * C * (64 * 6 + 16 * 10 + 16 * 6 + (0 if form == "const" else 16 * 6))
        if form == "att":
            flops += N * C * 64 * 12 + G * N * 64 * 4 * 16 * 2
        line.append(f"{form} {flops / 1e9:.2f} GFLOP ({100 * flops / m:.1f} % of M's; {sum(p.numel() for p in r.parameters()):,} parameters)")
    print("; ".join(line), flush=True)
