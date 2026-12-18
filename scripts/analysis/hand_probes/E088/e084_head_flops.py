"""The memory heads' work in the decoder, counted (CPU; descriptive): floating-point operations per piece of 2,048
rows, per stream, of E084's heads M (copies), L (no neighbours) and E088's N (M with the copying replaced), beside
FM's fourth component (E069's Extra), counted by torch.utils.flop_counter.FlopCounterMode (matrix products) plus the
attention's elementwise products counted by hand (n x k x heads x key_dim x 2: M's and N's (q * keys).sum, which the
counter does not see). Without gradients, as the decoder runs. Fresh weights (the counts do not depend on them).
FCGS's own three components, the grids and the coder are not counted; neither is the candidate search (a KD-tree on
positions the decoder knows before the attributes).

    python e084_head_flops.py
"""
import sys

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
torch.nn.Module.cuda = lambda self, *a, **k: self
from gsclab import fcgs_neighbor_context as NC  # noqa: E402
from gsclab.fcgs_dict import SIZES, Extra  # noqa: E402
from gsclab.fcgs_memory import MemoryHead, Positions, candidate_features, extra_with_y  # noqa: E402

N_ROWS, K = 2048, 64
cfg = {"candidates": 64, "components": 16, "width": 256, "key_dim": 64, "heads": 4}


def count(fn) -> int:
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


g = torch.Generator().manual_seed(0)
for s in ("geo", "feq", "fea"):
    ctx_dim, hyper_dim, channels = SIZES[s]
    extra = Extra(s, "mlp", seed=3).eval()
    q = torch.full((N_ROWS, channels), 0.5)
    r = {"ctx": torch.randn(N_ROWS, ctx_dim, generator=g), "hyper": torch.randn(N_ROWS, hyper_dim, generator=g),
         "x": torch.round(torch.randn(N_ROWS, channels, generator=g) * 4) * 0.5, "q": q}
    with torch.no_grad():
        _, ys = extra_with_y(extra, r)
    n_all = 4 * N_ROWS                              # the piece is the last stage: every row has 64 candidates
    pos = Positions(torch.rand(n_all, 3, generator=g), [0, N_ROWS, 2 * N_ROWS, 3 * N_ROWS, n_all])
    rows = np.arange(3 * N_ROWS, n_all)
    found = pos.near(rows, K)
    sym = torch.randint(-5, 5, (n_all, channels), generator=g).float() * 0.5
    feats = candidate_features(sym, q[0], found, pos.offsets(rows, found), "cpu")
    groups = len(ys)
    heads = {"M": MemoryHead(s, "memory", seed=1).eval(), "L": MemoryHead(s, "mlp", seed=1).eval(),
             "N": NC.ContextHead(s, seed=1).eval()}

    def run(head, f):
        def go():
            with torch.no_grad():
                head(ys, f, q[0])
        return go

    fm4 = count(lambda: extra_with_y(extra, r))
    line = [f"{s}: groups {groups}; per piece of {N_ROWS} rows: FM4 {fm4 / 1e9:.2f} GFLOP ({fm4 / N_ROWS / 1e6:.2f} MFLOP a row)"]
    for name, head in heads.items():
        f = None if name == "L" else feats
        flops = count(run(head, f))
        if name in ("M", "N"):                      # the attention's products, per group: n k heads key_dim (x2)
            flops += groups * N_ROWS * K * head.heads * head.key_dim * 2
        params = sum(p.numel() for p in head.parameters())
        line.append(f"{name} {flops / 1e9:.2f} GFLOP ({flops / fm4:.2f} x FM4; {params:,} parameters)")
    print("; ".join(line), flush=True)
