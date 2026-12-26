"""The refined readers' work in the decoder (gsclab.fcgs_refined_reader), counted as e092_reader_flops.py counts E092's head: per piece of 2,048 rows and stream, matrix products by
torch.utils.flop_counter, the sums over the candidates by hand (the same for every variant but A's: 64 x 4 and 16 x 4 more for the second errors), with the memory R's five gaps.

    python e092_refined_flops.py [letters,... [width of the network]]
"""
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

if not any(p.rstrip("/").endswith("fast") for p in sys.path):
    sys.path.insert(1, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
from gsclab import fcgs_error_memory as EM  # noqa: E402
from gsclab.fcgs_memory import NEAR  # noqa: E402
from gsclab.fcgs_refined_reader import RefinedReader  # noqa: E402

N = 2048
LETTERS = (sys.argv[1] if len(sys.argv) > 1 else ",A,J,T,W,AJT").split(",")
HIDDEN = int(sys.argv[2]) if len(sys.argv) > 2 else 256
g = torch.Generator().manual_seed(0)
total, weights = dict.fromkeys(LETTERS, 0), dict.fromkeys(LETTERS, 0)
for s in ("fea", "feq", "geo"):
    col = EM.Columns(s)
    C, G, comps = len(col.live), len(col.here), 3 if s == "geo" else 4
    f = {"m": torch.randn(N, C, comps), "ls": torch.randn(N, C, comps), "lw": torch.log_softmax(torch.randn(N, C, comps), -1), "y": torch.randn(N, G, EM.REP),
         "A": torch.randn(N, C), "h": torch.rand(N, C) + 0.1, "v": torch.randn(N, NEAR, C), "e": torch.randn(N, NEAR, C), "lk": torch.randn(N, NEAR, C),
         "logd": torch.randn(N, NEAR), "offsets": torch.randn(N, NEAR, 3), "gap": torch.randint(0, 5, (N, NEAR)), "stage": torch.randint(1, 4, (N,)),
         "top": torch.randint(0, NEAR, (N, G, 16)), "lw_all": torch.randn(N, G, NEAR), "logw": torch.log_softmax(torch.randn(N, G, 16), -1), "stats": torch.randn(N, G, 7),
         "like": torch.rand(N, NEAR, 4), "hue": torch.randn(N, 48), "lay": torch.randn(N, 24), "apart": torch.randn(N, NEAR, 10)}
    x = torch.randn(N, C)
    first = None
    for letters in LETTERS:
        r = RefinedReader(s, "att", True, True, letters, gaps=5, seed=1, hidden=HIDDEN, past=True, block=1, alone=True, colour=s == "geo", around=True).eval()
        heads, key = (8, 32) if "W" in letters else (4, 16)
        hand = 2 * (64 * 6 + 16 * 10 + 16 * 6 + 16 * 6) + 2 * 64 * 12 + 16 * 4 + 64 * 4 + (64 * 4 + 16 * 4 if "A" in letters else 0)
        with FlopCounterMode(display=False) as fc, torch.no_grad():
            r.bits(f, x)
        flops = fc.get_total_flops() + N * C * hand + 2 * G * N * 64 * heads * key * 2
        first = first or flops
        total[letters] += flops
        weights[letters] += (n := sum(p.numel() for p in r.parameters()))
        print(f"{s} +{letters or '(none)'}: {flops / 1e9:.2f} GFLOP ({flops / first:.2f} x), {n:,} parameters", flush=True)
base = total[LETTERS[0]]
print("the three streams: " + "; ".join(f"+{a or '(none)'} {v / 1e9:.1f} GFLOP ({v / base:.2f} x), {weights[a]:,} parameters" for a, v in total.items()))
