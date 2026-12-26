"""The combined readers' work in the decoder, counted as E091's (../E091/e091_reader_flops.py: CPU, fresh weights; matrix products by
torch.utils.flop_counter, the readers' sums over the candidates by hand), beside E084's M whose memory they read: per piece of
2,048 rows and stream, the whole row at once (`forward`). The codec goes block by block: the same second passes, one block after the
other, with the first pass of a channel group shared by its blocks, so the count is the same up to the shared inputs that every
block's call prepares again.

By hand, per row and live channel and pass: E091's 64 x 6 (the fields), 16 x 10 (centres), 16 x 6 (averaged kernel), 16 x 6 (spread);
the first pass of a two-pass reader and the form att: 64 x 12 (the centres of 64 candidates); the evidence: 64 x 4 and 16 x 4.

The letters D (without the memory's own head: no part of M's work), K (geo's colours), G (how the positions lie) and L (the local regression; its factor, a loop over
the columns, by hand) as in gsclab.fcgs_combined_train.

    python e092_reader_flops.py [arms [block size, live channels a coder call; default: the reader's own [width of the network]]]
"""
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(1, "/workspace/3DGS-Compression/src")
torch.set_num_threads(2)
torch.nn.Module.cuda = lambda self, *a, **k: self
from gsclab import fcgs_error_memory as EM  # noqa: E402
from gsclab.fcgs_combined_reader import CombinedReader  # noqa: E402
from gsclab.fcgs_memory import NEAR, MemoryHead  # noqa: E402

N = 2048
ARMS = (sys.argv[1] if len(sys.argv) > 1 else "EPA.net,FA.net,EA.net,VPA.net,CPA.net,EPA.att").split(",")
BLOCK = int(sys.argv[2]) if len(sys.argv) > 2 else None
HIDDEN = int(sys.argv[3]) if len(sys.argv) > 3 else 128


def count(fn) -> int:
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        fn()
    return fc.get_total_flops()


g = torch.Generator().manual_seed(0)
total = dict.fromkeys(("M", *ARMS), 0)
for s in ("fea", "feq", "geo"):
    head = MemoryHead(s, "memory", seed=1).eval()
    col = EM.Columns(s)
    C, G, comps = len(col.live), len(col.here), 3 if s == "geo" else 4
    size = {"geo": 8, "feq": 48, "fea": 256}[s]
    ys = [torch.randn(N, EM.REP, generator=g) for _ in range(G)]
    feats = {"values": torch.randn(N, NEAR, size), "steps": torch.randn(N, NEAR, size), "logd": torch.randn(N, NEAR),
             "offsets": torch.randn(N, NEAR, 3), "gap": torch.randint(0, 3, (N, NEAR)), "stage": torch.randint(1, 4, (N,)),
             "log_d2_1": torch.randn(N), "valid": torch.ones(N, dtype=torch.bool)}
    m = count(lambda: head(ys, feats, torch.ones(size))) + G * N * NEAR * head.heads * head.key_dim * 2
    total["M"] += m
    f = {"m": torch.randn(N, C, comps), "ls": torch.randn(N, C, comps), "lw": torch.log_softmax(torch.randn(N, C, comps), -1),
         "y": torch.randn(N, G, EM.REP), "A": torch.randn(N, C), "h": torch.rand(N, C) + 0.1, "v": torch.randn(N, NEAR, C),
         "e": torch.randn(N, NEAR, C), "lk": torch.randn(N, NEAR, C), "logd": torch.randn(N, NEAR), "offsets": torch.randn(N, NEAR, 3),
         "gap": torch.randint(0, 3, (N, NEAR)), "stage": torch.randint(1, 4, (N,)), "top": torch.randint(0, NEAR, (N, G, 16)),
         "lw_all": torch.randn(N, G, NEAR), "logw": torch.log_softmax(torch.randn(N, G, 16), -1), "stats": torch.randn(N, G, 6),
         "like": torch.randn(N, NEAR, 4), "hue": torch.randn(N, 48), "lay": torch.randn(N, 24), "apart": torch.randn(N, NEAR, 10)}
    x = torch.randn(N, C)
    print(f"{s}: {C} channels in {G} groups; per piece of {N} rows: M {m / 1e9:.2f} GFLOP ({sum(p.numel() for p in head.parameters()):,} parameters)")
    for arm in ARMS:
        kind, form = arm.split(".")
        r = CombinedReader(s, form, kind[0] != "V", "P" in kind, seed=1, past="A" in kind, blind=kind[0] == "F", copies=kind[0] != "C",
                           block=BLOCK, hidden=HIDDEN, alone="D" in kind, colour="K" in kind and s == "geo", around="G" in kind, **({"local": True} if "L" in kind else {})).eval()
        passes = 2 if r.post else 1
        hand = passes * (64 * 6 + 16 * 10 + 16 * 6 + (0 if form == "const" else 16 * 6)) + (64 * 12 if r.post or form == "att" else 0)
        if form == "att" and r.post:
            hand += 64 * 12
        if r.updates:
            hand += 16 * 4 + (64 * 4 if r.post else 0)
        flops = count(lambda: r(f, x)) + N * C * hand
        if getattr(r, "relations", None) is not None:                                 # the factor and its inverse: a multiply and an add an entry of what is left, a column at a time
            H, D = r.relations.H, r.relations.D
            flops += N * H * sum(2 * (D - 1 - j) ** 2 + 2 * (D - 1 - j) * (j + 1) for j in range(D))
        if form == "att":
            flops += passes * G * N * 64 * 4 * 16 * 2
        total[arm] += flops
        print(f"  {arm}: {len(r.by_block.here) if r.updates else G} steps, {flops / 1e9:.2f} GFLOP ({100 * flops / m:.1f} % of M's), "
              f"{sum(p.numel() for p in r.parameters()):,} parameters", flush=True)
print("the three streams: " + "; ".join(f"{a} {v / 1e9:.1f} GFLOP" + ("" if a == "M" else f" ({100 * v / total['M']:.1f} % of M's)") for a, v in total.items()))
