"""E084 probes 7-8, the decoder's extra work counted, not timed (CPU only; the timed passes of probe 8 could not
separate one adaptation's time from the shared GPU's load): floating-point operations per piece of 2,048 rows, per
stream, counted by torch.utils.flop_counter.FlopCounterMode (matrix products; elementwise work is not counted), for
  FM4     FM's fourth component, forward (gsclab.fcgs_memory.extra_with_y: every group);
  FMa     the adaptation's extra work: the adapted heads' forward with the graph, the bits, the backward (heads_out,
          both layers) — what probe 7's H and probe 8's FMa_H / pTa_H add per piece; plus Adam's update, counted by
          hand as 10 operations per adapted number (not in the counter);
  To      the decoder-learnt token's extra work: the representation from the first layer's output with the token
          (pre, read, post), FM's heads, the bits, the backward to the token.
The variant's forward replaces FM4's in a decoder that uses it (the same products), so its extra work is the backward
and Adam's update: printed as "backward and Adam" (the forward with the graph is printed beside it). FCGS's own three
components, the grids' building and reading, and the arithmetic coder are the rest of the decoder and are not counted
here, so the ratios to FM4 are upper bounds of the share of the decoder's work.
Freshly initialised extras (the counts do not depend on the weights).

    python e084_adapt_flops.py
"""
import sys

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, "/workspace/3DGS-Compression/src")
sys.path.insert(0, "/tmp/claude-0/-workspace-3DGS-Compression/9509fbe3-0ee3-460b-a4f5-fea0f5240a57/scratchpad")
torch.set_num_threads(2)
import e084_token_adapt_probe as P  # noqa: E402
from gsclab.fcgs_dict import SIZES, Extra  # noqa: E402
from gsclab.fcgs_memory import extra_with_y, group_bits, group_slices  # noqa: E402

P.DEVICE = "cpu"
N = 2048
ADAM_OPS = 10


def count(fn) -> int:
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


for s in ("geo", "feq", "fea"):
    torch.manual_seed(0)
    extra = Extra(s, "mlp", seed=3)
    for prm in extra.parameters():
        prm.requires_grad_(False)
    ctx_dim, hyper_dim, channels = SIZES[s]
    q = torch.full((N, channels), 0.5)
    r = {"ctx": torch.randn(N, ctx_dim), "hyper": torch.randn(N, hyper_dim),
         "x": torch.round(torch.randn(N, channels) * 2 / q) * q, "q": q}
    slices = group_slices(s)
    with torch.no_grad():
        comps4, ys = extra_with_y(extra, r)
        queries = [extra.query(r, j) for j in range(len(slices))]
        hs = [extra.inp(qq) for qq in queries]
        skips = [extra.skip(qq) for qq in queries]

    def fm4():
        with torch.no_grad():
            extra_with_y(extra, r)

    def bits(comp):
        tot = 0
        for gs in slices:
            tot = tot + group_bits(r["x"][:, gs], r["q"][:, gs], [tuple(c[:, gs] for c in comp)], None).sum()
        return tot

    fma = P.Variant(extra, "FMa_H_0.0001", 256)
    to = P.Variant(extra, "To_0.001", 256)

    def adapt_step(v, backward=True):
        def run():
            loss = bits(v.component(extra, ys, None, hs, skips, slices, channels)) / N
            if backward:
                loss.backward()
        return run

    f_fm4 = count(fm4)
    out = {}
    for name, v in (("FMa", fma), ("To", to)):
        both = count(adapt_step(v))
        fwd = count(adapt_step(v, backward=False))
        adam = ADAM_OPS * sum(p.numel() for p in v.params)
        out[name] = (both, fwd, both - fwd + adam)
    print(f"{s}: groups {len(slices)}; per piece of {N} rows: FM4 {f_fm4 / 1e9:.3f} GFLOP ({f_fm4 / N / 1e6:.2f} MFLOP a "
          f"row); " + "; ".join(f"{k}: forward with the graph {fwd / 1e9:.3f}, backward and Adam {net / 1e9:.3f} GFLOP "
                                f"({net / f_fm4:.2f} x FM4)" for k, (both, fwd, net) in out.items()), flush=True)
