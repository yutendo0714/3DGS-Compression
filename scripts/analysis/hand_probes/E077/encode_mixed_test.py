"""gsclab.fcgs_dict.encode_mixed(_chunks) vs FCGS's encoder_gaussian_mixed_chunk: the same files byte for byte and
the same bit counts, on random mixtures (1-4 components, steps 1 or random, ranges of 2 to ~2,400 levels, files of
100,000 symbols), at three table budgets (the default 64 MiB, 4 MiB, and 4 KiB or 256 KiB: one group or many, groups of
one or more of the coder's 10,000-symbol runs, one block or many); then both encoders' peak memory on a wide file. GPU, small (the process is capped below 1 GB with its context)."""
import sys
import tempfile
from pathlib import Path

import torch

from gsclab import fcgs_dict as d
from gsclab.fcgs_bridge import FCGS_ROOT

sys.path.insert(0, str(FCGS_ROOT))
from model.encodings_cuda import encoder_gaussian_mixed_chunk  # noqa: E402

total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
torch.cuda.set_per_process_memory_fraction(0.55 / total_gb)


def inputs(n, comps, spread, qkind, seed, outlier):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.ones(n, device="cuda") if qkind == "ones" else torch.rand(n, generator=g, device="cuda") * 1.5 + 0.05
    ints = torch.round(torch.randn(n, generator=g, device="cuda") * spread)
    if outlier and n > 1:
        ints[n // 2] = outlier
        ints[n // 3] = -outlier // 2
    x = ints * q + (torch.rand(n, generator=g, device="cuda") - 0.5) * 0.2 * q     # rounds back to ints
    means = [x + torch.randn(n, generator=g, device="cuda") * q * (k + 1) for k in range(comps)]
    scales = [torch.exp(torch.randn(n, generator=g, device="cuda")) * q * (k + 1) for k in range(comps)]
    if n > 4:
        scales[0][:3] = torch.tensor([1e-12, 0.0, 1e-6], device="cuda")
    probs = torch.softmax(torch.randn(n, comps, generator=g, device="cuda") * 2, -1)
    return x, means, scales, [probs[:, k].contiguous() for k in range(comps)], q


def files(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).iterdir())}


def compare(n, comps, spread, qkind, seed, outlier, blocks, chunk=100_000):
    x, means, scales, probs, q = inputs(n, comps, spread, qkind, seed, outlier)
    levels = int(torch.round(x / q).max() - torch.round(x / q).min()) + 2
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        ref = encoder_gaussian_mixed_chunk(x=x, mean_list=means, scale_list=scales, prob_list=probs, Q=q,
                                           file_name=str(Path(a) / "s.b"), chunk_size=chunk)
        saved = d.CDF_BLOCK_BYTES
        d.CDF_BLOCK_BYTES = blocks
        try:
            new = d.encode_mixed_chunks(x, means, scales, probs, q, b, "s", chunk)
        finally:
            d.CDF_BLOCK_BYTES = saved
        fa, fb = files(a), files(b)
    same = ref == new and fa == fb
    group = max(1, blocks // (4 * levels) // 10_000) * 10_000
    rows = max(1, blocks // 2 // (4 * levels))
    print(f"n {n:>7} comps {comps} spread {spread:>4} outlier {outlier:>5} q {qkind:<5} levels {levels:>5} "
          f"budget {blocks:>9} B (groups of {group}, blocks of {rows} rows) files {len(fa)}/{len(fb)} bits {ref}/{new} "
          f"{'same' if same else 'DIFFERENT'}", flush=True)
    return same


ok = True
seed = 0
for n, comps_list, spreads in ((1, (1, 3), ((0, 0), (3, 0))), (3, (1, 2), ((0, 0), (3, 0))),
                               (1000, (1, 2, 3, 4), ((0, 0), (3, 0), (40, 0), (300, 1200))),
                               (25_000, (3, 4), ((3, 0), (40, 0), (100, 500))),
                               (230_001, (2, 4), ((3, 0), (10, 0)))):
    for comps in comps_list:
        for spread, outlier in spreads:
            for qkind in ("ones", "rand"):
                seed += 1
                for blocks in (d.CDF_BLOCK_BYTES, 4 * 2 ** 20, 4096 if n <= 1000 else 256 * 1024):
                    ok &= compare(n, comps, spread, qkind, seed, outlier, blocks)
                torch.cuda.empty_cache()

# peak memory on one wide chunk (25,000 symbols, ~1,000 levels, 4 components)
x, means, scales, probs, q = inputs(25_000, 4, 80, "ones", 999, 600)
levels = int(torch.round(x / q).max() - torch.round(x / q).min()) + 2
table_mib = 25_000 * levels * 4 / 2 ** 20
for name in ("FCGS", "gsclab"):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as a:
        if name == "FCGS":
            bits = encoder_gaussian_mixed_chunk(x=x, mean_list=means, scale_list=scales, prob_list=probs, Q=q,
                                                file_name=str(Path(a) / "s.b"), chunk_size=100_000)
        else:
            bits = d.encode_mixed_chunks(x, means, scales, probs, q, a, "s", 100_000)   # CDF_BLOCK_BYTES as set
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
    print(f"peak {name}: {peak:.1f} MiB above the inputs = {peak / table_mib:.2f} tables of {table_mib:.1f} MiB "
          f"({levels} levels; CDF_BLOCK_BYTES {d.CDF_BLOCK_BYTES / 2 ** 20:.0f} MiB), bits {bits}", flush=True)

print("ALL SAME" if ok else "SOME DIFFERENT")
sys.exit(0 if ok else 1)
