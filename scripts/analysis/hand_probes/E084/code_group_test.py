"""gsclab.fcgs_memory_train.code_group (since 2026-12-22 through gsclab.fcgs_dict.encode_mixed_chunks) vs FCGS's
encoder_gaussian_mixed_chunk on the same lists (mixture_lists: FCGS's 2 or 3 components and E084's 64 memory
components, the scale of the memory shared): the same bit counts, and encode_mixed_chunks writes the same files byte
for byte. Random rows of 8 to 48 channels, steps 1 or random, spans of a few to ~1,000 levels; files of 20,000 symbols
(code_group's CODER_CHUNK patched for the test, so FCGS's tables stay small) and of 100,000 for the narrow cases; two
table budgets (the default 64 MiB and 1 MiB: one group or many). GPU, small (the process is capped below 1 GB with
its context).

    cd /workspace/3DGS-Compression && .venv/bin/python scripts/analysis/hand_probes/E084/code_group_test.py
"""
import sys
import tempfile
from pathlib import Path

import torch

from gsclab import fcgs_dict as d
from gsclab import fcgs_memory_train as T
from gsclab.fcgs_bridge import FCGS_ROOT

sys.path.insert(0, str(FCGS_ROOT))
from model.encodings_cuda import encoder_gaussian_mixed_chunk  # noqa: E402

total_gb = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
torch.cuda.set_per_process_memory_fraction(0.9 / total_gb)


def inputs(rows, width, n_sub, k_mem, spread, qkind, seed, outlier):
    """x, q [rows, width]; sub: n_sub (mean, scale, logit) [rows, width]; mem: (means [rows, K, width], width
    [rows, width], logit [rows, width], logw [rows, K]), as fcgs_memory_train passes them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    q = (torch.ones(rows, width, device=dev) if qkind == "ones"
         else torch.rand(rows, width, generator=g, device=dev) * 1.5 + 0.05)
    ints = torch.round(torch.randn(rows, width, generator=g, device=dev) * spread)
    if outlier:
        ints[rows // 2, 0] = outlier
        ints[rows // 3, -1] = -outlier // 2
    x = ints * q + (torch.rand(rows, width, generator=g, device=dev) - 0.5) * 0.2 * q
    sub = [(x + torch.randn(rows, width, generator=g, device=dev) * q * (c + 1),
            torch.exp(torch.randn(rows, width, generator=g, device=dev)) * q * (c + 1),
            torch.randn(rows, width, generator=g, device=dev) * 2) for c in range(n_sub)]
    m_means = x[:, None, :] + torch.randn(rows, k_mem, width, generator=g, device=dev) * q[:, None, :] * 2
    m_width = torch.exp(torch.randn(rows, width, generator=g, device=dev)) * q
    m_width[0, :3] = torch.tensor([1e-12, 0.0, 1e-6], device=dev)[: min(3, width)]
    logit = torch.randn(rows, width, generator=g, device=dev) * 2
    logw = torch.log_softmax(torch.randn(rows, k_mem, generator=g, device=dev) * 3, -1)
    return x, q, sub, (m_means, m_width, logit, logw)


def files(folder):
    return {p.name: p.read_bytes() for p in sorted(Path(folder).iterdir())}


def compare(rows, width, n_sub, spread, qkind, seed, outlier, chunk, blocks):
    x, q, sub, mem = inputs(rows, width, n_sub, 64, spread, qkind, seed, outlier)
    means, scales, probs = T.mixture_lists(sub, mem)
    xf, qf = x.contiguous().view(-1), q.contiguous().view(-1)
    levels = int(torch.round(xf / qf).max() - torch.round(xf / qf).min()) + 2
    n, k = xf.numel(), len(means)
    saved = (d.CDF_BLOCK_BYTES, T.CODER_CHUNK)
    d.CDF_BLOCK_BYTES, T.CODER_CHUNK = blocks, chunk
    try:
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            ref = encoder_gaussian_mixed_chunk(x=xf, mean_list=means, scale_list=scales, prob_list=probs, Q=qf,
                                               file_name=str(Path(a) / "s.b"), chunk_size=chunk)
            new = d.encode_mixed_chunks(xf, means, scales, probs, qf, b, "s", chunk)
            fa, fb = files(a), files(b)
        del means, scales, probs, xf, qf
        torch.cuda.empty_cache()
        bits = T.code_group(x, q, sub, mem, "fea", 1, 0, 0)
    finally:
        d.CDF_BLOCK_BYTES, T.CODER_CHUNK = saved
    same = ref == new == bits and fa == fb
    print(f"rows {rows:>6} x {width:>2} = {n:>7} symbols, components {k} ({n_sub} + 64), "
          f"q {qkind:<4} spread {spread:>4} outlier {outlier:>4} levels {levels:>5} files of {chunk} "
          f"budget {blocks:>8} B: files {len(fa)}/{len(fb)}, bits FCGS {ref} / encode_mixed {new} / code_group {bits} "
          f"{'same' if same else 'DIFFERENT'}", flush=True)
    return same


ok = True
seed = 100
for rows, width, n_sub, spread, outlier, chunk in ((1, 8, 3, 3, 0, 20_000), (700, 8, 2, 3, 0, 20_000),
                                                    (2_500, 16, 3, 40, 0, 20_000), (2_500, 16, 2, 100, 400, 20_000),
                                                    (1_000, 48, 3, 150, 900, 20_000), (5_000, 24, 3, 3, 0, 100_000),
                                                    (4_000, 32, 2, 10, 0, 100_000)):
    for qkind in ("ones", "rand"):
        seed += 1
        for blocks in (d.CDF_BLOCK_BYTES, 2 ** 20):
            ok &= compare(rows, width, n_sub, spread, qkind, seed, outlier, chunk, blocks)
        torch.cuda.empty_cache()
print(f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")
print("ALL SAME" if ok else "SOME DIFFERENT")
sys.exit(0 if ok else 1)
