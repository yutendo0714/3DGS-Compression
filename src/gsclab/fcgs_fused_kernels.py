"""The heads' calculations as fused kernels (torch.compile): what a training (gsclab.fcgs_fused_train) and a measurement (gsclab.fcgs_fused) both need of it.

A pass of a head over some rows is one to three thousand small kernels; the card reaches a fifth of the speed of a large matrix product with them, however many rows a pass has (E098's note, 12-28 08:15).
torch.compile writes the same calculation as a few hundred larger kernels. Three things of the heads need more than that (`mixture`, `steps_of`, `tensor_cores`):

    the averages over the 64 candidates    ten thousand products of tiny matrices, which take the library's kernels 50 times as long as their numbers ask for: a sum inside a fused kernel;
    the regression's elimination           up to 57 columns, one after another, in place: 454 of PyTorch's small kernels, and fused, every column copied whole matrices; here one kernel written for it,
                                           with the very bits of the small ones, one step of the graph;
    the other matrix products              on the card's tensor cores: the factors rounded to 10 bits of mantissa, the sums in single precision (torch.backends.cuda.matmul.allow_tf32).

The numbers differ from the plain kernels' in their last bits, and by the tensor cores' rounding in about the fourth digit of what a head's network says: a row's bits change by some 1e-5 of their size
(E098's note, 12-28).

An encoder and a decoder that learn have to repeat each other's calculation bit for bit, and a stopped training goes on only if its steps repeat. Two things stood against it (feq's fused steps ended in
other weights the second time, 12-27): a gradient that reaches one place from several channels is added up in whatever order the card gets there (`mixture`: they go through a product instead), and
the compiler picks each kernel's block sizes by a timing on the spot, so that two processes may add up the same numbers in different orders (`settle`: the choice is made once, by a run of its own, and
kept).

The kernels are kept in ~/.cache/gsclab/compiled: the first run after a change of the heads' code, or on another machine, makes them, some minutes for every kind of pass. With
GSCLAB_TUNE_KERNELS=1 a run times the configurations of the kernels that have no choice yet and keeps the choices (best on a card that does nothing else); without, such a kernel takes the first one
and keeps that. To time them again their *.best_config files have to go first: never while a training that uses them is unfinished.
"""
from __future__ import annotations

import inspect
import os
import textwrap
from pathlib import Path

KEPT = Path.home() / ".cache/gsclab/compiled"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(KEPT / "inductor"))
os.environ.setdefault("TRITON_CACHE_DIR", str(KEPT / "triton"))
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")             # (processes that write kernels, half a gigabyte of main memory each: the compiler takes one for every core)
os.environ.setdefault("TORCHINDUCTOR_QUIESCE_ASYNC_COMPILE_POOL", "1")  # (they end with every function that is compiled, and come back for the next)

from contextlib import contextmanager  # noqa: E402
from functools import cache  # noqa: E402

import torch  # noqa: E402
import torch._dynamo  # noqa: E402

from . import fcgs_combined_reader as CR  # noqa: E402
from . import fcgs_local  # noqa: E402

# The compiler keeps what it made with a function's code, which all readers share (readers of the same shapes share a version, too): ten arms' three streams are thirty versions of one function, and it
# gives up at the 9th by default.
torch._dynamo.config.recompile_limit = 512

AS_WRITTEN, ELIMINATION = CR.CombinedReader.mixture, fcgs_local.steps_of
TUNE = "GSCLAB_TUNE_KERNELS"
INSTEAD = (("inside = torch.log_softmax(torch.cat([torch.zeros_like(share[..., :1]), share], -1), -1)",
            "most = share.amax(-1, keepdim=True).clamp_min(0)\n    inside = most + torch.log(torch.exp(-most) + torch.exp(share - most).sum(-1, keepdim=True))"),
           ("logs = torch.cat([log_fm, log_mem + inside[..., :1] + lwc, log_mem + inside[..., 1:]], -1)",
            "logs = torch.cat([log_fm, log_mem - inside + lwc, log_mem + share - inside], -1)"),
           ("for v in (zz_all, yy_all)], -1)[:, at]", "for v in (zz_all, yy_all)], -1)\n    rows = member @ rows"),
           ("(v[:, :, gu] for v in by_group)", "(v @ nn.functional.one_hot(gu, v.shape[-1]).to(v.dtype).T for v in by_group)"),
           ("got = torch.bmm(w_.reshape(n * U, -1, NEAR), torch.cat([split(t) for t in fields], -1)).view(",
            "ws, ts = w_.reshape(n * U, -1, NEAR), torch.cat([split(t) for t in fields], -1)\n"
            "        got = ((ws[..., None] * ts[:, None]).sum(2) if torch.compiler.is_compiling() else torch.bmm(ws, ts)).view("))


# A block of threads a matrix, WIDE threads a row. a: what is left of P, on and below its diagonal, column after column becoming L; b: the same steps on the unit matrix, row after row becoming L^-1.
# Every product and difference is rounded on its own, as PyTorch's kernels for fcgs_local.steps_of round them (its addcmul with the value -1), so that the bits are the same.
WIDE, ONE_KERNEL = 8, """
extern "C" __global__ void steps_of(const float* P, float* L, float* V, int D, float tiny) {
    extern __shared__ float held[];
    float *a = held, *b = held + D * D, *scale = held + 2 * D * D;
    const int w = threadIdx.x, W = blockDim.x, i = threadIdx.y;
    const long at = (long)blockIdx.x * D * D + i * D;
    for (int k = w; k <= i; k += W) { a[i * D + k] = P[at + k]; b[i * D + k] = k == i ? 1.0f : 0.0f; }
    __syncthreads();
    for (int j = 0; j < D; j++) {
        if (i == j && w == 0) { const float p = a[j * D + j]; *scale = rsqrtf(p < tiny ? tiny : p); }
        __syncthreads();
        const float d = *scale;
        if (i == j) for (int k = w; k <= j; k += W) b[j * D + k] = __fmul_rn(b[j * D + k], d);
        if (i >= j && w == 0) a[i * D + j] = __fmul_rn(a[i * D + j], d);
        __syncthreads();
        if (i > j) {
            const float low = a[i * D + j];
            for (int k = j + 1 + w; k <= i; k += W) a[i * D + k] = __fsub_rn(a[i * D + k], __fmul_rn(low, a[k * D + j]));
            for (int k = w; k <= j; k += W) b[i * D + k] = __fsub_rn(b[i * D + k], __fmul_rn(low, b[j * D + k]));
        }
        __syncthreads();
    }
    for (int k = w; k < D; k += W) { L[at + k] = k <= i ? a[i * D + k] : 0.0f; V[at + k] = k <= i ? b[i * D + k] : 0.0f; }
}
"""


@cache
def one_kernel():
    """`ONE_KERNEL` for this card: compiled at a process's first pass (some seconds), which comes before any capture."""
    return torch.cuda._compile_kernel(ONE_KERNEL, "steps_of")


@torch.library.custom_op("gsclab::steps_of", mutates_args=())
def steps_of(P: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """fcgs_local.steps_of as one step of a compiled function's graph: on the card one kernel, elsewhere (and in another precision) as it is written."""
    n, D = P.shape[0], P.shape[-1]
    if not P.is_cuda or P.dtype != torch.float32:
        return ELIMINATION(P)
    L, inverse = torch.empty((n, D, D), device=P.device), torch.empty((n, D, D), device=P.device)
    one_kernel()(grid=(n, 1, 1), block=(min(WIDE, 1024 // D), D, 1), args=[P.contiguous(), L, inverse, D, fcgs_local.TINY], shared_mem=4 * (2 * D * D + 1))
    return L, inverse


@steps_of.register_fake
def _(P):
    return torch.empty_like(P), torch.empty_like(P)


@contextmanager
def tensor_cores():
    """Single precision's matrix products go to the card's tensor cores while this is open (what a CUDA graph captures then, it keeps)."""
    was = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = was


def mixture():
    """CombinedReader.mixture, the same but for the last bits, in the places that fused kernels cannot have as they are: the shares' logarithms without a column of zeros before the softmax (for
    that column's slice PyTorch 2.9.1 writes a kernel that does not compile: "'constexpr_type' object has no attribute 'is_block'"); what the channels of a group share handed to them by a product
    instead of an index (the index's gradient adds up the channels of a group in whatever order the card reaches them; PyTorch's own kernels sort them first); and, only inside a compiled function,
    the averages over the candidates as a sum.
    (The reader's own file stays as it is while E092's and E093's scenes are measured with it.)"""
    text = textwrap.dedent(inspect.getsource(AS_WRITTEN))
    for old, new in INSTEAD:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    held: dict = {}
    exec(compile(text, f"{__name__}.mixture", "exec"), CR.__dict__, held)
    return held["mixture"]


def settle() -> None:
    """Every kernel in the configuration that a timing picked when it was made (`TUNE`), or in the compiler's first one if none was timed. Either is kept beside the kernel and holds from then on: a
    run never picks for itself, so all runs on this machine add the same numbers up in the same order, whatever the card is doing meanwhile, and a stopped training goes on as it began."""
    from torch._inductor.runtime import triton_heuristics as TH

    if getattr(TH.cached_autotune, "settled", False):
        return
    several = TH.cached_autotune

    def cached_autotune(size_hints, configs, triton_meta, heuristic_type, filename=None, inductor_meta=None, **kw):
        configs = TH.unique_configs(configs)
        if len(configs) > 1:
            left, kept, _ = TH.check_autotune_cache(configs, filename, inductor_meta or {})
            if len(left) > 1:
                if kept is not None:
                    kept.save(configs[0], 0)
                configs = configs[:1]
        return several(size_hints, configs, triton_meta, heuristic_type, filename=filename, inductor_meta=inductor_meta, **kw)

    cached_autotune.settled = True
    TH.cached_autotune = cached_autotune


def ask(fusable: bool) -> None:
    """From here on the heads calculate in the form that can be fused, or as they are written (for a comparison in one process: a compiled function keeps what it was compiled from)."""
    CR.CombinedReader.mixture, fcgs_local.steps_of = (mixture(), steps_of) if fusable else (AS_WRITTEN, ELIMINATION)


def install() -> None:
    """The fusable form, and the kernels in settled configurations unless this run times them."""
    if not os.environ.get(TUNE):
        settle()
    ask(True)


__all__ = ["AS_WRITTEN", "ELIMINATION", "INSTEAD", "KEPT", "ONE_KERNEL", "TUNE", "WIDE", "ask", "install", "mixture", "one_kernel", "settle", "steps_of", "tensor_cores"]
