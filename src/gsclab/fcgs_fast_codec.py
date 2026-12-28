"""The quick codec (gsclab.fcgs_quick_codec) with two of its loops as one kernel each, written for them. The files and what is decoded from them stay the same, bit for bit.

    the lanes (fcgs_lanes.Decoder.block)        a block's 8,192 symbols come in 16 rounds of 512 lanes, some twenty of PyTorch's kernels a round: one kernel here, a thread a lane, the lanes'
                                                turns at the next words counted by the threads themselves. Whole numbers only, so there is nothing to round.
    the factors (fcgs_block_reader.factor)      the neighbourhoods' matrices, up to 57 columns one after another, for 1,024 rows at a time: one kernel here, a block of threads a matrix, every product
                                                and difference rounded on its own as PyTorch's kernels do (as gsclab.fcgs_fused_kernels.ONE_KERNEL, without the inverse).

Both are captured by the CUDA graphs that the codec asks its pieces through. On the CPU everything is as it was.

Usage: python -m gsclab.fcgs_fast_codec encode ... | decode ...      (as gsclab.fcgs_quick_codec; either reads the other's files)
       python -m gsclab.launch --exp E098 --name times_fast/<way> --module gsclab.fcgs_fast_codec --config configs/fcgs/e098.yaml ... -- way=<way> ...      (gsclab.fcgs_times with these kernels)
"""
from __future__ import annotations

import sys
from functools import cache

import torch

from . import fcgs_block_reader, fcgs_lanes, fcgs_quick_codec
from .fcgs_local import TINY

PLAIN_BLOCK, PLAIN_FACTOR = fcgs_lanes.Decoder.block, fcgs_block_reader.factor
WIDE = 8                                             # threads a row of a matrix

ROUNDS = """
extern "C" __global__ void rounds_of(const long long* table, const bool* counted, const long long* words, long long* state, long long* at, long long* out, int n, int width, int most) {
    extern __shared__ int asked[];
    const int lane = threadIdx.x, lanes = blockDim.x, warp = lane >> 5, warps = lanes >> 5;
    long long x = state[lane], place = at[0];
    for (int row = lane; row < n; row += lanes) {
        const long long* t = table + (long long)row * width;
        const bool real = counted[row];
        const long long slot = x & 0xFFFF;
        int s = 0, above = width;                          // the first edge above the slot
        while (s < above) { const int mid = (s + above) >> 1; if (t[mid] <= slot) s = mid + 1; else above = mid; }
        s--;
        long long next = (t[s + 1] - t[s]) * (x >> 16) + slot - t[s];
        const bool needs = real && next < (1LL << 31);
        const unsigned here = __ballot_sync(0xffffffffu, needs);
        if ((lane & 31) == 0) asked[warp] = __popc(here);
        __syncthreads();
        int before = __popc(here & ((1u << (lane & 31)) - 1)), all = 0;
        for (int w = 0; w < warps; w++) { if (w < warp) before += asked[w]; all += asked[w]; }
        __syncthreads();
        if (needs) { const long long i = place + before; next = (next << 32) | words[i < most ? i : most]; }
        place += all;
        if (real) x = next;
        out[row] = real ? s : 0;
    }
    state[lane] = x;
    if (lane == 0) at[0] = place;
}
"""
FACTOR = """
extern "C" __global__ void factor_of(const float* P, float* L, int D, float tiny) {
    extern __shared__ float a[];
    float* scale = a + D * D;
    const int w = threadIdx.x, W = blockDim.x, i = threadIdx.y;
    const long long at = (long long)blockIdx.x * D * D + i * D;
    for (int k = w; k <= i; k += W) a[i * D + k] = P[at + k];
    __syncthreads();
    for (int j = 0; j < D; j++) {
        if (i == j && w == 0) { const float p = a[j * D + j]; *scale = rsqrtf(p < tiny ? tiny : p); }
        __syncthreads();
        if (i >= j && w == 0) a[i * D + j] = __fmul_rn(a[i * D + j], *scale);
        __syncthreads();
        if (i > j) {
            const float low = a[i * D + j];
            for (int k = j + 1 + w; k <= i; k += W) a[i * D + k] = __fsub_rn(a[i * D + k], __fmul_rn(low, a[k * D + j]));
        }
        __syncthreads();
    }
    for (int k = w; k < D; k += W) L[at + k] = k <= i ? a[i * D + k] : 0.0f;
}
"""


@cache
def kernel(name: str):
    """One of the two, compiled for this card at its first use (some seconds; before any capture: a stream's first file is computed without graphs)."""
    return torch.cuda._compile_kernel({"rounds_of": ROUNDS, "factor_of": FACTOR}[name], name)


def block(self, table: torch.Tensor, counted: torch.Tensor) -> torch.Tensor:
    """fcgs_lanes.Decoder.block."""
    n = len(table)
    if not table.is_cuda:
        return PLAIN_BLOCK(self, table, counted)
    assert n % self.lanes == 0 and self.lanes % 32 == 0 and counted.is_contiguous(), (n, self.lanes)
    out = torch.empty(n, dtype=torch.int64, device=table.device)
    kernel("rounds_of")(block=(self.lanes, 1, 1), args=[table.contiguous(), counted, self.words, self.x, self.at, out, n, table.shape[1], self.most], shared_mem=4 * (self.lanes // 32))
    return out


def factor(P: torch.Tensor) -> torch.Tensor:
    """fcgs_block_reader.factor."""
    if not P.is_cuda or P.dtype != torch.float32:
        return PLAIN_FACTOR(P)
    D, L = P.shape[-1], torch.empty(P.shape, device=P.device)
    kernel("factor_of")(grid=(len(P), 1, 1), block=(min(WIDE, 1024 // D), D, 1), args=[P.contiguous(), L, D, TINY], shared_mem=4 * (D * D + 1))
    return L


def install(fast: bool = True) -> None:
    """The two kernels in the place of the small ones (or back again, for a comparison: a graph keeps what it captured)."""
    fcgs_lanes.Decoder.block, fcgs_block_reader.factor = (block, factor) if fast else (PLAIN_BLOCK, PLAIN_FACTOR)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    install()
    if argv[0].endswith(".yaml"):
        from . import fcgs_times

        return fcgs_times.main(argv)
    return fcgs_quick_codec.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
