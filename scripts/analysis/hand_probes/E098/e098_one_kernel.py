"""The regression's elimination (gsclab.fcgs_local.steps_of) as one CUDA kernel, a block of threads a matrix, 1 to 16 threads a row: the same bits as PyTorch's small kernels on the card, for the
heads' sizes and for matrices that are not positive definite? How long does it take, also with other jobs on the card? And does a CUDA graph capture it?

    e098_one_kernel.py          (a guest of the card: 1 GB; the result of 2026-12-28: outputs/E098/_trial/fused/one_kernel_widths.txt)

The kernel's text is that of gsclab.fcgs_fused_kernels (ONE_KERNEL), copied before it went there.
"""
import os
import sys
import time

import torch

sys.path.insert(0, "/workspace/3DGS-Compression/src")
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("GSCLAB_GPU_FRACTION", "0.05")))

SOURCE = """
extern "C" __global__ void steps_of(const float* P, float* L, float* V, int D, float tiny) {
    extern __shared__ float held[];
    float *a = held, *b = held + D * D, *d = held + 2 * D * D;
    const int w = threadIdx.x, W = blockDim.x, i = threadIdx.y;
    const long at = (long)blockIdx.x * D * D + i * D;
    for (int k = w; k <= i; k += W) { a[i * D + k] = P[at + k]; b[i * D + k] = k == i ? 1.0f : 0.0f; }
    __syncthreads();
    for (int j = 0; j < D; j++) {
        if (i == j && w == 0) { const float p = a[j * D + j]; *d = rsqrtf(p < tiny ? tiny : p); }
        __syncthreads();
        const float scale = *d;
        if (i == j) for (int k = w; k <= j; k += W) b[j * D + k] = __fmul_rn(b[j * D + k], scale);
        if (i >= j && w == 0) a[i * D + j] = __fmul_rn(a[i * D + j], scale);
        __syncthreads();
        if (i > j) {
            const float low = a[i * D + j];
            float* mine = a + i * D;
            for (int k = j + 1 + w; k <= i; k += W) mine[k] = __fsub_rn(mine[k], __fmul_rn(low, a[k * D + j]));
            mine = b + i * D;
            const float* top = b + j * D;
            for (int k = w; k <= j; k += W) mine[k] = __fsub_rn(mine[k], __fmul_rn(low, top[k]));
        }
        __syncthreads();
    }
    for (int k = w; k < D; k += W) { L[at + k] = k <= i ? a[i * D + k] : 0.0f; V[at + k] = k <= i ? b[i * D + k] : 0.0f; }
}
"""
t0 = time.time()
kernel = torch.cuda._compile_kernel(SOURCE, "steps_of")
print("compiled in", round(time.time() - t0, 2), "s")


def one(P, W=1):
    n, D = P.shape[0], P.shape[-1]
    L, V = torch.empty_like(P), torch.empty_like(P)
    kernel(grid=(n, 1, 1), block=(W, D, 1), args=[P.contiguous(), L, V, D, 1e-6], shared_mem=4 * (2 * D * D + 1))
    return L, V


TINY = 1e-6


def steps_of(P):                                                         # (gsclab.fcgs_local's, copied: importing the package takes a minute on the busy disk)
    n, D = P.shape[0], P.shape[-1]
    left, right = P.clone(), torch.diag_embed(torch.ones_like(P[..., 0]))
    L, inverse = torch.zeros_like(P), torch.zeros_like(P)
    for j in range(D):
        d = torch.rsqrt(left[:, j, j].clamp_min(TINY))[:, None]
        column, row = left[:, j:, j] * d, right[:, j, : j + 1] * d
        L[:, j:, j] = column
        inverse[:, j, : j + 1] = row
        if j + 1 < D:
            low = column[:, 1:, None]
            left[:, j + 1:, j + 1:].addcmul_(low, column[:, None, 1:], value=-1)
            right[:, j + 1:, : j + 1].addcmul_(low, row[:, None], value=-1)
    return L, inverse


def timed(work, times=200):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    took = []
    for _ in range(times):
        a.record()
        work()
        b.record()
        torch.cuda.synchronize()
        took.append(a.elapsed_time(b))
    took.sort()
    return took[0], took[len(took) // 2]


gen = torch.Generator("cuda").manual_seed(1)
for n, D, rank, jitter in ((512, 57, 80, 1e-3), (1024, 57, 40, 1e-4), (2048, 25, 30, 1e-3), (4096, 17, 20, 1e-2), (512, 57, 10, 0.0), (3, 1, 2, 0.1), (5, 64, 100, 0.1)):
    a = torch.randn(n, rank, D, device="cuda", generator=gen) * torch.rand(n, 1, D, device="cuda", generator=gen).exp()
    P = a.transpose(1, 2) @ a / rank + jitter * torch.eye(D, device="cuda")
    was, now = steps_of(P), one(P)
    print('   other widths the same', [all(bool(torch.equal(u, v)) for u, v in zip(was, one(P, W))) for W in (2, 4, 8, 16)], flush=True)
    same = [bool(torch.equal(u, v)) for u, v in zip(was, now)]
    far = [float((u - v).abs().max()) for u, v in zip(was, now)]
    residual = float((now[0] @ now[0].transpose(1, 2) - P).abs().max()), float((now[0] @ now[1] - torch.eye(D, device="cuda")).abs().max())
    print(n, D, "the same bits", same, "furthest", far, "L L^T - P", f"{residual[0]:.1e}", "L L^-1 - 1", f"{residual[1]:.1e}", flush=True)
    if n >= 512:
        print("     ms least, median: plain", [round(v, 3) for v in timed(lambda: steps_of(P), 10)], "one kernel", {W: [round(v, 3) for v in timed(lambda: one(P, W))] for W in (1, 2, 4, 8, 16)}, flush=True)
graph = torch.cuda.CUDAGraph()
P = a.transpose(1, 2) @ a / rank + 0.1 * torch.eye(D, device="cuda")
want = steps_of(P)
got = [torch.zeros_like(P), torch.zeros_like(P)]
with torch.cuda.graph(graph):
    for u, v in zip(got, one(P)):
        u.copy_(v)
torch.cuda.synchronize()
before = [float(v.abs().sum()) for v in got]
graph.replay()
torch.cuda.synchronize()
print("captured: nothing before the replay", before, ", the same bits after", [bool(torch.equal(u, v)) for u, v in zip(want, got)])
print("peak", torch.cuda.max_memory_allocated() / 2 ** 20, "MiB")
