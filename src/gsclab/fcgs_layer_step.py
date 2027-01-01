"""One step of the sent layer's solution (gsclab.fcgs_sent_layer.Layer.solve) in few kernels: the slope by Z of a picture's squared error.

Written with torch's operations a row's 56 corrections, their bounds and their slopes go through the card's memory some twenty times a step, and the features three times; on scenes of more than a few hundred thousand
seen rows that costs more than the picture. Here

- `fed_of` lays the seen rows' features out in blocks of BLOCK rows of one path and box (bfloat16, which holds their 8 bits exactly; the last block of each is filled up with rows of zeros), once for both products;
- `changed_of` goes from the product with Z to what each Gaussian writes for the picture's tiles, `asked_of` from the tiles' sums to the slopes by the product, both without laying the numbers between down;
- the products themselves are torch.bmm's (the card's tensor cores), the picture is gsclab.fcgs_way_back's.

The same as Layer.corrections, fcgs_way_back.way and Layer.slope one after another up to rounding (a test says so); those stay for everything that is judged or written.
"""
from __future__ import annotations

from functools import cache, partial

import numpy as np
import torch

from . import cuda_on_cpu
from .fcgs_way_back import GAUSSIANS, Eye, back, by_tiles, room, there

BLOCK = 1 << 10                                         # rows of a block, whose rows all take the same matrix
AT_ONCE = 1 << 19                                       # rows whose features stand laid out at a time (1 kB each)

ROWS = GAUSSIANS + r"""
#ifdef PLAIN                                                            // (on the processor)
typedef float Short;
inline float short_of(const float v) { return v; }
inline float of_short(const Short v) { return v; }
#else
typedef unsigned short Short;                                           // a bfloat16's bits
__device__ __forceinline__ Short short_of(const float v) { union { float f; unsigned u; } b; b.f = v; return (Short)((b.u + 0x7fffu + ((b.u >> 16) & 1u)) >> 16); }
__device__ __forceinline__ float of_short(const Short v) { union { float f; unsigned u; } b; b.u = (unsigned)v << 16; return b.f; }
#endif
__device__ __forceinline__ float of_half(const unsigned short h)
{
    union { float f; unsigned u; } b;
    b.u = (h & 0x7fffu) << 13;
    b.f *= 5.192296858534828e33f;                                       // 2^112
    b.u |= (h & 0x8000u) << 16;
    return b.f;
}

struct Rows {
    const int* __restrict__ table;              // [4, blocks]: each block's first and last (+ 1) seen row, its path (0: fea) x boxes + box, 2 x box + path
    const int* __restrict__ places;             // [seen]: their places in the layer's order
    const long long* __restrict__ rows;         // [N]: the scene's rows in that order
    const Short* __restrict__ made;             // [blocks x BLOCK, 56]: the features times Z
    const unsigned short* __restrict__ first;   // [N, 56], half: what the shared network makes of the row
    const unsigned short* __restrict__ dec;     // [N, 48], half: the decoded colours
    const float* __restrict__ geo;              // [N, 8]
    const float* __restrict__ unit;             // [2, 56]
    float end;                                  // of the feq path's colours: half a step
    int blocks, boxes;
};
struct Row { long long i; int k, at, path; };   // the scene's row, its place among the blocks, among the seen rows; -1: a filling one

__device__ __forceinline__ Row row_of(const Rows r, const int k)
{
    const int b = k / BLOCK, at = r.table[b] + k % BLOCK;
    if (at >= r.table[r.blocks + b]) return {-1, k, 0, 0};
    return {r.rows[r.places[at]], k, at, r.table[2 * r.blocks + b] / r.boxes};
}

// The c-th correction before its bound, in parts of the bound where it bends (Layer: bounded).
__device__ __forceinline__ float asked(const Rows r, const Row w, const int c) { return of_half(r.first[56 * w.i + c]) + of_short(r.made[56 * (size_t)w.k + c]) * r.unit[56 * w.path + c] * (1.0f / FINE); }
__device__ __forceinline__ bool ends(const Row w, const int c) { return w.path && c < 48; }
__device__ __forceinline__ float bent(const Rows r, const Row w, const int c) { return tanhf(asked(r, w, c) / (MOST * r.unit[56 * w.path + c])); }
__device__ __forceinline__ float correction(const Rows r, const Row w, const int c)
{
    return ends(w, c) ? fminf(fmaxf(asked(r, w, c), -r.end), r.end) : MOST * r.unit[56 * w.path + c] * bent(r, w, c);
}
struct Colours { Rows r; Row w; __device__ float operator()(int k, int j) const { const int c = 3 * k + j; return of_half(r.dec[48 * w.i + c]) + correction(r, w, c); } };
"""

FED = ROWS + r"""
// Threads (GROUPS, 8): one for 8 numbers of a row, 8 rows a block of threads.
extern "C" __global__ void fed_of(const signed char* __restrict__ x, const int* __restrict__ table, const int* __restrict__ places, Short* __restrict__ out, const int blocks, const int from, const int deep)
{
    const int slot = 8 * blockIdx.x + threadIdx.y, b = from + slot / BLOCK, at = table[b] + slot % BLOCK;
    const signed char* row = at < table[blocks + b] ? x + (size_t)places[at] * deep : 0;
    for (int c = 8 * threadIdx.x; c < 8 * threadIdx.x + 8 && c < deep; c++) out[(size_t)slot * deep + c] = row ? short_of((float)row[c]) : short_of(0.0f);
}
"""

GIVEN = "const int* table, const int* places, const long long* rows, const Short* made, const unsigned short* first, const unsigned short* dec, const float* geo, const float* unit, const float* pos, " \
        "const float* m, const float* full, const float* eye, float4* form, float* rest, float2* place, float* rgb, int* many, const float end, const int blocks, const int boxes, " \
        "const int W, const int H, const float fx, const float fy, const float tx, const float ty"
TAKEN = r"""
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= blocks * BLOCK) return;
    const Rows r = {table, places, rows, made, first, dec, geo, unit, end, blocks, boxes};
    const Row w = row_of(r, k);
    const View v = {m, full, eye, W, H, fx, fy, tx, ty};
    float g[8];
    if (w.i >= 0) for (int c = 0; c < 8; c++) g[c] = geo[8 * w.i + c] + correction(r, w, 48 + c);
"""
CHANGED = ROWS + f'extern "C" __global__ void changed_of({GIVEN})\n{{' + TAKEN + r"""
    const Tiles t = {form, rest, place, rgb, many};
    if (w.i < 0) unseen(k, t);
    else show(k, pos + 3 * w.i, g, Colours{r, w}, v, t);
}
"""
ASKED = ROWS + f'extern "C" __global__ void asked_of({GIVEN}, const float* __restrict__ sums, Short* __restrict__ out, unsigned char* __restrict__ lit)\n{{' + TAKEN + r"""
    float o[56] = {0.0f};
    if (w.i >= 0) {
        lit[w.at] = many[k] && sums[8 * (size_t)k + 7] > 0.0f;
        if (many[k]) slopes_by(sums + 8 * (size_t)k, pos + 3 * w.i, g, rgb + 3 * (size_t)k, v, o);
    }
    for (int c = 0; c < 56; c++) {
        float by = o[c];
        if (w.i >= 0 && many[k]) {
            by *= unit[56 * w.path + c];
            if (!ends(w, c)) { const float t = bent(r, w, c); by *= 1.0f - t * t; }        // (the feq path's end is passed over)
        }
        out[56 * (size_t)k + c] = short_of(by);
    }
}
"""


@cache
def kernel(name: str, most: float, fine: int, cuda: bool = True):
    # (torch.cuda puts `extern "C"` before a source that does not begin with it: on a line of its own that changes nothing)
    source = f"\n#define BLOCK {BLOCK}\n#define MOST {most}f\n#define FINE {fine}.0f\n" + ("" if cuda else "#define PLAIN\n") + {"fed_of": FED, "changed_of": CHANGED, "asked_of": ASKED}[name]
    return torch.cuda._compile_kernel(source, name) if cuda else cuda_on_cpu.compiled(source, name)


def blocks_of(ends: list, many: int) -> np.ndarray:
    """`table` (Rows) of seen rows whose paths' boxes end there."""
    ends = np.asarray(ends)
    begins = np.concatenate([[0], ends[:-1]])
    of = np.repeat(np.arange(len(ends)), -(-(ends - begins) // BLOCK))
    starts = begins[of] + BLOCK * (np.arange(len(of)) - np.searchsorted(of, of))
    return np.stack([starts, np.minimum(starts + BLOCK, ends[of]), of, 2 * (of % many) + of // many]).astype(np.int32)


@torch.no_grad()
def slope(layer, z: torch.Tensor, eye: Eye, want: torch.Tensor, seen: tuple, scale: float, filtered=None, noise: torch.Tensor | None = None) -> tuple:
    """(like z: the slope by it of scale / 2 x the summed square of (the picture held between 0 and 1) - want, [seen] which of the seen rows hold light in this view, `by_tiles`' last word). Where `filtered` is
    given, a function of pictures, the slope for filtered(the picture's error) in the error's place; where `noise` [3, H, W] is given a fourth thing: the slope for that in the error's place (at the same picture)."""
    from .fcgs_sent_layer import FINE, MOST

    s, many, deep, d, cuda = layer.s, layer.many, z.shape[2], z.device, z.is_cuda
    (places, ends), short = seen, torch.bfloat16 if cuda else torch.float32
    taken = {layer.x: torch.int8, layer.rows: torch.int64, layer.first: torch.half, s.dec: torch.half, s.geo: torch.float32, s.pos: torch.float32, places: torch.int32}
    assert all(t.dtype == kind and t.is_contiguous() for t, kind in taken.items()), [(t.dtype, t.shape) for t in taken]            # (the kernels read what stands at their addresses)
    table = torch.from_numpy(blocks_of(ends, many)).to(d, non_blocking=True)
    blocks, lit = table.shape[1], torch.zeros(len(places), dtype=torch.uint8, device=d)
    if not blocks:
        return torch.zeros_like(z), lit.bool(), torch.zeros(1, dtype=torch.bool, device=d), *(() if noise is None else (torch.zeros_like(z),))
    run, n = partial(kernel, most=MOST, fine=FINE, cuda=cuda), blocks * BLOCK

    def fed(a: int, b: int) -> torch.Tensor:
        x = torch.empty(b - a, BLOCK, deep, dtype=short, device=d)
        run("fed_of")(grid=(-(-(b - a) * BLOCK // 8), 1, 1), block=(-(-deep // 8), 8, 1), args=[layer.x, table, places, x, blocks, a, deep])
        return x

    parts = [(a, min(blocks, a + AT_ONCE // BLOCK)) for a in range(0, blocks, AT_ONCE // BLOCK)]
    matrices, made, x = (z[:1] + z[1:] if many > 1 else z).to(short).view(2 * many, deep, 56), torch.empty(blocks, BLOCK, 56, dtype=short, device=d), None
    for a, b in parts:
        x = None                                                        # (half a gigabyte: not two of them at a time)
        x = fed(a, b)
        torch.bmm(x, matrices[table[3, a: b]], out=made[a: b])
    tiles, by = room(n, d), torch.empty_like(made)
    given = [table, places, layer.rows, made, layer.first, s.dec, s.geo, layer.unit.contiguous(), s.pos, eye.m, eye.full, eye.eye, *tiles, 0.5 * layer.stride, blocks, many, eye.W, eye.H, *eye.lens]
    grid = dict(grid=(-(-n // 256), 1, 1), block=(256, 1, 1))
    run("changed_of")(**grid, args=given)
    if filtered is None and noise is None:
        sums, _, crowded = by_tiles(eye, tiles, want, scale)
        ways = [sums]
    else:
        picture, went, crowded = there(eye, tiles)
        off, on = picture.clamp_max(1) - want, picture <= 1             # (what is brighter than 1 is shown as 1: it has no slope)
        ways = [back(eye, tiles, went, scale * on * way) for way in (off if filtered is None else filtered(off), *(() if noise is None else (noise,)))]
    slopes = []
    for sums in ways:
        run("asked_of")(**grid, args=[*given, sums, by, lit])
        g = torch.zeros(2 * many, deep, 56, device=d)
        for a, b in parts:
            if len(parts) > 1:
                x = None
                x = fed(a, b)
            g.index_add_(0, table[3, a: b], torch.bmm(x.transpose(1, 2), by[a: b]).float())
        g = g.view(many, 2, deep, 56).div_(FINE)
        slopes.append(torch.cat([g.sum(0, keepdim=True), g]) if many > 1 else g)
    return slopes[0], lit.bool(), crowded, *slopes[1:]
