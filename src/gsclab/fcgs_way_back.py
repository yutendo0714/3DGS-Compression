"""A picture's squared error and its slopes by the numbers of the Gaussians that stand in it (48 of the colours, opacity, sizes, orientation), for solutions that go thousands of steps (gsclab.fcgs_sent_layer).

The installed rasteriser draws a picture and then goes its way back in kernels of its own; that way back takes most of such a step: for every pair of a pixel and a Gaussian it adds nine numbers to the card's main
memory one by one, and it asks every pixel of a tile about every Gaussian of the tile. Here one kernel goes both ways, tile by tile (`tiles_of`):

- each Gaussian is first held against the tile's eight patches of 8 x 4 pixels, and only the patches that it can reach are asked; a tile's list itself holds only Gaussians that can reach it;
- a warp has one patch; what its 32 pixels give to a Gaussian is summed inside the warp, by halves (nine shuffles for eight numbers), and is then added to the main memory at once;
- on the way back a pixel follows one number instead of three colours: the colours come in only by their product with the pixel's own slopes;
- the slopes by the places are left out: nothing moves. So the Gaussians' order by depth stays, too, and the lists need a sort by tiles alone;
- a Gaussian's form is kept in its own measure (`form_of`), in which nothing cancels. In the entries of the inverse covariance, which the installed rasteriser works with, the last digits of a Gaussian that is a
  thousand times longer than wide are lost: its slopes for such ones, right in front of a camera, are noise (two runs of it differ by as much as they are large).

Where a picture's error is to be filtered as a whole before it goes back (gsclab.fcgs_sent_layer), the way there and the way back are kernels of their own (`there_of`, `back_of`: the same text), and between them a pixel
keeps two numbers: how far down its tile's list it went, and what light was left there.

Nothing in a step makes the processor wait for the card. The limits and constants are the rasteriser's, so picture and slopes are those that it would give with more digits (tests/test_gsclab.py: against autograd in
double precision; and against the installed one, where that one gives the same twice). Judged pictures are always the installed rasteriser's.
"""
from __future__ import annotations

import math
from functools import cache, partial

import torch

from . import cuda_on_cpu

COMMON = r"""
#define ALL 0xffffffffu
#define SIDE 16                                                         // pixels of a tile, each way (the rasteriser's own tiles)

struct Three { float x, y, z; };
__device__ __forceinline__ Three cross(const Three a, const Three b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }

// 3DGS's harmonics (its order and signs) of the direction from the eye to a place.
__device__ __forceinline__ void harmonics(float x, float y, float z, float* h)
{
    const float one = 1.0f / sqrtf(x * x + y * y + z * z);
    x *= one; y *= one; z *= one;
    const float xx = x * x, yy = y * y, zz = z * z;
    const float c1 = 0.4886025119029199f, c2 = 1.0925484305920792f, c3 = 0.31539156525252005f, c4 = 0.5462742152960396f, c5 = 0.5900435899266435f, c6 = 2.890611442640554f;
    const float c7 = 0.4570457994644658f, c8 = 0.3731763325901154f, c9 = 1.445305721320277f;
    h[0] = 0.28209479177387814f;
    h[1] = -c1 * y; h[2] = c1 * z; h[3] = -c1 * x;
    h[4] = c2 * x * y; h[5] = -c2 * y * z; h[6] = c3 * (2 * zz - xx - yy); h[7] = -c2 * x * z; h[8] = c4 * (xx - yy);
    h[9] = -c5 * y * (3 * xx - yy); h[10] = c6 * x * y * z; h[11] = -c7 * y * (4 * zz - xx - yy); h[12] = c8 * z * (2 * zz - 3 * xx - 3 * yy);
    h[13] = -c7 * x * (4 * zz - xx - yy); h[14] = c9 * z * (xx - yy); h[15] = -c5 * x * (xx - 3 * yy);
}

// A Gaussian as a view sees it: the rows that take a small way in space to the picture's pixels, turned into the Gaussian's own axes (u, v), and their cross product; its squared sizes (q), and u times these
// (p); its covariance in the picture (a, b, c; the rasteriser adds 0.3 square pixels) and that one's determinant, as a sum in which nothing cancels.
struct Seen { Three u, v, over, q, p; float a, b, c, det, z, one, qw, qx, qy, qz; };
__device__ __forceinline__ Seen seen(const float* pos, const float* g, const float* m, const float fx, const float fy, const float tx, const float ty)
{
    Seen s;
    const float X = pos[0], Y = pos[1], Z = pos[2], z = m[2] * X + m[6] * Y + m[10] * Z + m[14];
    const float over = fminf(1.3f * tx, fmaxf(-1.3f * tx, (m[0] * X + m[4] * Y + m[8] * Z + m[12]) / z)), down = fminf(1.3f * ty, fmaxf(-1.3f * ty, (m[1] * X + m[5] * Y + m[9] * Z + m[13]) / z));
    const Three t0 = {fx / z * (m[0] - over * m[2]), fx / z * (m[4] - over * m[6]), fx / z * (m[8] - over * m[10])};
    const Three t1 = {fy / z * (m[1] - down * m[2]), fy / z * (m[5] - down * m[6]), fy / z * (m[9] - down * m[10])};
    s.z = z;
    s.one = 1.0f / fmaxf(sqrtf(g[4] * g[4] + g[5] * g[5] + g[6] * g[6] + g[7] * g[7]), 1e-12f);
    const float w = s.qw = g[4] * s.one, x = s.qx = g[5] * s.one, y = s.qy = g[6] * s.one, k = s.qz = g[7] * s.one;
    const float r00 = 1 - 2 * (y * y + k * k), r01 = 2 * (x * y - w * k), r02 = 2 * (x * k + w * y);
    const float r10 = 2 * (x * y + w * k), r11 = 1 - 2 * (x * x + k * k), r12 = 2 * (y * k - w * x);
    const float r20 = 2 * (x * k - w * y), r21 = 2 * (y * k + w * x), r22 = 1 - 2 * (x * x + y * y);
    s.u = {r00 * t0.x + r10 * t0.y + r20 * t0.z, r01 * t0.x + r11 * t0.y + r21 * t0.z, r02 * t0.x + r12 * t0.y + r22 * t0.z};
    s.v = {r00 * t1.x + r10 * t1.y + r20 * t1.z, r01 * t1.x + r11 * t1.y + r21 * t1.z, r02 * t1.x + r12 * t1.y + r22 * t1.z};
    const float e0 = expf(g[1]), e1 = expf(g[2]), e2 = expf(g[3]), q0 = e0 * e0, q1 = e1 * e1, q2 = e2 * e2;
    s.q = {q0, q1, q2};
    s.p = {q0 * s.u.x, q1 * s.u.y, q2 * s.u.z};
    const float a = s.p.x * s.u.x + s.p.y * s.u.y + s.p.z * s.u.z, c = q0 * s.v.x * s.v.x + q1 * s.v.y * s.v.y + q2 * s.v.z * s.v.z;
    const Three n = s.over = cross(s.u, s.v);
    s.a = a + 0.3f;
    s.b = s.p.x * s.v.x + s.p.y * s.v.y + s.p.z * s.v.z;
    s.c = c + 0.3f;
    s.det = 0.09f + 0.3f * (a + c) + q1 * q2 * n.x * n.x + q0 * q2 * n.y * n.y + q0 * q1 * n.z * n.z;
    return s;
}

// What a pixel asks of a Gaussian is kept as three numbers f.x, f.y, f.z (and the opacity, f.w): with the way (x, y) from the pixel to its centre, one = f.x x and two = f.z (y - f.y x) are that way in the
// Gaussian's own measure in the picture (by the covariance's Cholesky factor: f.x = 1 / sqrt(a), f.y = b / a, f.z = sqrt(a / det)), and one^2 + two^2 is the form's value. For a Gaussian that is a thousand times
// longer than wide the entries of the covariance's inverse would cancel one another down to the last digits; here nothing does, neither there nor in the slopes on the way back.
__device__ __forceinline__ float4 form_of(const float a, const float b, const float det, const float opacity) { return {1.0f / sqrtf(a), b / a, sqrtf(a / det), opacity}; }

// How far (a form's value) a Gaussian of a given opacity reaches with an alpha of 1/255: under 0 nowhere.
__device__ __forceinline__ float reach_of(const float opacity) { return 2.0f * logf(fmaxf(255.0f * opacity, 1e-30f)) + 1e-3f; }

// How much the last digits can move that value: `across` and `down`: the numbers of pixels that it is made of.
__device__ __forceinline__ float digits_of(const float4 f, const float across, const float down) { return 2e-6f * (f.x * across + f.z * (fabsf(f.y) * across + down)); }

// The least value of a form own u^2 + beside (v - lean u)^2 where u is given and v lies between two bounds.
__device__ __forceinline__ float least(const float u, const float from, const float to, const float own, const float beside, const float lean)
{
    const float low = lean * u, off = fminf(fmaxf(low, from), to) - low;
    return own * u * u + beside * off * off;
}

// Its least value over a rectangle [u0, u1] x [v0, v1]: on the two sides that face the centre (0, 0), or 0 in the centre itself.
struct Sides { float p, q, r, one, lean; };     // (1 / a, a / det, c / det, 1 / c, b / c)
__device__ __forceinline__ Sides sides_of(const float4 f)
{
    const float p = f.x * f.x, q = f.z * f.z, r = f.y * f.y * q + p;
    return {p, q, r, p * q / r, f.y * q / r};
}
__device__ __forceinline__ float nearest(const float u0, const float u1, const float v0, const float v1, const float lean, const Sides s)
{
    return fminf(least(fminf(fmaxf(0.0f, u0), u1), v0, v1, s.p, s.q, lean), least(fminf(fmaxf(0.0f, v0), v1), u0, u1, s.one, s.r, s.lean));
}

// Which tiles a Gaussian is asked for: those of the square of three standard deviations around it, as the rasteriser has it, as far as it can reach them. The k-th of them goes to at(k, tile); how many there are.
template <class F> __device__ __forceinline__ int tiles_for(const float2 place, const float4 f, const float a, const float c, const float det, const int W, const int H, F at)
{
    const float reach = reach_of(f.w);
    if (!(reach >= 0.0f)) return 0;
    const int wide = (W + SIDE - 1) / SIDE, high = (H + SIDE - 1) / SIDE;
    const float mid = 0.5f * (a + c), off = sqrtf(fmaxf(0.1f, mid * mid - det));
    const int radius = (int)ceilf(3.0f * sqrtf(fmaxf(mid + off, mid - off)));
    int x0 = (int)((place.x - radius) / SIDE), x1 = (int)((place.x + radius + SIDE - 1) / SIDE), y0 = (int)((place.y - radius) / SIDE), y1 = (int)((place.y + radius + SIDE - 1) / SIDE);
    x0 = min(wide, max(0, x0)); x1 = min(wide, max(0, x1)); y0 = min(high, max(0, y0)); y1 = min(high, max(0, y1));
    const Sides s = sides_of(f);
    int k = 0;
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) {
        const float u1 = place.x - SIDE * x, u0 = u1 - (SIDE - 1), v1 = place.y - SIDE * y, v0 = v1 - (SIDE - 1);
        const float far = digits_of(f, fmaxf(fabsf(u0), fabsf(u1)) + W, fmaxf(fabsf(v0), fabsf(v1)) + H);
        if (!(nearest(u0, u1, v0, v1, f.y, s) > reach + far)) at(k++, y * wide + x);
    }
    return k;
}
"""

GAUSSIANS = COMMON + r"""
struct View { const float* __restrict__ m; const float* __restrict__ full; const float* __restrict__ eye; int W, H; float fx, fy, tx, ty; };      // (m, full: the view's matrix and the one with the projection, column by column)
struct Tiles {
    float4* __restrict__ form;                  // [n]: form_of
    float* __restrict__ rest;                   // [n, 4]: a, c and the determinant of the covariance; the depth (without a tile: more than any)
    float2* __restrict__ place;                 // [n]: the centre in the picture
    float* __restrict__ rgb;                    // [n, 3]
    int* __restrict__ many;                     // [n]: in how many tiles' lists it stands
};
struct Nothing { __device__ void operator()(int, int) const {} };

__device__ __forceinline__ void unseen(const size_t i, const Tiles t) { t.many[i] = 0; t.rest[4 * i + 3] = 3e38f; }

// The i-th Gaussian (its place q, the 8 numbers g of its geometry before activation, colour(k, j): coefficient k of colour j) as the view v sees it.
template <class C> __device__ __forceinline__ void show(const size_t i, const float* q, const float* g, const C colour, const View v, const Tiles t)
{
    unseen(i, t);
    const Seen s = seen(q, g, v.m, v.fx, v.fy, v.tx, v.ty);
    if (s.z <= 0.2f) return;
    const float* f = v.full;
    const float w = 1.0f / (f[3] * q[0] + f[7] * q[1] + f[11] * q[2] + f[15] + 0.0000001f);
    const float right = (f[0] * q[0] + f[4] * q[1] + f[8] * q[2] + f[12]) * w, below = (f[1] * q[0] + f[5] * q[1] + f[9] * q[2] + f[13]) * w;
    const float2 at = {(float)(((right + 1.0) * v.W - 1.0) * 0.5), (float)(((below + 1.0) * v.H - 1.0) * 0.5)};
    const float4 form = form_of(s.a, s.b, s.det, 1.0f / (1.0f + expf(-g[0])));
    const int k = tiles_for(at, form, s.a, s.c, s.det, v.W, v.H, Nothing());
    if (!k) return;
    t.many[i] = k;
    t.form[i] = form;
    t.place[i] = at;
    float* e = t.rest + 4 * i;
    e[0] = s.a; e[1] = s.c; e[2] = s.det; e[3] = s.z;
    float h[16];
    harmonics(q[0] - v.eye[0], q[1] - v.eye[1], q[2] - v.eye[2], h);
    for (int j = 0; j < 3; j++) {
        float sum = 0.5f;
        for (int l = 0; l < 16; l++) sum += h[l] * colour(l, j);
        t.rgb[3 * i + j] = fmaxf(sum, 0.0f);
    }
}

// Its 56 slopes o from the tiles' eight sums s.
__device__ __forceinline__ void slopes_by(const float* s, const float* q, const float* g, const float* rgb, const View v, float* o)
{
    float h[16];
    harmonics(q[0] - v.eye[0], q[1] - v.eye[1], q[2] - v.eye[2], h);
    for (int c = 0; c < 3; c++) {
        const float by = rgb[c] > 0.0f ? s[c] : 0.0f;                   // (a colour below 0 is shown as 0)
        for (int k = 0; k < 16; k++) o[3 * k + c] = h[k] * by;
    }
    const float op = 1.0f / (1.0f + expf(-g[0]));
    o[48] = s[3] * op * (1.0f - op);
    // By the sizes and by a small turn around each of the Gaussian's axes. Its three axes as the picture shows them, in its own measure there: x_j = f.x u_j and y_j = f.z (v_j - f.y u_j), this one written out so
    // that nothing cancels; with the sums S = (s4, s5; s5, s6) of the ways that the pixels stand apart from it, times their slopes, all that is asked for are products of these axes with S between them.
    const Seen e = seen(q, g, v.m, v.fx, v.fy, v.tx, v.ty);
    const float one = 1.0f / sqrtf(e.a), two = 1.0f / sqrtf(e.a * e.det);
    const Three low = cross(e.over, e.p), x = {one * e.u.x, one * e.u.y, one * e.u.z}, y = {two * (low.x + 0.3f * e.v.x), two * (low.y + 0.3f * e.v.y), two * (low.z + 0.3f * e.v.z)};
    const Three a = {s[4] * x.x + s[5] * y.x, s[4] * x.y + s[5] * y.y, s[4] * x.z + s[5] * y.z}, b = {s[5] * x.x + s[6] * y.x, s[5] * x.y + s[6] * y.y, s[5] * x.z + s[6] * y.z};
    o[49] = op * e.q.x * (x.x * a.x + y.x * b.x);
    o[50] = op * e.q.y * (x.y * a.y + y.y * b.y);
    o[51] = op * e.q.z * (x.z * a.z + y.z * b.z);
    const float w0 = 2 * e.one * op * (e.q.y - e.q.z) * (x.y * a.z + y.y * b.z), w1 = 2 * e.one * op * (e.q.z - e.q.x) * (x.z * a.x + y.z * b.x), w2 = 2 * e.one * op * (e.q.x - e.q.y) * (x.x * a.y + y.x * b.y);
    o[52] = -e.qx * w0 - e.qy * w1 - e.qz * w2;
    o[53] = e.qw * w0 - e.qz * w1 + e.qy * w2;
    o[54] = e.qz * w0 + e.qw * w1 - e.qx * w2;
    o[55] = -e.qy * w0 + e.qx * w1 + e.qw * w2;
}
"""

FORMS = GAUSSIANS + r"""
struct Coefficients { const float* c; __device__ float operator()(int k, int j) const { return c[3 * k + j]; } };
extern "C" __global__ void forms_of(
    const float* __restrict__ pos,              // [n, 3]
    const float* __restrict__ geo,              // [n, 8]: the opacity before its sigmoid, the sizes' logarithms, the quaternion as it stands
    const float* __restrict__ colours,          // [n, 48]: coefficient by coefficient
    const float* m, const float* full, const float* eye,        // [16], [16], [3]: View
    float4* form, float* rest, float2* place, float* rgb, int* many,            // out: Tiles
    const int n, const int W, const int H, const float fx, const float fy, const float tx, const float ty)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) show(i, pos + 3 * (size_t)i, geo + 8 * (size_t)i, Coefficients{colours + 48 * (size_t)i}, View{m, full, eye, W, H, fx, fy, tx, ty}, Tiles{form, rest, place, rgb, many});
}
"""

PAIRS = COMMON + r"""
struct Write {
    short* tile; int* who; int i, left;
    __device__ void operator()(int k, int t) const { if (k < left) { tile[k] = (short)t; who[k] = i; } }
};
extern "C" __global__ void pairs_of(
    const long long* __restrict__ order,        // [n]: the Gaussians from the front to the back
    const long long* __restrict__ ends,         // [n]: in this order, the places in the list up to each one's last
    const int* __restrict__ many,
    const float4* __restrict__ form, const float* __restrict__ rest, const float2* __restrict__ place,      // forms_of
    short* tile, int* who,                      // out [room]: the list's tiles and Gaussians
    const int n, const int room, const int W, const int H)
{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= n) return;
    const int i = (int)order[k], count = many[i];
    const long long from = ends[k] - count;
    if (!count || from >= room) return;
    const float* e = rest + 4 * (size_t)i;
    const int left = (int)min((long long)count, room - from);
    const int found = tiles_for(place[i], form[i], e[0], e[1], e[2], W, H, Write{tile + from, who + from, i, left});
    for (int j = found; j < left; j++) tile[from + j] = 32767;
}
"""

TILES = COMMON + r"""
#define MANY 256                                                        // threads of a tile (its pixels), and Gaussians fetched at a time

// Three kernels: tiles_of goes THERE and BACK at once, there_of only THERE, back_of only BACK.
extern "C" __global__ void __launch_bounds__(MANY) KERNEL(
    const long long* __restrict__ order,        // the tiles, those with the most Gaussians first
    const int* __restrict__ starts,             // [tiles + 1]: where each one's Gaussians begin in the list
    const int* __restrict__ who,                // the list, each tile's Gaussians from the front to the back
    const float4* __restrict__ form, const float2* __restrict__ place, const float* __restrict__ rgb,       // forms_of
#if THERE && BACK
    const float* __restrict__ want,             // [3, H, W]: what the picture should show, from 0 to 1
#elif BACK
    const float* __restrict__ by,               // [3, H, W]: the slopes by the picture's pixels
#endif
#if BACK
    float* __restrict__ sums,                   // [n, 8], added to: the slopes by the colour (3), those by the opacity (k), k one one, k one two, k two two (form_of), and what the Gaussian weighs in the picture
#endif
#if THERE
    float* __restrict__ picture,                // out [3, H, W], where `shown`
#endif
#if !(THERE && BACK)
    float* __restrict__ light, int* __restrict__ last,          // [H, W], from there_of to back_of: the light left behind a pixel's last Gaussian, and that one's place in the tile's list (+ 1)
#endif
    const int W, const int H, const float scale, const int shown)
{
    __shared__ float4 forms[MANY];
    __shared__ float3 colours[MANY];
    __shared__ float2 places[MANY];
    __shared__ int ids[MANY];
    __shared__ unsigned char reach[MANY];

    const int tile = (int)order[blockIdx.x], wide = (W + SIDE - 1) / SIDE, tx = SIDE * (tile % wide), ty = SIDE * (tile / wide);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int x = tx + 8 * (warp & 1) + (lane & 7), y = ty + 4 * (warp >> 1) + (lane >> 3), pixel = y * W + x;
    const bool inside = x < W && y < H;
    const float px = (float)x, py = (float)y;
    const int begin = starts[tile], count = starts[tile + 1] - begin;

    // Which of the tile's patches a fetched Gaussian can reach, a little generously (its form's least value over the patch's whole rectangle).
    auto fetch = [&](const int first) {
        unsigned hit = 0;
        if (first + t < count) {
            const int id = who[begin + first + t];
            const float4 f = form[id];
            const float2 p = place[id];
            const Sides s = sides_of(f);
            const float X = p.x - tx, Y = p.y - ty, most = reach_of(f.w) + digits_of(f, fabsf(X) + SIDE + W, fabsf(Y) + SIDE + H);
            for (int k = 0; k < 8; k++) {
                const float u1 = X - 8 * (k & 1), v1 = Y - 4 * (k >> 1);
                hit |= (unsigned)!(nearest(u1 - 7, u1, v1 - 3, v1, f.y, s) > most) << k;             // (what is no number counts as reached)
            }
            forms[t] = f;
            places[t] = p;
            ids[t] = id;
            colours[t] = make_float3(rgb[3 * (size_t)id], rgb[3 * (size_t)id + 1], rgb[3 * (size_t)id + 2]);
        }
        reach[t] = (unsigned char)hit;
    };

    // There: from the front to the back, until nothing more than a ten thousandth of the light is left.
    float T = 1.0f, r = 0.0f, g = 0.0f, b = 0.0f;
    int mine = 0, first = 0, loaded = -1;
#if THERE
    bool done = !inside;
    for (; first < count; first += MANY) {
        if (__syncthreads_and(done)) break;
        fetch(first);
        loaded = first;
        __syncthreads();
        for (int s = 0; s < MANY; s += 32) {
            unsigned bits = __ballot_sync(ALL, (reach[s + lane] >> warp) & 1);
            while (bits) {
                const int j = s + __ffs(bits) - 1;
                bits &= bits - 1;
                const float4 f = forms[j];
                const float2 p = places[j];
                const float dx = p.x - px, one = f.x * dx, two = f.z * (p.y - py - f.y * dx), power = -0.5f * (one * one + two * two);
                const float alpha = fminf(0.99f, f.w * expf(power));
                if (!done && !(alpha < 1.0f / 255.0f)) {
                    const float after = T * (1.0f - alpha);
                    if (after < 0.0001f) done = true;
                    else {
                        const float3 c = colours[j];
                        const float w = alpha * T;
                        r += c.x * w; g += c.y * w; b += c.z * w;
                        T = after;
                        mine = first + j + 1;
                    }
                }
            }
            if (__all_sync(ALL, done)) break;
        }
        __syncthreads();
    }
#endif

    // The slopes by this pixel, of scale x (the picture held between 0 and 1 - what it should show)^2 / 2.
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (inside) {
        const size_t all = (size_t)W * H;
#if THERE
        if (shown) { picture[pixel] = r; picture[pixel + all] = g; picture[pixel + 2 * all] = b; }
#endif
#if THERE && BACK
        s0 = r <= 1.0f ? scale * (r - want[pixel]) : 0.0f;
        s1 = g <= 1.0f ? scale * (g - want[pixel + all]) : 0.0f;
        s2 = b <= 1.0f ? scale * (b - want[pixel + 2 * all]) : 0.0f;
#elif THERE
        light[pixel] = T; last[pixel] = mine;
#else
        T = light[pixel]; mine = last[pixel];
        s0 = scale * by[pixel]; s1 = scale * by[pixel + all]; s2 = scale * by[pixel + 2 * all];
#endif
    }

#if BACK
    // And back. `behind`: the colour of all that lies behind, times the pixel's slopes.
    float behind = 0.0f;
    const bool h16 = lane & 16, h8 = lane & 8, h4 = lane & 4;
    const int slot = (h16 ? 4 : 0) + (h8 ? 2 : 0) + (h4 ? 1 : 0);
#if !THERE
    __shared__ int deepest;                                             // of the tile's pixels
    if (!t) deepest = 0;
    __syncthreads();
    atomicMax(&deepest, mine);
    __syncthreads();
    loaded = (deepest + MANY - 1) / MANY * MANY - MANY;
#endif
    for (first = loaded; first >= 0; first -= MANY) {
        if (!THERE || first != loaded) {
            fetch(first);
            __syncthreads();
        }
        for (int s = MANY - 32; s >= 0; s -= 32) {
            unsigned bits = __ballot_sync(ALL, (reach[s + lane] >> warp) & 1);
            while (bits) {
                const int top = 31 - __clz(bits), j = s + top;
                bits ^= 1u << top;
                const float4 f = forms[j];
                const float2 p = places[j];
                const float dx = p.x - px, one = f.x * dx, two = f.z * (p.y - py - f.y * dx), power = -0.5f * (one * one + two * two);
                const float G = expf(power), alpha = fminf(0.99f, f.w * G);
                const bool on = first + j < mine && !(alpha < 1.0f / 255.0f);
                if (!__any_sync(ALL, on)) continue;
                const float3 c = colours[j];
                float w = 0.0f, k = 0.0f;
                if (on) {
                    const float over = c.x * s0 + c.y * s1 + c.z * s2 - behind;
                    T = T / (1.0f - alpha);
                    w = alpha * T;
                    k = G * T * over;
                    behind += alpha * over;
                }
                // Eight sums over the warp's 32 pixels: each half of the warp takes four of them from the other, then each quarter two, each eighth one.
                const float k1 = k * one, v0 = w * s0, v1 = w * s1, v2 = w * s2, v4 = k1 * one, v5 = k1 * two, v6 = k * two * two;
                const float a0 = (h16 ? v4 : v0) + __shfl_xor_sync(ALL, h16 ? v0 : v4, 16), a1 = (h16 ? v5 : v1) + __shfl_xor_sync(ALL, h16 ? v1 : v5, 16);
                const float a2 = (h16 ? v6 : v2) + __shfl_xor_sync(ALL, h16 ? v2 : v6, 16), a3 = (h16 ? w : k) + __shfl_xor_sync(ALL, h16 ? k : w, 16);
                const float b0 = (h8 ? a2 : a0) + __shfl_xor_sync(ALL, h8 ? a0 : a2, 8), b1 = (h8 ? a3 : a1) + __shfl_xor_sync(ALL, h8 ? a1 : a3, 8);
                float sum = (h4 ? b1 : b0) + __shfl_xor_sync(ALL, h4 ? b0 : b1, 4);
                sum += __shfl_xor_sync(ALL, sum, 2);
                sum += __shfl_xor_sync(ALL, sum, 1);
                if (!(lane & 3)) atomicAdd(sums + 8 * (size_t)ids[j] + slot, sum);
            }
        }
        __syncthreads();
    }
#endif
}
"""
WAYS = {"tiles_of": (1, 1), "there_of": (1, 0), "back_of": (0, 1)}

NUMBERS = GAUSSIANS + r"""
extern "C" __global__ void numbers_of(
    const float* __restrict__ sums,             // [n, 8]: tiles_of
    const float* __restrict__ pos, const float* __restrict__ geo, const float* m, const float* eye, const float* __restrict__ rgb, const int* __restrict__ many,        // as for and from forms_of
    float* __restrict__ out,                    // [n, 56]
    const int n, const int W, const int H, const float fx, const float fy, const float tx, const float ty)
{
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)n) return;
    float o[56] = {0.0f};
    if (many[i]) slopes_by(sums + 8 * i, pos + 3 * i, geo + 8 * i, rgb + 3 * i, View{m, m, eye, W, H, fx, fy, tx, ty}, o);
    for (int k = 0; k < 56; k++) out[56 * i + k] = o[k];
}
"""


@cache
def kernel(name: str, cuda: bool = True):
    """One of the six, compiled for this card at its first use (some seconds), or for the processor (tests)."""
    if name in WAYS:                                                    # (torch.cuda puts `extern "C"` before a source that does not begin with it: on a line of its own that changes nothing)
        source = "\n#define KERNEL {}\n#define THERE {}\n#define BACK {}\n".format(name, *WAYS[name]) + TILES
    else:
        source = {"forms_of": FORMS, "pairs_of": PAIRS, "numbers_of": NUMBERS}[name]
    return torch.cuda._compile_kernel(source, name) if cuda else cuda_on_cpu.compiled(source, name)


class Eye:
    """A view as the kernels take it, with how long its tiles' lists were at its first picture: later ones find their room, `spare` times that, without asking the card."""

    def __init__(self, view, device="cuda", spare: float = 1.5):
        from . import fcgs_render as fr

        self.W, self.H, tans = view.width, view.height, (math.tan(view.fovx * 0.5), math.tan(view.fovy * 0.5))
        self.m, self.full, self.eye = (v.contiguous().to(device) for v in fr.matrices(view, "cpu"))
        self.lens, self.room, self.spare = (self.W / (2 * tans[0]), self.H / (2 * tans[1]), *tans), 0, spare


def room(n: int, device) -> tuple:
    """What `show` writes for n Gaussians: form, rest, place, rgb, many."""
    f = torch.float32
    return tuple(torch.empty(n, *k, device=device, dtype=t) for k, t in (((4,), f), ((4,), f), ((2,), f), ((3,), f), ((), torch.int32)))


@torch.no_grad()
def lists_of(eye: Eye, tiles: tuple) -> tuple:
    """From what the Gaussians wrote (`room`) the tiles' lists as the kernels take them (the tiles in the order of their work, where each one's Gaussians begin, the Gaussians), and whether they found no room (a
    number on the card: then some Gaussians were left out)."""
    form, rest, place, rgb, many = tiles
    n, d, W, H = len(many), many.device, eye.W, eye.H
    count = -(-W // 16) * -(-H // 16)
    assert W * H < 1 << 22, (W, H)                                      # (the tiles' numbers have 16 bits)
    order = rest[:, 3].argsort(stable=True)
    ends = many[order].cumsum(0)
    if not eye.room:
        found = int(ends[-1]) if n else 0
        assert 0 <= found <= n * count, (found, n, count)               # (before so much memory is asked for)
        eye.room = int(found * eye.spare) + 4096
    tile, who = torch.full((eye.room,), 32767, dtype=torch.int16, device=d), torch.empty(eye.room, dtype=torch.int32, device=d)
    kernel("pairs_of", many.is_cuda)(grid=(max(1, -(-n // 256)), 1, 1), block=(256, 1, 1), args=[order, ends, many, form, rest, place, tile, who, n, eye.room, W, H])
    tile, by_tile = tile.sort(stable=True)
    starts = torch.searchsorted(tile, torch.arange(count + 1, dtype=torch.int16, device=d), out_int32=True)
    return (starts.diff().argsort(descending=True), starts, who[by_tile]), ends[-1:] > eye.room


@torch.no_grad()
def by_tiles(eye: Eye, tiles: tuple, want: torch.Tensor, scale: float, shown: bool = False) -> tuple:
    """From what the Gaussians wrote (`room`): their sums [n, 8] over the picture (tiles_of), the picture where asked for, `lists_of`' last word."""
    form, rest, place, rgb, many = tiles
    lists, crowded = lists_of(eye, tiles)
    assert want.is_contiguous()
    sums, picture = torch.zeros(len(many), 8, device=many.device), torch.zeros(3, eye.H, eye.W, device=many.device) if shown else want
    kernel("tiles_of", many.is_cuda)(grid=(len(lists[0]), 1, 1), block=(256, 1, 1), args=[*lists, form, place, rgb, want, sums, picture, eye.W, eye.H, float(scale), int(shown)])
    return sums, picture if shown else None, crowded


@torch.no_grad()
def there(eye: Eye, tiles: tuple) -> tuple:
    """The way there alone: (the picture [3, H, W], what `back` needs of it, `lists_of`' last word)."""
    form, rest, place, rgb, many = tiles
    lists, crowded = lists_of(eye, tiles)
    picture, light, last = torch.zeros(3, eye.H, eye.W, device=many.device), torch.ones(eye.H, eye.W, device=many.device), torch.zeros(eye.H, eye.W, dtype=torch.int32, device=many.device)
    kernel("there_of", many.is_cuda)(grid=(len(lists[0]), 1, 1), block=(256, 1, 1), args=[*lists, form, place, rgb, picture, light, last, eye.W, eye.H, 1.0, 1])
    return picture, (lists, light, last), crowded


@torch.no_grad()
def back(eye: Eye, tiles: tuple, went: tuple, by: torch.Tensor) -> torch.Tensor:
    """And the way back, as often as there are slopes `by` [3, H, W] by that picture's pixels: the Gaussians' sums [n, 8]."""
    form, rest, place, rgb, many = tiles
    lists, light, last = went
    assert by.is_contiguous() and by.dtype == torch.float32 and by.shape == (3, eye.H, eye.W), (by.dtype, by.shape)
    sums = torch.zeros(len(many), 8, device=many.device)
    kernel("back_of", many.is_cuda)(grid=(len(lists[0]), 1, 1), block=(256, 1, 1), args=[*lists, form, place, rgb, by, sums, light, last, eye.W, eye.H, 1.0, 0])
    return sums


@torch.no_grad()
def way(eye: Eye, pos: torch.Tensor, geo: torch.Tensor, colours: torch.Tensor, want: torch.Tensor, scale: float, shown: bool = False) -> tuple:
    """The Gaussians pos [n, 3], geo [n, 8] (before activation), colours [n, 48] as `eye` sees them: ([n, 56] the slopes by colours and geo of scale / 2 x the summed square of (the picture held between 0 and 1) -
    `want` [3, H, W], [n] what each weighs in the picture, the picture where asked for, `by_tiles`' last word)."""
    n, run, tiles, out = len(pos), partial(kernel, cuda=pos.is_cuda), room(len(pos), pos.device), torch.empty(len(pos), 56, device=pos.device)
    pos, geo, colours, want = (v.contiguous() for v in (pos, geo, colours, want))
    grid = dict(grid=(max(1, -(-n // 256)), 1, 1), block=(256, 1, 1))
    run("forms_of")(**grid, args=[pos, geo, colours, eye.m, eye.full, eye.eye, *tiles, n, eye.W, eye.H, *eye.lens])
    sums, picture, crowded = by_tiles(eye, tiles, want, scale, shown)
    run("numbers_of")(**grid, args=[sums, pos, geo, eye.m, eye.eye, tiles[3], tiles[4], out, n, eye.W, eye.H, *eye.lens])
    return out, sums[:, 7], picture, crowded
