// Enough of CUDA's language to run a hand-written kernel on the processor, for tests where no card is at hand (gsclab.cuda_on_cpu): one block after another, its threads as fibers that hand over where the kernel
// lets them wait for each other (__syncthreads and the functions of a warp). Nothing here is fast, and nothing is learnt about a kernel's speed.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <ucontext.h>
#include <utility>
#include <vector>

#define __device__
#define __global__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __restrict__ __restrict

using std::max;
using std::min;
struct uint2 { unsigned x, y; };
struct int2 { int x, y; };
struct float2 { float x, y; };
struct float3 { float x, y, z; };
struct float4 { float x, y, z, w; };
inline float2 make_float2(float x, float y) { return {x, y}; }
inline float3 make_float3(float x, float y, float z) { return {x, y, z}; }
inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }

namespace cpu {
struct Size { int x, y, z; };
struct Meeting { int here = 0; unsigned long turn = 0; };              // the threads of a block, or of a warp, that wait for each other
struct Warp { Meeting met; alignas(16) char slots[2][32][16]; };        // what they show each other: two sets, by turns, so that nobody writes over what another has still to read
constexpr size_t STACK = 1 << 18;
static Size grid, block, at, thread;
static std::vector<ucontext_t> fibers;
static std::vector<char> over;
static std::vector<Warp> warps;
static ucontext_t home;
static Meeting whole;
static int votes[2];
static int now;

inline void wait(Meeting& m, int size)
{
    const unsigned long mine = m.turn;
    if (++m.here == size) { m.here = 0; m.turn++; }
    else while (m.turn == mine) swapcontext(&fibers[now], &home);
}
inline int threads() { return block.x * block.y * block.z; }
inline int width() { const int first = now / 32 * 32; return threads() - first < 32 ? threads() - first : 32; }

template <class T> const T* shown(T value)                              // every lane of the warp shows a value: all of them
{
    static_assert(sizeof(T) <= 16, "");
    Warp& w = warps[now / 32];
    char(*slots)[16] = w.slots[w.met.turn & 1];
    memcpy(slots[now % 32], &value, sizeof(T));
    wait(w.met, width());
    static T out[32];                                                   // (read at once, before anyone else runs)
    for (int k = 0; k < 32; k++) memcpy(&out[k], slots[k], sizeof(T));
    return out;
}
}
#define threadIdx cpu::thread
#define blockIdx cpu::at
#define blockDim cpu::block
#define gridDim cpu::grid

inline void __syncthreads() { cpu::wait(cpu::whole, cpu::threads()); }
inline int __syncthreads_and(int yes)
{
    const int k = cpu::whole.turn & 1;
    if (!cpu::whole.here) cpu::votes[k] = 1;
    cpu::votes[k] &= yes != 0;
    cpu::wait(cpu::whole, cpu::threads());
    return cpu::votes[k];
}
template <class T> T __shfl_xor_sync(unsigned, T value, unsigned far) { const int lane = cpu::now % 32; return cpu::shown(value)[lane ^ far]; }
template <class T> T __shfl_sync(unsigned, T value, unsigned lane) { return cpu::shown(value)[lane & 31]; }
inline unsigned __ballot_sync(unsigned, int yes)
{
    const int width = cpu::width();
    const int* all = cpu::shown(yes);
    unsigned bits = 0;
    for (int k = 0; k < width; k++) bits |= (unsigned)(all[k] != 0) << k;
    return bits;
}
inline int __any_sync(unsigned m, int yes) { return __ballot_sync(m, yes) != 0; }
inline int __all_sync(unsigned m, int yes) { const int width = cpu::width(); return __ballot_sync(m, yes) == (width == 32 ? ~0u : (1u << width) - 1); }
template <class T> T atomicAdd(T* where, T by) { const T was = *where; *where = was + by; return was; }
template <class T> T atomicMax(T* where, T by) { const T was = *where; *where = was > by ? was : by; return was; }
inline int __ffs(unsigned v) { return __builtin_ffs((int)v); }
inline int __clz(unsigned v) { return v ? __builtin_clz(v) : 32; }
inline int __popc(unsigned v) { return __builtin_popcount(v); }

namespace cpu {
template <class... A, size_t... I> void call(void (*kernel)(A...), void** args, std::index_sequence<I...>) { kernel(*(typename std::decay<A>::type*)args[I]...); }
template <class... A> void call(void (*kernel)(A...), void** args) { call(kernel, args, std::index_sequence_for<A...>()); }
static void (*work)(void**);
static void** given;
static void begin() { work(given); over[now] = 1; swapcontext(&fibers[now], &home); }

static int run(void (*what)(void**), void** args, const int* sizes)     // 0, or 1 when the threads wait for each other for ever
{
    work = what; given = args;
    grid = {sizes[0], sizes[1], sizes[2]}; block = {sizes[3], sizes[4], sizes[5]};
    const int n = threads();
    fibers.resize(n); warps.resize((n + 31) / 32);
    static std::vector<char> stacks;
    stacks.resize(n * STACK);
    for (int z = 0; z < grid.z; z++) for (int y = 0; y < grid.y; y++) for (int x = 0; x < grid.x; x++) {
        at = {x, y, z};
        over.assign(n, 0);
        whole = Meeting();
        for (Warp& w : warps) w.met = Meeting();
        for (int k = 0; k < n; k++) {
            getcontext(&fibers[k]);
            fibers[k].uc_stack.ss_sp = stacks.data() + k * STACK;
            fibers[k].uc_stack.ss_size = STACK;
            fibers[k].uc_link = nullptr;
            makecontext(&fibers[k], begin, 0);
        }
        for (int left = n; left;) {
            unsigned long before = whole.turn, after;
            for (Warp& w : warps) before += w.met.turn;
            const int stood = left;
            for (int k = 0; k < n; k++) if (!over[k]) {
                now = k;
                thread = {k % block.x, k / block.x % block.y, k / block.x / block.y};
                swapcontext(&home, &fibers[k]);
                left -= over[k];
            }
            after = whole.turn;
            for (Warp& w : warps) after += w.met.turn;
            if (after == before && left == stood) return 1;
        }
    }
    return 0;
}
}
#define RUN_ON_CPU(kernel) \
    static void work_of(void** args) { cpu::call(kernel, args); } \
    extern "C" int run_on_cpu(void** args, const int* sizes) { return cpu::run(work_of, args, sizes); }
