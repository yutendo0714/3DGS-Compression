// One text for two compilers: NVRTC for the card, g++ for the tests on the CPU. A kernel's body is a loop over blocks of threads (`ROWS_OF`: a row a block) or over threads (`ALONE`). On the CPU a
// block's threads are a loop, `EACH`, and `SYNC` is nothing: so what one phase of a block hands to the next lies in `LOCAL` arrays, never in a thread's own variables.

#ifdef CARD
#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__ void
#define LOCAL(type, name, size) __shared__ type name[size];
#define SYNC __syncthreads();
#define EACH(i, n) for (int i = threadIdx.x; i < (n); i += blockDim.x)
#define ROWS_OF(row, n) const int row = blockIdx.x; if (row < (n))
#define ALONE(i, n) const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < (n))
#else
#include <math.h>
#define FN static inline
#define KERNEL extern "C" void
#define LOCAL(type, name, size) static thread_local type name[size];
#define SYNC
#define EACH(i, n) for (int i = 0; i < (n); i++)
#define ROWS_OF(row, n) for (int row = 0; row < (n); row++)
#define ALONE(i, n) for (int i = 0; i < (n); i++)
#endif
