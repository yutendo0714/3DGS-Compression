/* quiet_wait.c: a job that waits for a shared card sleeps instead of spinning (LD_PRELOAD; gsclab.launch compiles it and puts it in front of its jobs).

   Under WSL2 a process that waits in cudaStreamSynchronize, or in a copy to memory of the host, uses a whole core: the driver spins, and with CU_CTX_SCHED_BLOCKING_SYNC it asks the kernel without pause
   (2026-12-27: 0.99 and 0.98 cores in a loop of small kernels). With ten jobs beside each other the cores run out before the card does. Here the stream is asked whether it is done, with short sleeps in
   between, before the real call is made: the same calls in the same order and the same bits, 0.4 cores in that loop. (gsclab.launch
   also lets OpenMP's threads sleep, OMP_WAIT_POLICY=PASSIVE: that is where most of the 45 % less processor time in an evaluation of a scene comes from.)
   QUIET_WAIT_US: the longest sleep (default 200). */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdlib.h>
#include <time.h>

typedef void *stream_t;
static int (*query)(stream_t), (*sync_stream)(stream_t), (*sync_event)(void *), (*query_event)(void *), (*last_error)(void);
static int (*copy_async)(void *, const void *, size_t, int, stream_t), (*host_flags)(unsigned *, void *);
static long longest = 200000;

__attribute__((constructor)) static void ready(void) {
    const char *us = getenv("QUIET_WAIT_US");
    if (us) longest = atol(us) * 1000L;
}

static void *of(const char *name) {                                     /* the real one: the next library's, or libcudart's own once it is loaded */
    void *f = dlsym(RTLD_NEXT, name);
    if (!f) {
        void *lib = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_NOLOAD);
        if (lib) f = dlsym(lib, name);
    }
    if (!f) abort();
    return f;
}

static void rest(int turn) {                                            /* first a few asks at once, then sleeps that grow */
    if (turn < 4) return;
    long ns = 20000L * (turn - 3);
    struct timespec t = {0, ns < longest ? ns : longest};
    nanosleep(&t, NULL);
}

static void wait_stream(stream_t s) {
    if (!query) query = of("cudaStreamQuery");
    for (int turn = 0; query(s) == 600; ++turn) rest(turn);             /* cudaErrorNotReady */
}

int cudaStreamSynchronize(stream_t s) {
    if (!sync_stream) sync_stream = of("cudaStreamSynchronize");
    wait_stream(s);
    return sync_stream(s);
}

int cudaEventSynchronize(void *e) {
    if (!sync_event) { query_event = of("cudaEventQuery"); sync_event = of("cudaEventSynchronize"); }
    for (int turn = 0; query_event(e) == 600; ++turn) rest(turn);
    return sync_event(e);
}

int cudaMemcpyAsync(void *dst, const void *src, size_t n, int kind, stream_t s) {
    if (!copy_async) { copy_async = of("cudaMemcpyAsync"); host_flags = of("cudaHostGetFlags"); last_error = of("cudaGetLastError"); }
    unsigned flags;
    if (kind == 2 && host_flags(&flags, dst) != 0) {                    /* to memory that is not pinned: this call waits by itself */
        last_error();                                                   /* (the question about the flags leaves an error behind) */
        wait_stream(s);
    }
    return copy_async(dst, src, n, kind, s);
}
