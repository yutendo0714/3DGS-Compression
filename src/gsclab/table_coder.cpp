// Small tables of integers written without loss: a binary arithmetic coder whose probabilities are mixed from what the numbers coded before in the same places show (see table_coder.py). Whole numbers only, so
// that every machine computes the same probabilities.
#include <cstdint>
#include <cstdlib>
#include <vector>

typedef uint8_t U8;
typedef uint16_t U16;
typedef uint32_t U32;
typedef uint64_t U64;

// ---------------------------------------------------------------- probabilities in 12 bits and their logits (8 bits behind the point)

static int squash(int d) {
    static const int t[33] = {1, 2, 3, 6, 10, 16, 27, 45, 73, 120, 194, 310, 488, 747, 1101, 1546, 2047, 2549, 2994, 3348, 3607, 3785, 3901, 3975, 4022, 4050, 4068, 4079, 4085, 4089, 4092, 4093, 4094};
    if (d > 2047) return 4095;
    if (d < -2047) return 0;
    const int w = d & 127, k = (d >> 7) + 16;
    return (t[k] * (128 - w) + t[k + 1] * w + 64) >> 7;
}

struct Stretch {
    int t[4096];
    Stretch() {
        int at = 0;
        for (int d = -2047; d <= 2047; d++) {
            const int p = squash(d);
            for (int k = at; k <= p; k++) t[k] = d;
            at = p + 1;
        }
        for (int k = at; k < 4096; k++) t[k] = 2047;
    }
    int operator()(int p) const { return t[p]; }
};
static const Stretch stretch;

// ---------------------------------------------------------------- the coder

struct Coder {
    U32 low = 0, high = 0xffffffffu, code = 0;
    U8 *out;                                    // writing: where to, reading: where from
    const U8 *end;
    bool writing, full = false;
    Coder(U8 *b, long size, bool w) : out(b), end(b + size), writing(w) {
        if (!w) for (int k = 0; k < 4; k++) code = code << 8 | get();
    }
    U32 get() { return out < end ? *out++ : 0; }
    void put(U32 v) { if (out < end) *out++ = (U8)v; else full = true; }
    int bit(int b, U32 p16) {                   // p16: the chance of a 1 in 65,536ths, 1 .. 65,535
        const U32 mid = low + (U32)(((U64)(high - low) * p16) >> 16);
        if (!writing) b = code <= mid;
        if (b) high = mid; else low = mid + 1;
        while (((low ^ high) & 0xff000000u) == 0) {
            if (writing) put(high >> 24); else code = code << 8 | get();
            low <<= 8;
            high = high << 8 | 255;
        }
        return b;
    }
    void close() {                              // (as few bytes as name a number between low and high; what is missing is read as 0)
        for (int k = 1; k <= 4; k++) {
            const U32 rest = k == 4 ? 0 : 0xffffffffu >> (8 * k), up = (U32)(((U64)low + rest) & ~(U64)rest);
            if (up >= low && up <= high) {
                for (int j = 0; j < k; j++) put(up >> (24 - 8 * j));
                return;
            }
        }
    }
};

// ---------------------------------------------------------------- what is known at a place

struct Slot { U16 p = 32768, n = 0; };

struct Mixed {                                  // one binary question: a probability from each of N views of the place, mixed by weights of its own
    enum { N = 8 };
    std::vector<Slot> slots[N];
    std::vector<int> weights;
    int input[N], gap[24];
    Slot *here[N];
    int *w = nullptr, chance = 2048;
    void size(int k, size_t n) { slots[k].resize(n); }
    void sets(int n) { weights.assign((size_t)n * N, 65536 * 2 / 5); }
    int ask(const U32 *place, int set) {
        w = &weights[(size_t)set * N];
        int64_t sum = 0;
        for (int k = 0; k < N; k++) {
            here[k] = &slots[k][place[k]];
            const int n = here[k]->n;
            input[k] = stretch(here[k]->p >> 4) * n / (n + 1);              // (a place not seen yet says nothing)
            sum += (int64_t)w[k] * input[k];
        }
        int d = (int)(sum >> 16);
        d = d > 2047 ? 2047 : d < -2047 ? -2047 : d;
        chance = squash(d);
        const int p16 = chance * 16 + 8;
        return p16 < 32 ? 32 : p16 > 65504 ? 65504 : p16;
    }
    void learn(int b, int slow) {
        const int err = ((b << 12) - chance) * 6;
        for (int k = 0; k < N; k++) {
            w[k] += (input[k] * err + 0x200) >> 10;
            Slot &s = *here[k];
            const int target = b ? 65535 : 0;
            s.p = (U16)(s.p + (target - (int)s.p) * 2 / (2 * s.n + 3));
            if (s.n < slow) s.n++;
        }
    }
};

static int level(int v) {                       // a sum of sizes in sixteen steps
    static const int up[15] = {0, 1, 2, 3, 4, 6, 8, 11, 15, 21, 30, 43, 62, 90, 140};
    int k = 0;
    while (k < 15 && v > up[k]) k++;
    return k;
}

// The table [cells][paths][axes][columns]; group[column]: the coefficient that it belongs to (its colours stand side by side), kind[column]: its degree. Returns the bytes written (-1: no room), or 0.
static long run(int32_t *q, int cells, int paths, int axes, int columns, const int32_t *group, const int32_t *kind, U8 *bytes, long size, bool writing) {
    enum { UNARY = 18, KINDS = 8 };
    Coder c(bytes, size, writing);
    Mixed more, sign;                           // is it more than m (m = 0 .. UNARY - 1); is it negative
    more.size(0, 16 * 16 * UNARY);
    more.size(1, 16 * 16 * UNARY);
    more.size(2, 16 * 16 * UNARY);
    more.size(3, 16 * KINDS * UNARY);
    more.size(4, (size_t)columns * paths * UNARY);
    more.size(5, (size_t)axes * paths * UNARY);
    more.size(6, 16 * 16 * UNARY);
    more.size(7, UNARY);
    more.sets(UNARY * KINDS);
    sign.size(0, 9);
    sign.size(1, 9);
    sign.size(2, 9);
    sign.size(3, (size_t)columns * paths);
    sign.size(4, 27);
    sign.size(5, 1);
    sign.size(6, 1);
    sign.size(7, 1);
    sign.sets(1);
    std::vector<int> column((size_t)paths * columns, 0);                     // (what a column's sizes have been of late, 16ths)
    const long row = columns, path = row * axes, cell = path * paths;
    std::vector<int> before((size_t)cell, 0);                                 // (the same of the earlier cells' numbers in this place, 16ths)
    for (int e = 0; e < cells; e++) for (int p = 0; p < paths; p++) for (int f = 0; f < axes; f++) {
        int along = 0;                                                       // (the sizes of the row's numbers so far, 16ths, the last ones the most)
        for (int k = 0; k < columns; k++) {
            const long at = e * cell + p * path + f * row + k;
            const int32_t *v = q + at;
            auto a = [&](bool there, long back) { return there ? abs((int)v[-back]) : 0; };
            auto s = [&](bool there, long back) { return there ? (v[-back] > 0) - (v[-back] < 0) + 1 : 1; };
            const int near = 2 * a(k > 0, 1) + a(k > 1, 2) + a(k > 2, 3);
            const int over = 2 * a(f > 0, row) + a(f > 1, 2 * row) + a(f > 2, 3 * row);
            const int past = before[at - e * cell], tall = column[(size_t)p * columns + k];
            const int twin = (k > 0 && group[k - 1] == group[k] ? 1 + (a(true, 1) > 0) + (a(true, 1) > 2) : 0) * 4 + (k > 1 && group[k - 2] == group[k] ? 1 + (a(true, 2) > 0) + (a(true, 2) > 2) : 0);
            const int kd = kind[k] < KINDS ? kind[k] : KINDS - 1;
            const int all = level((near + over) * 2 + (tall + along) / 8 + (e ? past / 4 : 0));
            const U32 place[Mixed::N] = {(U32)(level(near * 2) * 16 + level(over * 2)), (U32)(level(over * 2) * 16 + level(tall / 2)), (U32)(level(along / 2) * 16 + level(e ? past / 2 : tall / 2)), (U32)(all * KINDS + kd),
                                         (U32)(p * columns + k), (U32)(p * axes + f), (U32)(level(tall / 2) * 16 + twin), 0};
            const int size_ = writing ? abs((int)*v) : 0;
            int m = 0;
            for (; m < UNARY; m++) {
                U32 there[Mixed::N];
                for (int j = 0; j < Mixed::N; j++) there[j] = place[j] * UNARY + m;
                const int b = c.bit(size_ > m, more.ask(there, m * KINDS + kd));
                more.learn(b, m ? 60 : 120);
                if (!b) break;
            }
            if (m == UNARY) {                                                // (what is more is written plainly: how many binary places, then these)
                U32 left = (U32)(size_ - UNARY) + 1;
                int places = 0;
                while (writing && left >> (places + 1)) places++;
                int n = 0;
                while (c.bit(n < places, 32768)) n++;
                U32 got = 1;
                for (int j = n - 1; j >= 0; j--) got = got << 1 | (U32)c.bit(left >> j & 1, 32768);
                m = (int)(UNARY + got - 1);
            }
            int negative = 0;
            if (m) {
                const int s1 = k > 0 && group[k - 1] == group[k] ? s(true, 1) : 1, s2 = k > 1 && group[k - 2] == group[k] ? s(true, 2) : 1, s3 = s(e > 0, cell), s4 = s(e > 1, 2 * cell), s5 = s(p > 0, path);
                const U32 there[Mixed::N] = {(U32)(s1 * 3 + s2), (U32)(s3 * 3 + s4), (U32)(s1 * 3 + s3), (U32)(p * columns + k), (U32)(s1 * 9 + s2 * 3 + s5), 0, 0, 0};
                negative = c.bit(*v < 0, sign.ask(there, 0));
                sign.learn(negative, 250);
            }
            if (!writing) q[at] = negative ? -m : m;
            const int big = (m > 255 ? 255 : m) * 16;
            column[(size_t)p * columns + k] += (big - column[(size_t)p * columns + k]) / 4;
            before[at - e * cell] += e ? (big - before[at - e * cell]) / 3 : big;
            along += (big - along) / 6;
        }
    }
    if (!writing) return 0;
    c.close();
    return c.full ? -1 : (long)(c.out - bytes);
}

extern "C" long table_write(const int32_t *q, int cells, int paths, int axes, int columns, const int32_t *group, const int32_t *kind, U8 *bytes, long size) {
    return run(const_cast<int32_t *>(q), cells, paths, axes, columns, group, kind, bytes, size, true);
}

extern "C" long table_read(int32_t *q, int cells, int paths, int axes, int columns, const int32_t *group, const int32_t *kind, const U8 *bytes, long size) {
    return run(q, cells, paths, axes, columns, group, kind, const_cast<U8 *>(bytes), size, false);
}
