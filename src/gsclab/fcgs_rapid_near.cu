// The kernels of gsclab.fcgs_rapid_near: the points that lie nearest to a question, and how the points lie around each of them. A thread a question (fcgs_rapid.h: for the card and, in the tests,
// for the CPU).
//
// A tree lies over points in the order of a space-filling curve, LEAF of them a leaf: node 1 is the root, 2 i and 2 i + 1 are the children of node i, the nodes from `leaves` (a power of two) on are
// the leaves; box [2 leaves, 6] holds each node's lowest and highest coordinates, name [leaves LEAF] what a point is called. Places without a point lie at infinity.
//
// A question first looks at the WINDOW points around its own place on the curve: among them k or more stand in a row whose farthest is not far, and none of the k nearest can be farther than that. Then
// it walks down the tree, the nearer child first, and keeps the best points in a heap whose top is the farthest; a node is left out if its box is farther than that. The box's distance and a point's
// are rounded in the same steps, so that no point can be nearer than its box. Of equal distances (of 32 bits) the lower name comes first: the answer does not depend on the way.

#define MOST 64                                       // the most points asked for
#define WINDOW 128                                    // points looked at first
#define RUN 8                                         // they are looked at in runs of so many
#define NEVER 3.0e38f                                 // farther than any point
#define OTHER 0x40000000u                             // from here on: the names of the second tree's points
#define DEEP 28

typedef unsigned long long Key;                       // a distance's 32 bits (they stand in the order of the distances) above a name

// Where the thread's heap lies: on the card in its block's shared memory (64 threads a block), the threads' numbers side by side.
#ifdef CARD
#define HEAP __shared__ Key heap_[MOST * 64]; Key* const heap = heap_ + threadIdx.x;
#define AT(i) heap[(i) * 64]
#else
#define HEAP Key heap[MOST];
#define AT(i) heap[i]
#endif

FN float far_of(Key x) { union { unsigned u; float f; } v; v.u = (unsigned)(x >> 32); return v.f; }
FN Key key_of(float d, unsigned name) { union { float f; unsigned u; } v; v.f = d; return ((Key)v.u << 32) | name; }

// The heap's farthest (of k) gives way to x.
FN void put(Key* heap, int k, Key x) {
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= k) break;
        Key best = AT(c);
        if (c + 1 < k) { const Key other = AT(c + 1); if (other > best) { best = other; c++; } }
        if (x >= best) break;
        AT(i) = best;
        i = c;
    }
    AT(i) = x;
}

FN float to_point(const float* p, const float* q) {
    float s = 0.0f;
    for (int a = 0; a < 3; a++) { const float g = q[a] - p[a]; s = fmaf(g, g, s); }
    return s;
}

FN float to_box(const float* box, const float* q) {
    float s = 0.0f;
    for (int a = 0; a < 3; a++) {
        const float g = fmaxf(fmaxf(box[a] - q[a], q[a] - box[3 + a]), 0.0f);
        s = fmaf(g, g, s);
    }
    return s;
}

// No less than the distance to the k-th nearest of a tree's `count` points: `place` of them stand before the question on the curve.
FN float reach(const float* points, int count, int place, const float* q, int k) {
    const int need = (k + RUN - 1) / RUN;
    float least = NEVER, most[WINDOW / RUN];
    int from = place - WINDOW / 2;
    if (from > count - WINDOW) from = count - WINDOW;
    if (from < 0) from = 0;
    if (count < k) return NEVER;
    for (int r = 0; r < WINDOW / RUN; r++) {
        float m = 0.0f;
        for (int i = 0; i < RUN; i++) m = from + r * RUN + i < count ? fmaxf(m, to_point(points + 3 * (long long)(from + r * RUN + i), q)) : NEVER;
        most[r] = m;
    }
    for (int r = 0; r + need <= WINDOW / RUN; r++) {
        float m = most[r];
        for (int i = 1; i < need; i++) m = fmaxf(m, most[r + i]);
        least = fminf(least, m);
    }
    return least;
}

FN void walk(const float* box, const float* points, const int* name, int leaves, unsigned add, const float* q, Key* heap, int k) {
    float bound[DEEP];
    int stack[DEEP], depth = 0, at = 1;
    if (!leaves) return;
    Key top = AT(0);
    float far = far_of(top);
    for (;;) {
        while (at < leaves) {                         // down to a leaf that may hold something
            const int left = 2 * at;
            const float a = to_box(box + 6 * (long long)left, q), b = to_box(box + 6 * (long long)(left + 1), q);
            const bool turn = b < a;
            const float close = turn ? b : a, other = turn ? a : b;
            if (close <= far && close < NEVER) {
                if (other <= far && other < NEVER) { stack[depth] = left + (turn ? 0 : 1); bound[depth++] = other; }
                at = left + (turn ? 1 : 0);
            } else {
                do { if (!depth) return; depth--; } while (bound[depth] > far);
                at = stack[depth];
            }
        }
        const long long from = (long long)(at - leaves) * LEAF;
        for (int i = 0; i < LEAF; i++) {
            const float s = to_point(points + 3 * (from + i), q);
            if (s <= far && s < NEVER) {
                const Key x = key_of(s, (unsigned)name[from + i] + add);
                if (x < top) { put(heap, k, x); top = AT(0); far = far_of(top); }
            }
        }
        do { if (!depth) return; depth--; } while (bound[depth] > far);
        at = stack[depth];
    }
}

// The k best points of the trees, the nearest first (their names in the keys' lower halves).
FN void ask(const float* box0, const float* points0, const int* name0, int leaves0, int count0, int place0, const float* box1, const float* points1, const int* name1, int leaves1, int count1, int place1,
            const float* q, Key* heap, int k) {
    float far = NEVER;
    if (leaves0) far = fminf(far, reach(points0, count0, place0, q, k));
    if (leaves1) far = fminf(far, reach(points1, count1, place1, q, k));
    const Key none = key_of(far, 0xffffffffu);
    for (int i = 0; i < k; i++) AT(i) = none;
    walk(box0, points0, name0, leaves0, 0u, q, heap, k);
    walk(box1, points1, name1, leaves1, OTHER, q, heap, k);
    for (int m = k - 1; m > 0; m--) {                 // the farthest to the end, one after the other
        const Key x = AT(m);
        AT(m) = AT(0);
        put(heap, m, x);
    }
}

// The candidates of the rows asked[0 .. n-1] of a part (`pos`: where its rows lie; `place0`, `place1`: how many of each tree's points stand before them on the curve), as rows of the table that holds
// the scene's earlier parts (the second tree) and then the part (from row `first` on): ids [(row - from) k ...], the nearest first.
KERNEL nearest(const float* box0, const float* points0, const int* name0, int leaves0, int count0, const float* box1, const float* points1, const int* name1, int leaves1, int count1,
               const float* pos, const int* asked, const int* place0, const int* place1, int* ids, int from, int first, int k, int n) {
    HEAP
    ALONE(j, n) {
        const long long row = asked[j];
        const float q[3] = {pos[3 * row], pos[3 * row + 1], pos[3 * row + 2]};
        ask(box0, points0, name0, leaves0, count0, place0[j], box1, points1, name1, leaves1, count1, place1[j], q, heap, k);
        for (int i = 0; i < k; i++) { const unsigned who = (unsigned)AT(i); ids[(row - from) * k + i] = who >= OTHER ? (int)(who - OTHER) : first + (int)who; }
    }
}

// The points' numbers along Hilbert's curve through the box low .. high, 20 bits an axis (Skilling 2004: the axes turned into the number's bits). Neighbours on it are neighbours in space, without the
// jumps of the plain order of the bits.
KERNEL curve(const float* pos, const double* low, const double* high, long long* code, int n) {
    ALONE(j, n) {
        unsigned x[3], t = 0;
        for (int a = 0; a < 3; a++) {
            const double c = ((double)pos[3 * (long long)j + a] - low[a]) / fmax(high[a] - low[a], 1e-300);
            x[a] = (unsigned)(fmin(fmax(c, 0.0), 1.0) * 1048575.0);
        }
        for (unsigned q = 1u << 19; q > 1; q >>= 1)
            for (int a = 0; a < 3; a++) {
                if (x[a] & q) x[0] ^= q - 1;
                else { const unsigned y = (x[0] ^ x[a]) & (q - 1); x[0] ^= y; x[a] ^= y; }
            }
        x[1] ^= x[0]; x[2] ^= x[1];
        for (unsigned q = 1u << 19; q > 1; q >>= 1) if (x[2] & q) t ^= q - 1;
        long long out = 0;
        for (int b = 19; b >= 0; b--) for (int a = 0; a < 3; a++) out = (out << 1) | (((x[a] ^ t) >> b) & 1u);
        code[j] = out;
    }
}

// The eigenvalues of a symmetric matrix (xx, xy, xz, yy, yz, zz), ascending, and the directions of the smallest and of the largest: Jacobi's rotations.
FN void eigen(const double* s, double* value, double* small, double* large) {
    double a[3][3] = {{s[0], s[1], s[2]}, {s[1], s[3], s[4]}, {s[2], s[4], s[5]}}, v[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    for (int turn = 0; turn < 24; turn++) {
        const int p = turn % 3 == 2 ? 1 : 0, q = turn % 3 == 0 ? 1 : 2, r = 3 - p - q;
        if (a[p][q] == 0.0) continue;
        const double by = (a[q][q] - a[p][p]) / (2.0 * a[p][q]), t = (by < 0.0 ? -1.0 : 1.0) / (fabs(by) + sqrt(by * by + 1.0)), c = 1.0 / sqrt(t * t + 1.0), z = t * c;
        const double move = t * a[p][q], rp = a[r][p], rq = a[r][q];
        a[p][p] -= move; a[q][q] += move;
        a[p][q] = a[q][p] = 0.0;
        a[r][p] = a[p][r] = c * rp - z * rq;
        a[r][q] = a[q][r] = z * rp + c * rq;
        for (int i = 0; i < 3; i++) { const double vp = v[i][p], vq = v[i][q]; v[i][p] = c * vp - z * vq; v[i][q] = z * vp + c * vq; }
    }
    int lo = 0, hi = 0;
    for (int i = 1; i < 3; i++) { if (a[i][i] < a[lo][lo]) lo = i; if (a[i][i] >= a[hi][hi]) hi = i; }
    if (lo == hi) lo = (hi + 1) % 3;
    value[0] = a[lo][lo]; value[1] = a[3 - lo - hi][3 - lo - hi]; value[2] = a[hi][hi];
    for (int i = 0; i < 3; i++) { small[i] = v[i][lo]; large[i] = v[i][hi]; }
}

// gsclab.fcgs_sites' numbers of the rows asked[0 .. n-1] of a part, whose tree holds all of its rows by their numbers: `own` the logarithms of the distances to the 1st, 4th and 16th neighbour, of the
// mean squared one to the first three and of the eigenvalues of the 16 neighbours' covariance; the directions of the smallest and of the largest. `floor_`: the least distance. `k`: 17, or the
// rows of a smaller part (the farthest again for those it lacks). `asked` stands in the tree's order.
KERNEL lies(const float* box, const float* points, const int* name, int leaves, int count, const float* pos, const int* asked, const double* floor_, double* own, float* normal, float* along, int from,
            int k, int n) {
    HEAP
    ALONE(j, n) {
        const long long row = asked[j];
        const double q[3] = {pos[3 * row], pos[3 * row + 1], pos[3 * row + 2]}, least = floor_[0];
        const float near[3] = {pos[3 * row], pos[3 * row + 1], pos[3 * row + 2]};
        double d[17], mean[3] = {0, 0, 0}, s[6] = {0, 0, 0, 0, 0, 0}, value[3], small[3], large[3], *const out = own + 7 * row;
        int who[17];
        ask(box, points, name, leaves, count, from + j, box, points, name, 0, 0, 0, near, heap, k);
        for (int i = 0; i < 17; i++) {
            who[i] = (int)(unsigned)AT(i < k ? i : k - 1);
            d[i] = 0.0;
            for (int a = 0; a < 3; a++) { const double g = q[a] - (double)pos[3 * (long long)who[i] + a]; d[i] = fma(g, g, d[i]); }
        }
        for (int i = 1; i < 17; i++) for (int a = 0; a < 3; a++) mean[a] += (double)pos[3 * (long long)who[i] + a] / 16.0;            // (the first is the row, or one in the same place)
        for (int i = 1; i < 17; i++) {
            double w[3];
            for (int a = 0; a < 3; a++) w[a] = (double)pos[3 * (long long)who[i] + a] - mean[a];
            s[0] += w[0] * w[0]; s[1] += w[0] * w[1]; s[2] += w[0] * w[2]; s[3] += w[1] * w[1]; s[4] += w[1] * w[2]; s[5] += w[2] * w[2];
        }
        for (int i = 0; i < 6; i++) s[i] /= 16.0;
        eigen(s, value, small, large);
        out[0] = log(fmax(sqrt(d[1]), least)); out[1] = log(fmax(sqrt(d[4]), least)); out[2] = log(fmax(sqrt(d[16]), least));
        out[3] = log(fmax((d[1] + d[2] + d[3]) / 3.0, least * least));
        for (int i = 0; i < 3; i++) { out[4 + i] = log(fmax(value[i], least * least)); normal[3 * row + i] = (float)small[i]; along[3 * row + i] = (float)large[i]; }
    }
}
