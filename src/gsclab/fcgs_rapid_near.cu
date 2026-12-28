// The kernels of gsclab.fcgs_rapid_near: the points that lie nearest to a question, and how the points lie around each of them. A thread a question (fcgs_rapid.h: for the card and, in the tests,
// for the CPU).
//
// A tree lies over points in the order of a space-filling curve, LEAF of them a leaf: node 1 is the root, 2 i and 2 i + 1 are the children of node i, the nodes from `leaves` (a power of two) on are
// the leaves; box [2 leaves, 6] holds each node's lowest and highest coordinates, name [leaves LEAF] what a point is called. Places without a point lie at infinity.
//
// A question walks down to the nearer child first and keeps the k best points in a heap whose top is the farthest; a node is left out if its box is farther than that. The box's distance and a point's
// are rounded in the same steps, so that no point can be nearer than its box. Of equal distances the lower name comes first: the answer does not depend on the way.

#define MOST 64                                       // the most points asked for
#define NONE 1e300                                    // farther than any point
#define OTHER 0x40000000                              // from here on: the names of the second tree's points

FN bool before(double d, int i, double e, int j) { return d < e || (d == e && i < j); }

// The heap's farthest gives way to (x, name).
FN void put(double* d, int* who, int k, double x, int name) {
    int i = 0;
    for (;;) {
        int c = 2 * i + 1;
        if (c >= k) break;
        if (c + 1 < k && before(d[c], who[c], d[c + 1], who[c + 1])) c++;
        if (!before(x, name, d[c], who[c])) break;
        d[i] = d[c]; who[i] = who[c];
        i = c;
    }
    d[i] = x; who[i] = name;
}

FN double to_box(const float* box, const double* q) {
    double s = 0.0;
    for (int a = 0; a < 3; a++) {
        const double under = (double)box[a] - q[a], over = q[a] - (double)box[3 + a];
        double g = under > over ? under : over;
        if (g < 0.0) g = 0.0;
        s = fma(g, g, s);
    }
    return s;
}

FN void walk(const float* box, const float* points, const int* name, int leaves, int add, const double* q, double* d, int* who, int k) {
    double bound[32];
    int stack[32], depth = 0, at = 1;
    if (!leaves) return;
    for (;;) {
        bool down = false;
        if (at < leaves) {
            int near = 2 * at, far = near + 1;
            double a = to_box(box + 6 * (long long)near, q), b = to_box(box + 6 * (long long)far, q);
            if (b < a) { const double c = a; a = b; b = c; near = far; far = 2 * at; }
            if (b < NONE && b <= d[0]) { stack[depth] = far; bound[depth++] = b; }
            if (a < NONE && a <= d[0]) { at = near; down = true; }
        } else {
            const long long from = (long long)(at - leaves) * LEAF;
            for (int i = 0; i < LEAF; i++) {
                const float* const p = points + 3 * (from + i);
                double s = 0.0;
                for (int a = 0; a < 3; a++) { const double g = q[a] - (double)p[a]; s = fma(g, g, s); }
                if (s < NONE && before(s, name[from + i] + add, d[0], who[0])) put(d, who, k, s, name[from + i] + add);
            }
        }
        while (!down) {
            if (!depth) return;
            depth--;
            at = stack[depth];
            down = bound[depth] <= d[0];
        }
    }
}

// The k best points of the trees, the nearest first.
FN void ask(const float* box0, const float* points0, const int* name0, int leaves0, const float* box1, const float* points1, const int* name1, int leaves1, const double* q, double* d, int* who, int k) {
    for (int i = 0; i < k; i++) { d[i] = NONE; who[i] = 0x7fffffff; }
    walk(box0, points0, name0, leaves0, 0, q, d, who, k);
    walk(box1, points1, name1, leaves1, OTHER, q, d, who, k);
    for (int m = k - 1; m > 0; m--) {                                   // the farthest to the end, one after the other
        const double x = d[m];
        const int name = who[m];
        d[m] = d[0]; who[m] = who[0];
        put(d, who, m, x, name);
    }
}

// The candidates of the rows asked[0 .. n-1] of a part (`pos`: where its rows lie), as rows of the table that holds the scene's earlier parts (the second tree) and then the part (from row `first` on).
KERNEL nearest(const float* box0, const float* points0, const int* name0, int leaves0, const float* box1, const float* points1, const int* name1, int leaves1, const float* pos, const int* asked,
               int* ids, int from, int first, int k, int n) {
    ALONE(j, n) {
        const long long row = asked[j];
        const double q[3] = {pos[3 * row], pos[3 * row + 1], pos[3 * row + 2]};
        double d[MOST];
        int who[MOST];
        ask(box0, points0, name0, leaves0, box1, points1, name1, leaves1, q, d, who, k);
        for (int i = 0; i < k; i++) ids[(row - from) * k + i] = who[i] >= OTHER ? who[i] - OTHER : first + who[i];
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
// rows of a smaller part (the farthest again for those it lacks).
KERNEL lies(const float* box, const float* points, const int* name, int leaves, const float* pos, const int* asked, const double* floor_, double* own, float* normal, float* along, int k, int n) {
    ALONE(j, n) {
        const long long row = asked[j];
        const double q[3] = {pos[3 * row], pos[3 * row + 1], pos[3 * row + 2]}, least = floor_[0];
        double d[MOST], mean[3] = {0, 0, 0}, s[6] = {0, 0, 0, 0, 0, 0}, value[3], small[3], large[3], *const out = own + 7 * row;
        int who[MOST];
        ask(box, points, name, leaves, box, points, name, 0, q, d, who, k);
        for (int i = k; i < 17; i++) { d[i] = d[k - 1]; who[i] = who[k - 1]; }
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
