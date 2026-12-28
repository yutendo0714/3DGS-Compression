// The kernels of gsclab.fcgs_rapid_reader: the memory's reader asked channel by channel, a row of a file a block of threads (fcgs_rapid.h: for the card and, in the tests, for the CPU).
//
// The formulas are those of gsclab.fcgs_combined_reader, .fcgs_refined_reader (A, T), .fcgs_third_stage and .fcgs_block_reader for a head that reads the candidates' symbols only (V), asks the
// nearest rows without a head of the memory's own (`alone`), and has the attention, the evidence of the row's symbols, the errors decoded before, the lie of the positions and the local
// regression. What does not change from one channel to the next is worked out once a file or once a channel group; sums over the channels decoded so far grow by one term a channel.
//
// Sizes come as macros from gsclab.fcgs_rapid_reader: C live channels, F components of FM, D columns of the regression, FRONT of them in front, HID the network's width, O its numbers, KNOWN numbers
// of the errors decoded before (2 C, or 4 C with the letter A), CAP levels a table holds, LANES of the coder, BITS of its probabilities; COLOUR, THIRD, AGAIN: 1 or 0; PC_* and PS_*: where the numbers of a
// channel and of the stream begin. Without HID (FM's mixture codes the symbols, no head is asked) only `alone` and the coder's kernels are made; these need C, F, CAP, LANES and BITS.

#define K 64                                          // candidates
#define TOP 16                                        // those that stand in the mixture as copies
#define R 7                                           // ranges: the 16 by weight, the 16 nearest, the 64 nearest, four attentions
#define ASKED 4                                       // attentions
#define H 2                                           // neighbourhoods of the regression
#define KEYS 16
#define IN 28                                         // the network's inputs that change with the channel
#define N (F + TOP + 1 + ASKED + H)                   // components of the coded mixture
#define MID (4 + R)                                   // lin b, c, a; the shift of FM's means; the errors' means over the ranges
#define ONE (2 * F + 6 + 2 * (1 + ASKED) + 2 + ASKED)       // what the evidence reads of a channel's first pass
#define LOWS (D * (D + 1) / 2)
#define TRI(i) ((i) * ((i) + 1) / 2)
#define LO 8                                          // ctl: 0 rows, 1 bare, 2 the part's first row in the table, 3-5 its stages' ends, 6 the file's stage, from 8 on the channels' lowest symbols, then their levels
#define FAR 64.0f
#define FLOOR 1e-9f
#define HIDDEN -15.0f
#define ROOT2 1.41421356237f

FN float clip(float x, float a, float b) { return x < a ? a : (x > b ? b : x); }
FN float gelu(float x) { return 0.5f * x * erfcf(-x * (1.0f / ROOT2)); }
FN float logsig(float x) { return x < 0.0f ? x - log1pf(expf(x)) : -log1pf(expf(-x)); }
FN float bin_mass(float x, float m, float s) {        // the mass of N(m, s) on the bin of x, from the nearer tail
    const float t = fabsf(x - m), u = 1.0f / (s * ROOT2);
    return 0.5f * (erfcf((t - 0.5f) * u) - erfcf((t + 0.5f) * u));
}
FN unsigned bits_of(float x) { union { float f; unsigned u; } v; v.f = x; return v.u; }
FN float float_of(unsigned u) { union { float f; unsigned u; } v; v.u = u; return v.f; }
FN float as_half(float x) {                           // the nearest number of 16 bits (ties to even)
    const float a = fabsf(x);
    if (a < 6.103515625e-05f) return rintf(x * 16777216.0f) * (1.0f / 16777216.0f);
    if (a >= 65520.0f) return x < 0.0f ? -65504.0f : 65504.0f;
    unsigned u = bits_of(x);
    const unsigned rest = u & 0x1fffu;
    u &= ~0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (u & 0x2000u))) u += 0x2000u;
    return float_of(u);
}
FN float of_half(unsigned short h) {
    const unsigned sign = (unsigned)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) { const float v = (float)m * (1.0f / 16777216.0f); return sign ? -v : v; }
    return float_of(sign | ((e + 112u) << 23) | (m << 13));
}
#ifdef CARD
FN float wide_of(unsigned short h) { float x; asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h)); return x; }
FN unsigned short half_of(float x) { unsigned short h; asm("cvt.f16.f32.rn %0, %1;" : "=h"(h) : "f"(x)); return h; }
#else
FN float wide_of(unsigned short h) { return of_half(h); }
FN unsigned short half_of(float x) {
    const float v = as_half(x), a = fabsf(v);
    const unsigned u = bits_of(v);
    return (unsigned short)((u >> 16 & 0x8000u) | (a < 6.103515625e-05f ? (unsigned)(a * 16777216.0f) : ((u >> 23 & 255u) - 112u) << 10 | (u >> 13 & 1023u)));
}
#endif
FN float score_of(float p) {                          // the normal score of the probability p (Wichura 1988, AS 241, PPND7)
    const float q = p - 0.5f;
    if (fabsf(q) <= 0.425f) {
        const float r = 0.180625f - q * q;
        return q * (((59.109374720f * r + 159.29113202f) * r + 50.434271938f) * r + 3.3871327179f) / (((67.187563600f * r + 78.757757664f) * r + 17.895169469f) * r + 1.0f);
    }
    float r = sqrtf(-logf(q < 0.0f ? p : 1.0f - p)), z;
    if (r <= 5.0f) {
        r -= 1.6f;
        z = (((0.17023821103f * r + 1.3067284816f) * r + 2.7568153900f) * r + 1.4234372777f) / ((0.12021132975f * r + 0.73700164250f) * r + 1.0f);
    } else {
        r -= 5.0f;
        z = (((0.017337203997f * r + 0.42868294337f) * r + 3.0812263860f) * r + 6.6579051150f) / ((0.012258202635f * r + 0.24197894225f) * r + 1.0f);
    }
    return q < 0.0f ? -z : z;
}
FN int most(int a, int b) { return a > b ? a : b; }
FN int least(int a, int b) { return a < b ? a : b; }

// ---------------------------------------------------------------- FM's mixture by itself

// The cumulative probabilities of the levels of channel c in FM's own mixture fm [n, C, 3 F] (means, log scales, log weights, in steps), in whole numbers as `answer` writes them.
KERNEL alone(const int* ctl, const float* fm, int* table, int c, int n) {
    ROWS_OF(row, n) {
        if (row < ctl[0]) {
        LOCAL(float, m, 3 * F) LOCAL(int, tab, CAP + 1)
        EACH(j, F) {
            const float* const f = fm + ((long long)row * C + c) * 3 * F;
            m[j] = f[j]; m[F + j] = 1.0f / (expf(f[F + j]) * ROOT2); m[2 * F + j] = expf(f[2 * F + j]);
        }
        SYNC
        const int levels = ctl[LO + C + c], left = (1 << BITS) - levels;
        EACH(i, levels + 1) {
            if (i == 0) tab[i] = 0;
            else if (i == levels) tab[i] = left;
            else {
                const float edge = (float)(ctl[LO + c] + i) - 0.5f;
                float a = 0.0f;
                for (int j = 0; j < F; j++) a += m[2 * F + j] * 0.5f * erfcf((m[j] - edge) * m[F + j]);
                tab[i] = (int)floorf(clip(a, 0.0f, 1.0f) * left);
            }
        }
        SYNC
        EACH(one, 1) {
            int high = 0;
            for (int i = 0; i <= levels; i++) { high = most(high, tab[i]); table[(long long)row * (CAP + 1) + i] = high + i; }
        }
        }
    }
}

#ifdef HID
// ---------------------------------------------------------------- once a file: what the candidates show

#define CUES (16 + 8 * COLOUR)
FN void cues_of(float* x, const unsigned short* apart, const unsigned short* like, int k) {          // what the positions and the colours of a pair say, as a range's evidence weighs it
    for (int i = 0; i < 6; i++) { const float d = wide_of(apart[i * K + k]); x[i] = -0.5f * d * d; x[6 + i] = -fabsf(d); }
    for (int i = 0; i < 4; i++) x[12 + i] = wide_of(apart[(6 + i) * K + k]);
#if COLOUR
    for (int i = 0; i < 4; i++) { const float v = wide_of(like[i * K + k]); x[16 + i] = -0.5f * v; x[20 + i] = -logf(v + 0.05f); }
#endif
}
FN float told_by(const float* x, const float* on_apart, const float* on_like) {
    float s = 0.0f;
    for (int i = 0; i < 16; i++) s += on_apart[i] * x[i];
#if COLOUR
    for (int i = 0; i < 8; i++) s += on_like[i] * x[16 + i];
#endif
    return s;
}

KERNEL candidates(const int* ctl, const double* scale, const int* ids, const int* rows, const int* who, const float* pos, const float* size, const float* normal, const float* along,
                  const short* symbols, const unsigned short* tint, const float* ps, float* V, float* logd, float* logw, float* off, unsigned char* gap, unsigned short* apart, unsigned short* like,
                  float* regw, float* cols, float* stats, int n) {
    ROWS_OF(row, n) {
        LOCAL(float, d2, K) LOCAL(float, away, 3 * K) LOCAL(float, ld, K) LOCAL(float, sums, 4)
        EACH(k, K) {
            if (row < ctl[0] && !ctl[1]) {
                const long long a = who[rows[row]], b = who[ids[row * K + k]];
                const double x = ((double)pos[3 * b] - pos[3 * a]) * scale[0], y = ((double)pos[3 * b + 1] - pos[3 * a + 1]) * scale[0], z = ((double)pos[3 * b + 2] - pos[3 * a + 2]) * scale[0];
                d2[k] = (float)(x * x + y * y + z * z);
                away[3 * k] = (float)x; away[3 * k + 1] = (float)y; away[3 * k + 2] = (float)z;
            } else {
                d2[k] = 1.0f;
                away[3 * k] = away[3 * k + 1] = away[3 * k + 2] = 0.0f;
            }
        }
        SYNC
        EACH(k, K) {
            const bool none = row >= ctl[0] || ctl[1];
            const float ref = fmaxf(fmaxf(d2[0], 1e-4f * d2[K - 1]), 1e-12f), root = sqrtf(ref);
            unsigned short* const ap = apart + (long long)row * 10 * K + k;
            ld[k] = logf(fmaxf(d2[k], ref) / ref);
            logd[(long long)row * K + k] = ld[k];
            for (int i = 0; i < 3; i++) off[((long long)row * 3 + i) * K + k] = none ? 0.0f : as_half(away[3 * k + i] / root);
            if (none) {
                gap[(long long)row * K + k] = 0;
                for (int i = 0; i < 10; i++) ap[i * K] = 0;
#if COLOUR
                for (int i = 0; i < 4; i++) like[((long long)row * 4 + i) * K + k] = 0;
#endif
            } else {
                const int id = ids[row * K + k], in = id - ctl[2];
                const int apart_stages = ctl[6] - (in >= ctl[3]) - (in >= ctl[4]) - (in >= ctl[5]);
                const long long a = who[rows[row]], b = who[id];
                gap[(long long)row * K + k] = in < 0 ? 3 : (apart_stages == 0 ? 4 : apart_stages - 1);
                float nn = 0.0f, tt = 0.0f, rr = 0.0f, an = 0.0f, bn = 0.0f, d[6];
                for (int i = 0; i < 3; i++) {
                    const float w = away[3 * k + i];
                    nn += normal[3 * a + i] * normal[3 * b + i];
                    tt += along[3 * a + i] * along[3 * b + i];
                    rr += w * w;
                    an += w * normal[3 * a + i];
                    bn += w * normal[3 * b + i];
                }
                rr = fmaxf(rr, 1e-30f);
                for (int i = 0; i < 6; i++) d[i] = wide_of(ap[i * K] = half_of(clip(size[6 * a + i] - size[6 * b + i], -4.0f, 4.0f)));
                ap[6 * K] = half_of(clip(nn * nn, 0.0f, 1.0f));
                ap[7 * K] = half_of(clip(tt * tt, 0.0f, 1.0f));
                ap[8 * K] = half_of(clip(an * an / rr, 0.0f, 1.0f));
                ap[9 * K] = half_of(clip(bn * bn / rr, 0.0f, 1.0f));
#if COLOUR
                for (int i = 0, c = 0; i < 4; i++) {                    // the harmonics' degrees: 1, 3, 5 and 7 coefficients of three colours
                    const int m = 3 * (2 * i + 1);
                    float s = 0.0f;
                    for (int l = 0; l < m; l++, c++) { const float v = (of_half(tint[48 * a + c]) - of_half(tint[48 * b + c])) * ps[PS_TINT + c]; s += fminf(v * v, 36.0f); }
                    like[((long long)row * 4 + i) * K + k] = half_of(s / m);
                }
#endif
                for (int c = 0; c < C; c++) {
                    float v = (float)symbols[(long long)id * C + c];
#if COLOUR
                    float s = 0.0f;                                     // the geometry's candidates are carried to the row's spacing
                    for (int i = 0; i < 6; i++) s += d[i] * ps[PS_MOVE + c * 6 + i];
                    v += 10.0f * s;
#endif
                    V[((long long)row * C + c) * K + k] = v;
                }
            }
        }
        SYNC
        EACH(one, 1) {
            float some = 0.0f, all = 0.0f, ent = 0.0f;
            for (int k = 0; k < K; k++) { all += expf(-ld[k]); if (k == TOP - 1) some = all; }
            const float l = logf(all);
            for (int k = 0; k < K; k++) { const float f = -ld[k] - l; ent -= expf(f) * f; }
            sums[0] = logf(some); sums[1] = l;
            const bool none = row >= ctl[0] || ctl[1];
            float* const st = stats + row * 7;
            for (int i = 0; i < 7; i++) st[i] = 0.0f;
            if (!none) {
                st[0] = ent; st[1] = 1.0f / all; st[2] = logf(d2[0] + 1e-12f) / 10.0f;
                st[3 + (ctl[6] == 0 ? 3 : ctl[6] - 1)] = 1.0f;
            }
        }
        SYNC
        EACH(k, K) {
            const bool none = row >= ctl[0] || ctl[1];
            const long long at = (long long)row * K + k;
            const float r = 0.5f * (ld[k] - ld[15]), wide = expf(-0.5f * ld[15]);
            const unsigned short* const ap = apart + (long long)row * 10 * K;
            float x[CUES];
            cues_of(x, ap, like + (long long)row * 4 * K, k);
            if (k < TOP) logw[row * TOP + k] = -ld[k] - sums[0];
            for (int h = 0; h < H; h++) {
                float w = ps[PS_WEIGHT + h] - expf(r) * ps[PS_LENGTH + h] - ps[PS_POWER + h] * fmaxf(r, -2.3f) + ps[PS_GAP + 5 * h + gap[at]];
                w += told_by(x, ps + PS_APART + 16 * h, ps + PS_LIKE + 8 * h);
                regw[((long long)row * H + h) * K + k] = clip(w, -20.0f, 3.0f) - (none ? 40.0f : 0.0f);
            }
            for (int i = 0; i < 3; i++) cols[((long long)row * FRONT + i) * K + k] = clip(off[((long long)row * 3 + i) * K + k] * wide, -6.0f, 6.0f);
            for (int i = 0; i < 6; i++) cols[((long long)row * FRONT + 3 + i) * K + k] = -wide_of(ap[i * K + k]);
        }
    }
}

// ---------------------------------------------------------------- once a channel group

// FM's moments on the group's channels c0, c0 + dc, ... (`count` of them), the candidates' likeness to its prediction on all channels up to the group (`upto`), the attentions' logits before the
// row's own symbols say anything, and the part of the network's first layer that the group's channels share.
KERNEL grouped(const int* ctl, const float* ps, const float* fm, const float* query, const float* shared, float* V, const float* logd, const float* off, const unsigned char* gap,
               const unsigned short* apart, float* mu, float* lp, float* seen, float* a0, float* base, float* rowsnum, int c0, int dc, int count, int upto, int n) {
    ROWS_OF(row, n) {
        LOCAL(float, m, 16) LOCAL(float, is, 16) LOCAL(float, near, K) LOCAL(float, all, 2) LOCAL(float, asks, ASKED * 32)
        EACH(i, ASKED * 32) {                                           // (the row's query meets the second layer of the keys' network once, not once a candidate)
            const int h = i / 32, j = i % 32;
            float s = 0.0f;
            for (int l = 0; l < KEYS; l++) s += query[(long long)row * ASKED * KEYS + h * KEYS + l] * ps[PS_KEY2 + j * ASKED * KEYS + h * KEYS + l];
            asks[i] = s;
        }
        EACH(i, count) {
            const long long at = (long long)row * C + c0 + i * dc;
            const float* const f = fm + at * 3 * F;
            float a = 0.0f, b = 0.0f;
            for (int j = 0; j < F; j++) { const float p = expf(f[2 * F + j]); a += p * f[j]; b += p * 0.5f * logf(expf(2.0f * f[F + j]) + 1.0f / 12.0f); }
            mu[at] = m[i] = a; lp[at] = b; is[i] = expf(-b);
        }
        SYNC
        EACH(k, K) {
            const bool none = row >= ctl[0] || ctl[1];
            const long long at = (long long)row * K + k;
            float s = 0.0f;
            for (int i = 0; i < count; i++) {
                float* const v = V + ((long long)row * C + c0 + i * dc) * K + k;
                if (none) *v = m[i];
                const float y = (*v - m[i]) * is[i];
                s += fminf(y * y, 36.0f);
            }
            if (c0) s += seen[at];
            seen[at] = s;
            near[k] = s / upto;
        }
        SYNC
        EACH(one, 1) {
            float s = 0.0f, e = 0.0f;
            for (int k = 0; k < TOP; k++) s += near[k];
            for (int k = 0; k < K; k++) e += expf(-logd[(long long)row * K + k]);
            all[0] = rowsnum[row] = logf((s / TOP + 0.05f) / 1.05f);
            all[1] = logf(e);
        }
        SYNC
        EACH(k, K) {
            const long long at = (long long)row * K + k;
            const int g = gap[at];
            float x[21], a[ASKED];
            for (int h = 0; h < ASKED; h++) a[h] = 0.0f;
            x[0] = logd[at];
            for (int i = 0; i < 3; i++) x[1 + i] = clip(off[((long long)row * 3 + i) * K + k], -10.0f, 10.0f);
            for (int i = 0; i < 3; i++) x[4 + i] = least(g, 2) == i ? 1.0f : 0.0f;
            x[7] = fmaxf(-logd[at] - all[1], -20.0f) / 5.0f;
            x[8] = logf(near[k] + 0.05f);                               // (the same number twice in the head: its two weights stand here as one)
            x[9] = g == 3 ? 1.0f : 0.0f;
            x[10] = g == 4 ? 1.0f : 0.0f;
            for (int i = 0; i < 10; i++) x[11 + i] = wide_of(apart[((long long)row * 10 + i) * K + k]);
            for (int i = 0; i < 32; i++) {
                float s = ps[PS_KEYB + i];
                for (int j = 0; j < 21; j++) s += ps[PS_KEY1 + j * 32 + i] * x[j];
                s = gelu(s);
                for (int h = 0; h < ASKED; h++) a[h] += s * asks[h * 32 + i];
            }
            for (int h = 0; h < ASKED; h++) a0[((long long)row * ASKED + h) * K + k] = a[h] * 0.25f - ps[PS_BETA + h] * logd[at];
        }
        EACH(i, HID) base[(long long)row * HID + i] = shared[(long long)row * HID + i] + all[0] * ps[PS_ROWS + i];
    }
}

// The regression's factor grows by the columns of the turns t0 .. t1 - 1 (before the first turn: also by those in front, whose values for the row are 0 and join the evidence at once).
KERNEL regression(const float* ps, const float* V, const float* mu, const float* lp, const float* regw, const float* cols, const int* order, float* mean, float* total, float* L, float* q,
                  float* size, int t0, int t1, int n) {
    ROWS_OF(b, n * H) {
        LOCAL(float, t, K * D) LOCAL(float, a, LOWS) LOCAL(float, m, D) LOCAL(float, o, D) LOCAL(float, w, K) LOCAL(float, all, 1)
        const int row = b / H, h = b % H, first = t0 ? FRONT + t0 : 0, last = FRONT + t1;
        EACH(k, K) w[k] = expf(regw[(long long)b * K + k]);
        SYNC
        EACH(one, 1) {
            float s = 0.0f;
            for (int k = 0; k < K; k++) s += w[k];
            total[b] = all[0] = s;
        }
        SYNC
        EACH(i, last) {
            const float kappa = ps[PS_KAPPA + h], at0 = ps[PS_AT0 + h * D + i];
            const int c = i < FRONT ? 0 : order[i - FRONT];
            const float mid = i < FRONT ? 0.0f : mu[(long long)row * C + c], is = i < FRONT ? 0.0f : expf(-lp[(long long)row * C + c]);
            float s = 0.0f;
            for (int k = 0; k < K; k++) {
                const float v = i < FRONT ? cols[((long long)row * FRONT + i) * K + k] : clip(clip(V[((long long)row * C + c) * K + k] - mid, -FAR, FAR) * is, -5.0f, 5.0f);
                t[i * K + k] = v;
                s += w[k] * v;
            }
            m[i] = (s + kappa * at0) / (all[0] + kappa);
            o[i] = (at0 - m[i]) * sqrtf(kappa);
            for (int k = 0; k < K; k++) t[i * K + k] = (t[i * K + k] - m[i]) * sqrtf(w[k]);
        }
        SYNC
        EACH(e, TRI(first)) a[e] = L[(long long)b * LOWS + e];
        EACH(e, TRI(last) - TRI(first)) {                               // the pairs (i, j <= i) of the new rows
            int i = first, j = e;
            while (j > i) { j -= i + 1; i++; }
            float s = ps[PS_PSI + h * LOWS + TRI(i) + j] + o[i] * o[j];
            if (i == j) s += 1e-3f * (ps[PS_NU + h] + all[0]);
            for (int k = 0; k < K; k++) s += t[i * K + k] * t[j * K + k];
            a[TRI(i) + j] = s;
        }
        SYNC
        for (int j = 0; j < last; j++) {
            if (j >= first) {                                           // (every row has taken its own steps off its diagonal)
                EACH(one, 1) a[TRI(j) + j] = sqrtf(fmaxf(a[TRI(j) + j], 1e-6f));
                SYNC
            }
            const int from = most(j + 1, first);
            EACH(e, last - from) {
                const int i = from + e;
                float s = a[TRI(i) + j];
                for (int l = 0; l < j; l++) s -= a[TRI(i) + l] * a[TRI(j) + l];
                a[TRI(i) + j] = s /= a[TRI(j) + j];
                a[TRI(i) + i] -= s * s;
            }
            SYNC
        }
        EACH(e, TRI(last) - TRI(first)) L[(long long)b * LOWS + TRI(first) + e] = a[TRI(first) + e];
        EACH(e, last - first) mean[(long long)b * D + first + e] = m[first + e];
        if (!t0) {
            EACH(one, 1) {
                float s = 0.0f;
                for (int i = 0; i < FRONT; i++) {
                    float at = m[i];
                    for (int l = 0; l < i; l++) at += a[TRI(i) + l] * o[l];             // (o has served: the row's own steps now)
                    o[i] = -at / a[TRI(i) + i];
                    s += o[i] * o[i];
                    q[(long long)b * D + i] = o[i];
                }
                size[b] = s;
            }
        }
    }
}

// ---------------------------------------------------------------- the two passes

// What the network's first layer adds of a channel's own numbers: x [IN], `lin` (b, c, a).
FN void own_numbers(float* x, float* mid, const float* pc, const float* D7, const float* Z7, const float* l3, float mu, float lp, bool none, float avg, float var, float v0, float rows,
                    const float* own, const float* near_by) {
    const float is = expf(-lp), h = 0.5f * fmaxf(expf(lp), 0.5f);
    x[0] = fminf(lp, 6.0f);
    x[1] = none ? HIDDEN / 5.0f : 0.0f;
    x[2] = logf(h);
    x[3] = clip((avg - mu) * is, -6.0f, 6.0f);
    x[4] = clip((v0 - mu) * is, -6.0f, 6.0f);
    x[5] = clip(0.5f * logf(var + 0.05f) - lp, -6.0f, 6.0f);
    for (int r = 0; r < R; r++) { x[6 + r] = D7[r]; x[13 + r] = logf((Z7[r] + 0.05f) / 1.05f); mid[4 + r] = D7[r]; }
    for (int i = 0; i < 4; i++) { x[20 + i] = own ? own[i] : 0.0f; x[24 + i] = near_by ? near_by[i] : 0.0f; }
    for (int o = 0; o < 3; o++) {
        float s = l3[o] + pc[PC_LIN + 4 * o + 3] * rows;
        for (int r = 0; r < 3; r++) s += pc[PC_LIN + 4 * o + r] * x[13 + r];
        mid[o] = s;
    }
}

// The first pass's questions: the group's channels at once, no symbol of the row known.
KERNEL ask_first(const int* ctl, const float* pcs, const float* ps, const float* V, const float* mu, const float* lp, const float* logw, const float* a0, const float* base, const float* rowsnum,
                 float* wide, float* mid, float* h1, int c0, int dc, int count, int turn, int n) {
    ROWS_OF(row, n) {
        LOCAL(float, u, R * K) LOCAL(float, big, ASKED) LOCAL(float, e, 16 * R) LOCAL(float, z, 16 * R) LOCAL(float, sums, 32) LOCAL(float, x, 16 * IN)
        EACH(h, ASKED) {
            const float* const a = a0 + ((long long)row * ASKED + h) * K;
            float m = a[0], s = 0.0f;
            for (int k = 1; k < K; k++) m = fmaxf(m, a[k]);
            for (int k = 0; k < K; k++) s += expf(a[k] - m);
            big[h] = m + logf(s);
        }
        SYNC
        EACH(k, K) {
            u[k] = k < TOP ? expf(logw[row * TOP + k]) : 0.0f;
            u[K + k] = k < 16 ? 1.0f / 16 : 0.0f;
            u[2 * K + k] = 1.0f / 64;
            for (int h = 0; h < ASKED; h++) wide[((long long)row * ASKED + h) * K + k] = u[(3 + h) * K + k] = expf(a0[((long long)row * ASKED + h) * K + k] - big[h]);
        }
        SYNC
        EACH(job, count * R) {
            const int i = job / R, r = job % R, c = c0 + i * dc;
            const float m = mu[(long long)row * C + c], is = expf(-lp[(long long)row * C + c]);
            const float* const v = V + ((long long)row * C + c) * K;
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < (r < 2 ? 16 : K); k++) { const float y = (v[k] - m) * is; a += u[r * K + k] * clip(y, -3.0f, 3.0f); b += u[r * K + k] * fminf(y * y, 36.0f); }
            e[job] = a; z[job] = b;
        }
        EACH(i, count) {
            const float* const v = V + ((long long)row * C + c0 + i * dc) * K;
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < TOP; k++) a += u[k] * v[k];
            for (int k = 0; k < TOP; k++) b += u[k] * (v[k] - a) * (v[k] - a);
            sums[2 * i] = a; sums[2 * i + 1] = b;
        }
        SYNC
        EACH(i, count) {
            const long long at = (long long)row * C + c0 + i * dc;
            const float none[3] = {0.0f, 0.0f, 0.0f};
            float* const out = mid + ((long long)row * count + i) * MID;
            own_numbers(x + i * IN, out, pcs + (turn + i) * PC, e + i * R, z + i * R, none, mu[at], lp[at], row >= ctl[0] || ctl[1], sums[2 * i], sums[2 * i + 1], V[at * K], rowsnum[row], 0, 0);
            out[3] = 0.0f;
        }
        SYNC
        EACH(job, count * HID) {
            const int i = job / HID, l = job % HID;
            float s = base[(long long)row * HID + l] + pcs[(turn + i) * PC + PC_EMB + l];
            for (int j = 0; j < IN; j++) s += ps[PS_FIRST + j * HID + l] * x[i * IN + j];
            h1[((long long)row * count + i) * HID + l] = gelu(s);
        }
    }
}

// What a pass's answer `o` (the network's numbers and the channel's own, O of them) says of the mixture but for the candidates: 0 b, 1 log-odds of the memory, 2 the copies' width, 3 kap, 4 rho - 1,
// 5 the kernels' least variance, 6 the factor of theirs, 7 the shift of FM's means.
FN void spoken(float* g, const float* o, const float* bias, const float* mid, float lp, bool none) {
    const float h = 0.5f * fmaxf(expf(lp), 0.5f);
    float s = 0.0f;
    for (int r = 0; r < R; r++) s += (o[8 + r] + bias[8 + r] + o[8 + R + r] + bias[8 + R + r]) * mid[4 + r];
    g[0] = clip(o[0] + bias[0] + mid[0], -4.0f, 4.0f);
    g[1] = (none ? HIDDEN : 0.0f) + o[2] + bias[2] + mid[2];
    g[2] = h * expf(clip(o[1] + bias[1] + mid[1], -4.0f, 4.0f));
    g[3] = o[4] + bias[4];
    g[4] = o[3] + bias[3];
    const float d = g[2] * expf(clip(o[6] + bias[6], -6.0f, 4.0f));
    g[5] = d * d + 1e-4f;
    g[6] = expf(clip(o[7] + bias[7], -6.0f, 4.0f));
    g[7] = expf(lp) * s + mid[3];
}
FN float centre(float v, float mu, const float* g) {
    const float e = clip(v - mu, -FAR, FAR);
    return v + g[3] * clip(v - e - mu, -FAR, FAR) + g[4] * e;
}

// The first pass's answers, as the evidence of the group's symbols will read them.
KERNEL one(const int* ctl, const float* pcs, const float* V, const float* mu, const float* lp, const float* fm, const float* logw, const float* wide, const float* mid, const float* o, float* ones,
           int c0, int dc, int count, int turn, int n) {
    ROWS_OF(row, n) {
        LOCAL(float, g, 16 * 8) LOCAL(float, km, 16 * (1 + ASKED)) LOCAL(float, kv, 16 * (1 + ASKED))
        EACH(i, count) {
            const long long at = (long long)row * C + c0 + i * dc, job = (long long)row * count + i;
            spoken(g + 8 * i, o + job * (O + 2 * H), pcs + (turn + i) * PC + PC_BIAS, mid + job * MID, lp[at], row >= ctl[0] || ctl[1]);
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < TOP; k++) a += expf(logw[row * TOP + k]) * centre(V[at * K + k], mu[at], g + 8 * i);
            for (int k = 0; k < TOP; k++) { const float d = centre(V[at * K + k], mu[at], g + 8 * i) - a; b += expf(logw[row * TOP + k]) * d * d; }
            km[i * (1 + ASKED)] = a; kv[i * (1 + ASKED)] = b;
        }
        SYNC
        EACH(job, count * ASKED) {
            const int i = job / ASKED, h = job % ASKED;
            const long long at = (long long)row * C + c0 + i * dc;
            const float m = km[i * (1 + ASKED)];
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < K; k++) { const float d = centre(V[at * K + k], mu[at], g + 8 * i) - m, w = wide[((long long)row * ASKED + h) * K + k]; a += w * d; b += w * d * d; }
            km[i * (1 + ASKED) + 1 + h] = m + a; kv[i * (1 + ASKED) + 1 + h] = fmaxf(b - a * a, 0.0f);
        }
        SYNC
        EACH(i, count) {
            const long long at = (long long)row * C + c0 + i * dc;
            const float *const w = g + 8 * i, *const f = fm + at * 3 * F, *const said = o + ((long long)row * count + i) * (O + 2 * H), *const bias = pcs + (turn + i) * PC + PC_BIAS;
            float *const out = ones + ((long long)row * C + turn + i) * ONE, *const m5 = out + 2 * F + 6, *const s5 = m5 + 1 + ASKED, *const p6 = s5 + 1 + ASKED;
            const float share = 1.0f / (1.0f + expf(-w[1])), less = 1.0f / (1.0f + expf(w[1]));
            float in[2 + ASKED], top = 0.0f, all = 0.0f, mean = 0.0f, var = 0.0f;
            in[0] = 0.0f;
            for (int u = 0; u < 1 + ASKED; u++) { in[1 + u] = said[O - 1 - ASKED + u] + bias[O - 1 - ASKED + u]; top = fmaxf(top, in[1 + u]); }
            for (int u = 0; u < 2 + ASKED; u++) all += expf(in[u] - top);
            for (int u = 0; u < 2 + ASKED; u++) p6[u] = share * expf(in[u] - top) / all;
            for (int j = 0; j < F; j++) { out[j] = f[j] + w[7]; out[F + j] = expf(f[F + j] + w[0]); mean += less * expf(f[2 * F + j]) * out[j]; }
            for (int u = 0; u < 1 + ASKED; u++) { m5[u] = km[i * (1 + ASKED) + u]; s5[u] = sqrtf(w[5] + w[6] * kv[i * (1 + ASKED) + u]); mean += p6[1 + u] * m5[u]; }
            mean += p6[0] * m5[0];                                      // (the copies: together at the averaged kernel's place)
            for (int j = 0; j < F; j++) { const float d = out[j] - mean; var += less * expf(f[2 * F + j]) * (out[F + j] * out[F + j] + d * d); }
            for (int u = 0; u < 1 + ASKED; u++) { const float d = m5[u] - mean; var += p6[1 + u] * (s5[u] * s5[u] + d * d); }
            { const float d = m5[0] - mean; var += p6[0] * (w[2] * w[2] + kv[i * (1 + ASKED)] + d * d); }
            float* const rest = out + 2 * F;
            rest[0] = less; rest[1] = w[2]; rest[2] = w[3]; rest[3] = w[4]; rest[4] = mean; rest[5] = 1.0f / sqrtf(var + 1e-6f);
        }
    }
}

// The second pass's questions for the channel c of turn t, the row's symbols of the turns before known. (Here and in the two kernels below the terms of a sum are the work of all threads; a few
// add them up.)
KERNEL ask(const int* ctl, const float* pc, const float* ps, const float* V, const float* mu, const float* lp, const float* logw, const float* a0, const unsigned short* apart, const unsigned short* like,
           const float* base, const float* rowsnum, const float* Lk, const float* past, const float* acc, const float* sums, const float* mean, const float* total, const float* L,
           const float* q, const float* size, float* wide, float* mid, float* loc, float* h1, int c, int t, int n) {
    ROWS_OF(row, n) {
        if (row < ctl[0]) {
        LOCAL(float, s, R * K) LOCAL(float, y1, K) LOCAL(float, y2, K) LOCAL(float, lw, TOP) LOCAL(float, top, R) LOCAL(float, all, R) LOCAL(float, e, R) LOCAL(float, z, R)
        LOCAL(float, part, (3 + H) * K) LOCAL(float, some, 12) LOCAL(float, x, IN)
        EACH(k, K) {
            float v[R], cue[CUES];
            cues_of(cue, apart + (long long)row * 10 * K, like + (long long)row * 4 * K, k);
            for (int r = 0; r < R; r++) v[r] = told_by(cue, pc + PC_APART + 16 * r, pc + PC_LIKE + 8 * r);
            for (int b = 0; b < t; b++) { const float l = Lk[((long long)row * C + b) * K + k]; for (int r = 0; r < R; r++) v[r] += l * pc[PC_TEMPER + b * R + r]; }
            if (k < TOP) v[0] += logw[row * TOP + k];
            for (int h = 0; h < ASKED; h++) v[3 + h] += a0[((long long)row * ASKED + h) * K + k];
            for (int r = 0; r < R; r++) s[r * K + k] = v[r];
            const float y = (V[((long long)row * C + c) * K + k] - mu[(long long)row * C + c]) * expf(-lp[(long long)row * C + c]);
            y1[k] = clip(y, -3.0f, 3.0f); y2[k] = fminf(y * y, 36.0f);
            for (int u = 0; u < 3 + H; u++) part[u * K + k] = 0.0f;
        }
        SYNC
        EACH(r, R) {
            float m = s[r * K];
            for (int k = 1; k < (r < 2 ? 16 : K); k++) m = fmaxf(m, s[r * K + k]);
            top[r] = m;
        }
        EACH(i, KNOWN) {                                                // the errors decoded before: the shift of FM's means, b, a
            const float p = past[(long long)row * KNOWN + i];
            for (int u = 0; u < 3; u++) part[u * K + i % K] += pc[PC_PAST + u * KNOWN + i] * p;
        }
        EACH(j, FRONT + t) for (int h = 0; h < H; h++) part[(3 + h) * K + j % K] += L[((long long)row * H + h) * LOWS + TRI(FRONT + t) + j] * q[((long long)row * H + h) * D + j];          // the regressions' places
        SYNC
        EACH(k, K) {
            if (k < TOP) lw[k] = s[k] - top[0];
            for (int r = 0; r < R; r++) s[r * K + k] = r < 2 && k >= 16 ? 0.0f : expf(s[r * K + k] - top[r]);
        }
        SYNC
        EACH(r, R) {
            float a = 0.0f, b = 0.0f, d = 0.0f;
            for (int k = 0; k < (r < 2 ? 16 : K); k++) { const float w = s[r * K + k]; a += w; b += w * y1[k]; d += w * y2[k]; }
            all[r] = 1.0f / a; e[r] = b / a; z[r] = d / a;
        }
        EACH(u, 3 + H) {
            float a = 0.0f;
            for (int k = 0; k < K; k++) a += part[u * K + k];
            if (u < 3) some[4 + u] = a;
            else {                                                      // the regressions' place and log width
                const int h = u - 3, i = FRONT + t;
                const long long b = (long long)row * H + h;
                some[7 + h] = mean[b * D + i] + a;
                some[9 + h] = logf(L[b * LOWS + TRI(i) + i]) + 0.5f * (log1pf(size[b]) - logf(total[b] + ps[PS_NU + h] + i) + log1pf(1.0f / (total[b] + ps[PS_KAPPA + h]))) + pc[PC_WIDTH + h];
            }
        }
        SYNC
        EACH(k, K) {
            float* const out = wide + (long long)row * (ASKED * K + 2 * TOP);
            if (k < TOP) { out[ASKED * K + k] = s[k] = s[k] * all[0]; out[ASKED * K + TOP + k] = lw[k] += logf(all[0]); }
            for (int h = 0; h < ASKED; h++) out[h * K + k] = s[(3 + h) * K + k] * all[3 + h];
        }
        SYNC
        EACH(one, 1) {                                                  // the copies' mean and variance, the entropy and the largest of their weights
            const float* const v = V + ((long long)row * C + c) * K;
            float a = 0.0f, b = 0.0f, ent = 0.0f, m = 0.0f;
            for (int k = 0; k < TOP; k++) { a += s[k] * v[k]; ent -= s[k] * lw[k]; m = fmaxf(m, s[k]); }
            for (int k = 0; k < TOP; k++) b += s[k] * (v[k] - a) * (v[k] - a);
            some[0] = a; some[1] = b; some[2] = ent; some[3] = m;
        }
        SYNC
        EACH(one, 1) {
            const long long at = (long long)row * C + c;
            const float si = expf(lp[at]);
            float own[4], near_by[4], l3[3], moved = some[4];
            own[0] = clip(sums[2 * row], -12.0f, 12.0f) / 4.0f; own[1] = some[2]; own[2] = some[3]; own[3] = logf((sums[2 * row + 1] + 0.05f) / (t + 0.05f));
            for (int h = 0; h < H; h++) {
                loc[row * 2 * H + h] = some[7 + h]; loc[row * 2 * H + H + h] = some[9 + h];
                near_by[h] = clip(some[7 + h], -6.0f, 6.0f); near_by[H + h] = clip(some[9 + h], -6.0f, 3.0f);
                moved += near_by[h] * pc[PC_AT + h];
            }
            for (int o = 0; o < 3; o++) {
                float a = o == 0 ? some[5] : (o == 2 ? some[6] : 0.0f);
                for (int i = 0; i < 4; i++) a += pc[PC_OWN + 4 * o + i] * own[i];
                for (int h = 0; h < H; h++) a += pc[PC_NEAR + 4 * o + h] * logf((near_by[h] * near_by[h] + 0.05f) / 1.05f) + pc[PC_NEAR + 4 * o + H + h] * near_by[H + h];
                l3[o] = a;
            }
            own_numbers(x, mid + (long long)row * MID, pc, e, z, l3, mu[at], lp[at], ctl[1], some[0], some[1], V[at * K], rowsnum[row], own, near_by);
            mid[(long long)row * MID + 3] = si * moved;
        }
        SYNC
        EACH(l, HID) {
            float a = base[(long long)row * HID + l] + acc[(long long)row * HID + l] + pc[PC_EMB + l];
            for (int j = 0; j < IN; j++) a += ps[PS_FIRST + j * HID + l] * x[j];
            h1[(long long)row * HID + l] = gelu(a);
        }
        }
    }
}

// The coded mixture of the channel c of turn t (means, 1 / (root 2 widths), probabilities), and the cumulative probabilities of its levels in whole numbers of 2^-BITS: 0 at the first edge, the
// whole from the last level's upper edge on, every level at least one, the third stage's shift and stretch in between.
KERNEL answer(const int* ctl, const float* pc, const float* ps, const float* V, const float* mu, const float* lp, const float* fm, const float* wide, const float* mid, const float* loc,
              const float* o, const float* third, const float* acc3, float* mix, int* table, int c, int t, int n) {
    ROWS_OF(row, n) {
        if (row < ctl[0]) {
        LOCAL(float, g, 8) LOCAL(float, ce, K) LOCAL(float, km, 1 + ASKED) LOCAL(float, kv, 1 + ASKED) LOCAL(float, m, 3 * N) LOCAL(float, part, 2 * ASKED * K) LOCAL(float, deep, 2 * K)
        LOCAL(float, turn, 2) LOCAL(int, tab, CAP + 1)
        EACH(one, 1) spoken(g, o + (long long)row * (O + 2 * H), pc + PC_BIAS, mid + (long long)row * MID, lp[(long long)row * C + c], ctl[1]);
        SYNC
        EACH(k, K) ce[k] = centre(V[((long long)row * C + c) * K + k], mu[(long long)row * C + c], g);
#if THIRD
        EACH(l, K) {                                                    // the terms of the third stage's shift and stretch
            const float d = gelu(acc3[(long long)row * 64 + l] + pc[PC_DEEP + l]);
            for (int i = 0; i < 2; i++) deep[i * K + l] = ps[PS_OUT + i * 64 + l] * d;
        }
        EACH(l, 2 * C) for (int i = 0; i < 2; i++) deep[i * K + l % K] += pc[PC_THIRD + i * 2 * C + l] * third[(long long)row * 2 * C + l];
#endif
        SYNC
        EACH(one, 1) {
            const float* const w = wide + (long long)row * (ASKED * K + 2 * TOP) + ASKED * K;
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < TOP; k++) a += w[k] * ce[k];
            for (int k = 0; k < TOP; k++) b += w[k] * (ce[k] - a) * (ce[k] - a);
            km[0] = a; kv[0] = b;
        }
        SYNC
        EACH(k, K) {
            const float d = ce[k] - km[0];
            for (int h = 0; h < ASKED; h++) { const float w = wide[(long long)row * (ASKED * K + 2 * TOP) + h * K + k]; part[2 * h * K + k] = w * d; part[(2 * h + 1) * K + k] = w * d * d; }
        }
        SYNC
        EACH(h, ASKED) {
            float a = 0.0f, b = 0.0f;
            for (int k = 0; k < K; k++) { a += part[2 * h * K + k]; b += part[(2 * h + 1) * K + k]; }
            km[1 + h] = km[0] + a; kv[1 + h] = fmaxf(b - a * a, 0.0f);
        }
#if THIRD
        EACH(i, 2) {
            float a = ps[PS_OUTB + i];
            for (int l = 0; l < K; l++) a += deep[i * K + l];
            turn[i] = i ? expf(clip(a, -2.0f, 2.0f)) : clip(a, -3.0f, 3.0f);
        }
#endif
        SYNC
        EACH(one, 1) {
            const long long at = (long long)row * C + c;
            const float *const f = fm + at * 3 * F, *const said = o + (long long)row * (O + 2 * H), *const bias = pc + PC_BIAS, *const lw = wide + (long long)row * (ASKED * K + 2 * TOP) + ASKED * K + TOP;
            const float share = logsig(g[1]), less = logsig(-g[1]), si = expf(lp[at]);
            float *const s = m + N, *const p = m + 2 * N;
            float in[2 + ASKED + H], top = 0.0f, all = 0.0f;
            in[0] = 0.0f;
            for (int u = 0; u < 1 + ASKED; u++) in[1 + u] = said[O - 1 - ASKED + u] + bias[O - 1 - ASKED + u];
            for (int h = 0; h < H; h++) in[2 + ASKED + h] = said[O + H + h] + pc[PC_LOCAL + H + h];
            for (int u = 0; u < 2 + ASKED + H; u++) top = fmaxf(top, in[u]);
            for (int u = 0; u < 2 + ASKED + H; u++) all += expf(in[u] - top);
            all = top + logf(all);
            for (int j = 0; j < F; j++) { m[j] = f[j] + g[7]; s[j] = expf(f[F + j] + g[0]); p[j] = expf(less + f[2 * F + j]); }
            for (int k = 0; k < TOP; k++) { m[F + k] = ce[k]; s[F + k] = g[2]; p[F + k] = expf(share + in[0] - all + lw[k]); }
            for (int u = 0; u < 1 + ASKED; u++) { m[F + TOP + u] = km[u]; s[F + TOP + u] = sqrtf(g[5] + g[6] * kv[u]); p[F + TOP + u] = expf(share + in[1 + u] - all); }
            for (int h = 0; h < H; h++) {
                const int j = F + TOP + 1 + ASKED + h;
                m[j] = mu[at] + si * loc[row * 2 * H + h];
                s[j] = sqrtf(expf(2.0f * (lp[at] + loc[row * 2 * H + H + h] + clip(said[O + h] + pc[PC_LOCAL + h], -4.0f, 4.0f))) + 1e-4f);
                p[j] = expf(share + in[2 + ASKED + h] - all);
            }
            for (int j = 0; j < N; j++) s[j] = 1.0f / (s[j] * ROOT2);
        }
        SYNC
        EACH(j, 3 * N) mix[(long long)row * 3 * N + j] = m[j];
        const int levels = ctl[LO + C + c], left = (1 << BITS) - levels;
        EACH(i, levels + 1) {
            if (i == 0) tab[i] = 0;
            else if (i == levels) tab[i] = left;
            else {
                const float edge = (float)(ctl[LO + c] + i) - 0.5f;
                float a = 0.0f;
                for (int j = 0; j < N; j++) a += m[2 * N + j] * 0.5f * erfcf((m[j] - edge) * m[N + j]);
                a = clip(a, 0.0f, 1.0f);
#if THIRD
                a = 0.999f * 0.5f * erfcf((turn[0] - score_of(clip(a, 1e-7f, 0.9999999f))) / (turn[1] * ROOT2)) + 1e-3f * a;
#endif
                tab[i] = (int)floorf(clip(a, 0.0f, 1.0f) * left);
            }
        }
        SYNC
        EACH(one, 1) {
            int high = 0;
            for (int i = 0; i <= levels; i++) { high = most(high, tab[i]); table[(long long)row * (CAP + 1) + i] = high + i; }
        }
        }
    }
}

#endif
// ---------------------------------------------------------------- the coder (gsclab.fcgs_lanes, with BITS of precision)

// The decoder's side: the symbols of a channel, a thread a lane, one block. `stride`: from one row's table to the next (0: all rows share one, and `fix` has a single number).
KERNEL lanes(const int* ctl, const int* fix, const int* table, const unsigned* words, long long* state, int* at, float* value, int c, int stride, int most_words) {
    const int rows = ctl[0], lo = ctl[LO + c], levels = ctl[LO + C + c];
#define FIXED(row) (lo + fix[stride ? (long long)(row) * C + c : 0])
#ifdef CARD
    __shared__ int asked[LANES / 32];
    const int lane = threadIdx.x, warp = lane >> 5;
    if (levels == 1) { for (int row = lane; row < rows; row += LANES) value[row] = (float)FIXED(row); return; }
    long long x = state[lane];
    int place = at[0];
    for (int from = 0; from < rows; from += LANES) {
        const int row = from + lane;
        const bool real = row < rows;
        long long next = x;
        int s = 0;
        if (real) {
            const int* const t = table + (long long)row * stride;
            const int slot = (int)(x & ((1 << BITS) - 1));
            int above = levels;                                         // (the last level that begins at the slot or below)
            while (above - s > 1) { const int mid = (s + above) >> 1; if (t[mid] <= slot) s = mid; else above = mid; }
            next = (long long)(t[s + 1] - t[s]) * (x >> BITS) + slot - t[s];
        }
        const bool needs = real && next < (1LL << 31);
        const unsigned here = __ballot_sync(0xffffffffu, needs);
        if ((lane & 31) == 0) asked[warp] = __popc(here);
        __syncthreads();
        int before = __popc(here & ((1u << (lane & 31)) - 1)), all = 0;
        for (int w = 0; w < LANES / 32; w++) { if (w < warp) before += asked[w]; all += asked[w]; }
        __syncthreads();
        if (needs) { const int i = place + before; next = (next << 32) | words[i < most_words ? i : most_words]; }
        place += all;
        x = next;
        if (real) value[row] = (float)(s + FIXED(row));
    }
    state[lane] = x;
    if (lane == 0) at[0] = place;
#else
    if (levels == 1) { for (int row = 0; row < rows; row++) value[row] = (float)FIXED(row); return; }
    for (int row = 0; row < rows; row++) {
        const int lane = row % LANES;
        const int* const t = table + (long long)row * stride;
        long long x = state[lane];
        const int slot = (int)(x & ((1 << BITS) - 1));
        int s = 0, above = levels;
        while (above - s > 1) { const int mid = (s + above) >> 1; if (t[mid] <= slot) s = mid; else above = mid; }
        x = (long long)(t[s + 1] - t[s]) * (x >> BITS) + slot - t[s];
        if (x < (1LL << 31)) { x = (x << 32) | words[at[0] < most_words ? at[0] : most_words]; at[0]++; }
        state[lane] = x;
        value[row] = (float)(s + FIXED(row));
    }
#endif
}

// The encoder's side: where the probability of each symbol of the channel begins, and its width.
KERNEL codes(const int* ctl, const int* fix, const int* truth, const int* table, float* value, int* start, int* width, int c, int n) {
    ALONE(row, n) {
        if (row < ctl[0]) {
            const int lo = ctl[LO + c], levels = ctl[LO + C + c], x = truth[row * C + c];
            value[row] = (float)x;
            if (levels > 1) {
                const int* const t = table + (long long)row * (CAP + 1);
                const int s = x - fix[row * C + c] - lo;
                start[(long long)c * n + row] = t[s];
                width[(long long)c * n + row] = t[s + 1] - t[s];
            }
        }
    }
}

// Blocks (`blocks` of them: where each one's codes begin, how many there are) coded backwards, the last first, from the place `at` in `words` downwards. The lanes' states and the place go on from what
// the blocks behind these have left (at the file's end: 2^31, and the end of `words`).
KERNEL pack(const int* start, const int* width, const long long* from, const int* count, long long* state, unsigned* words, long long* at, int blocks) {
#ifdef CARD
    __shared__ int asked[LANES / 32];
    const int lane = threadIdx.x, warp = lane >> 5;
    unsigned long long x = (unsigned long long)state[lane];
    long long place = at[0];
    for (int b = blocks - 1; b >= 0; b--) {
        const int rows = count[b];
        for (int round = (rows - 1) / LANES; round >= 0; round--) {
            const int row = round * LANES + lane;
            const bool real = row < rows;
            const unsigned long long f = real ? width[from[b] + row] : 1, s = real ? start[from[b] + row] : 0;
            const bool full = real && x >= (f << (63 - BITS));
            const unsigned here = __ballot_sync(0xffffffffu, full);
            if ((lane & 31) == 0) asked[warp] = __popc(here);
            __syncthreads();
            int before = __popc(here & ((1u << (lane & 31)) - 1)), all = 0;
            for (int w = 0; w < LANES / 32; w++) { if (w < warp) before += asked[w]; all += asked[w]; }
            __syncthreads();
            place -= all;
            if (full) { words[place + before] = (unsigned)x; x >>= 32; }
            if (real) x = ((x / f) << BITS) + x % f + s;
        }
    }
    state[lane] = (long long)x;
    if (lane == 0) at[0] = place;
#else
    for (int b = blocks - 1; b >= 0; b--)
        for (int row = count[b] - 1; row >= 0; row--) {
            unsigned long long x = (unsigned long long)state[row % LANES];
            const unsigned long long f = width[from[b] + row], s = start[from[b] + row];
            if (x >= (f << (63 - BITS))) { words[--at[0]] = (unsigned)x; x >>= 32; }
            state[row % LANES] = (long long)(((x / f) << BITS) + x % f + s);
        }
#endif
}

#ifdef HID
// ---------------------------------------------------------------- the symbols join the evidence

KERNEL taken(const int* ctl, const float* pc, const float* ps, const float* value, const float* V, const float* mu, const float* lp, const float* fm, const float* logw, const float* ones,
             const float* mix, const float* loc, const float* L, float* Lk, float* past, float* acc, float* sums, float* q, float* size, float* third, float* acc3, float* X, int c, int t, int n) {
    ROWS_OF(row, n) {
        if (row < ctl[0]) {
        LOCAL(float, mass, K) LOCAL(float, some, 8) LOCAL(float, part, 2 * F + 1 + ASKED) LOCAL(float, below, 2 * N) LOCAL(float, above, 2 * N)
        EACH(j, 2 * F + 1 + ASKED) {                                    // the symbol's mass in FM's components as the first pass moved them, as they are, and in the averaged kernels
            const float *const f = fm + ((long long)row * C + c) * 3 * F, *const w = ones + ((long long)row * C + t) * ONE;
            float m, s, p;
            if (j < F) { m = w[j]; s = w[F + j]; p = expf(f[2 * F + j]); }
            else if (j < 2 * F) { m = f[j - F]; s = expf(f[j]); p = expf(f[F + j]); }
            else { const int u = j - 2 * F; m = w[2 * F + 6 + u]; s = w[2 * F + 6 + 1 + ASKED + u]; p = w[2 * F + 6 + 2 * (1 + ASKED) + 1 + u]; }
            part[j] = p * bin_mass(value[row], m, s);
        }
#if THIRD
        EACH(e, 2 * N) {                                                // the two edges of the symbol's bin in the mixture that coded it
            const int i = e / N, j = e % N;
            const float *const m = mix + (long long)row * 3 * N, u = (value[row] + (i ? 0.5f : -0.5f) - m[j]) * m[N + j], near = erfcf(fabsf(u)), half = 0.5f * m[2 * N + j];
            below[e] = half * (u > 0.0f ? 2.0f - near : near);
            above[e] = half * (u > 0.0f ? near : 2.0f - near);
        }
#endif
        SYNC
        EACH(one, 1) {
            float p = 0.0f, raw = 0.0f, ker = 0.0f;
            for (int j = 0; j < F; j++) { p += part[j]; raw += part[F + j]; }
            for (int u = 0; u < 1 + ASKED; u++) ker += part[2 * F + u];
            some[0] = ones[((long long)row * C + t) * ONE + 2 * F] * p; some[1] = raw; some[2] = ker;
            X[(long long)row * C + c] = value[row];
        }
#if THIRD
        EACH(i, 2) {                                                    // their normal scores
            float a = 0.0f, b = 0.0f;
            for (int j = 0; j < N; j++) { a += below[i * N + j]; b += above[i * N + j]; }
            const float z = score_of(clip(fminf(a, b), 1e-12f, 0.5f));
            some[4 + i] = clip(a < b ? z : -z, -6.5f, 6.5f);
        }
#endif
        SYNC
        EACH(k, K) {
            const long long at = (long long)row * C + c;
            const float* const w = ones + ((long long)row * C + t) * ONE + 2 * F;
            const float e = clip(V[at * K + k] - mu[at], -FAR, FAR), place = V[at * K + k] + w[2] * clip(V[at * K + k] - e - mu[at], -FAR, FAR) + w[3] * e;
            mass[k] = bin_mass(value[row], place, w[1]);
            Lk[((long long)row * C + t) * K + k] = logf(fmaxf(some[0] + (1.0f - w[0]) * mass[k], FLOOR));
        }
        SYNC
        EACH(one, 1) {
            const long long at = (long long)row * C + c;
            const float *const w = ones + ((long long)row * C + t) * ONE, z = (value[row] - mu[at]) * expf(-lp[at]), z2 = fminf(z * z, 36.0f);
            float copies = 0.0f, new_[4];
            for (int k = 0; k < TOP; k++) copies += expf(logw[row * TOP + k]) * mass[k];
            const float got = some[0] + w[2 * F + 6 + 2 * (1 + ASKED)] * copies + some[2];
            sums[2 * row] += clip(logf(fmaxf(got, FLOOR)) - logf(fmaxf(some[1], FLOOR)), -6.0f, 6.0f);
            sums[2 * row + 1] += z2;
            new_[0] = clip(z, -3.0f, 3.0f); new_[1] = logf((z2 + 0.05f) / 1.05f);
#if AGAIN
            const float a = (value[row] - w[2 * F + 4]) * w[2 * F + 5];
            new_[2] = clip(a, -3.0f, 3.0f); new_[3] = logf((fminf(a * a, 36.0f) + 0.05f) / 1.05f);
#endif
            for (int i = 0; i < KNOWN / C; i++) past[(long long)row * KNOWN + i * C + c] = mass[i] = new_[i];
            for (int h = 0; h < H; h++) {
                const long long b = (long long)row * H + h;
                const float s = (clip(z, -5.0f, 5.0f) - loc[row * 2 * H + h]) / L[b * LOWS + TRI(FRONT + t) + FRONT + t];
                q[b * D + FRONT + t] = s;
                size[b] += s * s;
            }
#if THIRD
            const float r = clip(0.5f * (some[4] + some[5]), -4.0f, 4.0f);
            third[(long long)row * 2 * C + c] = mass[4] = r;
            third[(long long)row * 2 * C + C + c] = mass[5] = r * r - 1.0f;
#endif
        }
        SYNC
        EACH(l, HID) {
            float a = 0.0f;
            for (int i = 0; i < KNOWN / C; i++) a += mass[i] * ps[PS_KNOWN + (i * C + c) * HID + l];
            acc[(long long)row * HID + l] += a;
        }
#if THIRD
        EACH(l, 64) acc3[(long long)row * 64 + l] += mass[4] * ps[PS_THIRD + c * 64 + l] + mass[5] * ps[PS_THIRD + (C + c) * 64 + l];
#endif
        }
    }
}
#endif
