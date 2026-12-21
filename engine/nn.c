#include "nn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *rd(FILE *f, size_t n) {
    float *p = aligned_alloc(64, ((n * 4 + 63) / 64) * 64);
    if (fread(p, 4, n, f) != n) { free(p); return NULL; }
    return p;
}

int net_load(Net *n, const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int hdr[6];
    if (fread(hdr, 4, 6, f) != 6) return -2;
    n->width = hdr[0]; n->emb = hdr[1]; n->qk = hdr[2]; n->stacks = hdr[3]; n->hid = hdr[4]; n->w2 = hdr[5];
    if (n->width > 1024 || n->w2 > 1024 || n->emb > 512 || n->qk > 16 || n->hid > 256) return -3;
    int W = n->width, E = n->emb, W2 = n->w2;
    n->W1T = rd(f, (size_t)NFEAT * W); n->b1 = rd(f, W);
    n->W2 = rd(f, (size_t)W2 * W); n->b2 = rd(f, W2);
    n->W3 = rd(f, (size_t)E * W2); n->b3 = rd(f, E);
    n->Wq = rd(f, (size_t)64 * n->qk * E); n->bq = rd(f, 64 * n->qk);
    n->Wk = rd(f, (size_t)64 * n->qk * E); n->bk = rd(f, 64 * n->qk);
    n->Wv1 = rd(f, (size_t)n->stacks * n->hid * E); n->bv1 = rd(f, n->stacks * n->hid);
    n->v2 = rd(f, (size_t)n->stacks * n->hid * 4); n->v2b = rd(f, n->stacks * 4);
    fclose(f);
    return n->v2b ? 0 : -4;
}

/* feature index of a piece from perspective persp (persp = colour to move in that view) */
static inline int feat(int persp, int color, int piece, int sq) {
    int own = color == persp;
    int s = persp == WHITE ? sq : (sq ^ 56);
    return ((own ? 0 : 6) + piece) * 64 + s;
}

static inline void addcol(float *a, const float *col, int W) { for (int i = 0; i < W; i++) a[i] += col[i]; }
static inline void subcol(float *a, const float *col, int W) { for (int i = 0; i < W; i++) a[i] -= col[i]; }

void acc_full(const Net *n, const Board *b, Acc *acc) {
    int W = n->width;
    for (int p = 0; p < 2; p++) {
        memcpy(acc->a[p], n->b1, W * 4);
        for (int c = 0; c < 2; c++)
            for (int pc = 0; pc < 6; pc++) {
                U64 x = b->pc[c][pc];
                while (x) { int s = __builtin_ctzll(x); x &= x - 1; addcol(acc->a[p], n->W1T + (size_t)feat(p, c, pc, s) * W, W); }
            }
    }
}

void acc_update(const Net *n, const Board *before, const Board *after, const Acc *src, Acc *dst) {
    int W = n->width;
    *dst = *src;
    for (int c = 0; c < 2; c++)
        for (int pc = 0; pc < 6; pc++) {
            U64 rem = before->pc[c][pc] & ~after->pc[c][pc], add = after->pc[c][pc] & ~before->pc[c][pc];
            while (rem) { int s = __builtin_ctzll(rem); rem &= rem - 1; for (int p = 0; p < 2; p++) subcol(dst->a[p], n->W1T + (size_t)feat(p, c, pc, s) * W, W); }
            while (add) { int s = __builtin_ctzll(add); add &= add - 1; for (int p = 0; p < 2; p++) addcol(dst->a[p], n->W1T + (size_t)feat(p, c, pc, s) * W, W); }
        }
}

static int nonpawn(const Board *b) {
    static const int v[6] = {0, 3, 3, 5, 9, 0};
    int m = 0;
    for (int c = 0; c < 2; c++)
        for (int p = 1; p < 5; p++) m += v[p] * __builtin_popcountll(b->pc[c][p]);
    return m;
}

int stack_bucket(const Board *b, int persp) {
    (void)persp; /* material and wings are colour-symmetric; mirroring keeps files */
    int m = nonpawn(b);
    int mc = m <= 13 ? 0 : m <= 30 ? 1 : m <= 50 ? 2 : 3;
    U64 p = b->pc[0][PAWN] | b->pc[1][PAWN];
    U64 left = 0x0707070707070707ULL, right = 0xE0E0E0E0E0E0E0E0ULL;
    return mc * 2 + ((p & left) && (p & right));
}

static inline float dot(const float *a, const float *b, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

/* ---------- X3 int8 path ---------- */
#include <immintrin.h>
static void qlin_build(QLin *q, const float *W, int rows, int cols) {
    q->rows = rows; q->cols = cols; q->stride = (cols + 63) / 64 * 64;
    q->w = aligned_alloc(64, (size_t)rows * q->stride);
    q->scale = malloc(rows * sizeof(float));
    for (int r = 0; r < rows; r++) {
        const float *row = W + (size_t)r * cols;
        float m = 0;
        for (int c = 0; c < cols; c++) m = fmaxf(m, fabsf(row[c]));
        float sc = m > 0 ? m / 127.0f : 1.0f;
        q->scale[r] = sc;
        int8_t *o = q->w + (size_t)r * q->stride;
        for (int c = 0; c < q->stride; c++) o[c] = c < cols ? (int8_t)lrintf(row[c] / sc) : 0;
    }
}

void net_quantise(Net *n) {
    qlin_build(&n->qW2, n->W2, n->w2, n->width);
    qlin_build(&n->qW3, n->W3, n->emb, n->w2);
    qlin_build(&n->qWq, n->Wq, 64 * n->qk, n->emb);
    qlin_build(&n->qWk, n->Wk, 64 * n->qk, n->emb);
    qlin_build(&n->qWv1, n->Wv1, n->stacks * n->hid, n->emb);
    n->q8 = 1;
}

/* non-negative activations -> uint8 with one scale per vector; padded with zeros to stride */
static float qact(const float *x, int n, int stride, uint8_t *out) {
    float m = 0;
    for (int i = 0; i < n; i++) m = fmaxf(m, x[i]);
    if (m <= 0) { memset(out, 0, stride); return 0; }
    float inv = 255.0f / m;
    for (int i = 0; i < n; i++) out[i] = (uint8_t)lrintf(x[i] * inv);
    memset(out + n, 0, stride - n);
    return m / 255.0f;
}

static inline int32_t dot_u8s8(const uint8_t *a, const int8_t *w, int stride) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    __m512i acc = _mm512_setzero_si512();
    for (int i = 0; i < stride; i += 64)
        acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512((const void *)(a + i)), _mm512_loadu_si512((const void *)(w + i)));
    return _mm512_reduce_add_epi32(acc);
#else
    int32_t s = 0;
    for (int i = 0; i < stride; i++) s += (int32_t)a[i] * w[i];
    return s;
#endif
}

static inline float qrow(const QLin *q, int r, const uint8_t *a, float sa) {
    return q->scale[r] * sa * (float)dot_u8s8(a, q->w + (size_t)r * q->stride, q->stride);
}

void net_eval(const Net *n, const Board *b, const Acc *acc, const Move *moves, int nm, float *prior, float *value, float *err, float *wdl) {
    int W = n->width, E = n->emb, QK = n->qk, persp = b->stm;
    float h1[1024], h2[1024], e[512];
    memcpy(h1, acc->a[persp], W * 4);
    /* flag features: ep, castling (own K, own Q, opp K, opp Q in the side-to-move view), fifty */
    int flags[6], nf = 0;
    if (b->ep >= 0) flags[nf++] = 768;
    int ownK = persp == WHITE ? CR_WK : CR_BK, ownQ = persp == WHITE ? CR_WQ : CR_BQ;
    int oppK = persp == WHITE ? CR_BK : CR_WK, oppQ = persp == WHITE ? CR_BQ : CR_WQ;
    if (b->castle & ownK) flags[nf++] = 769;
    if (b->castle & ownQ) flags[nf++] = 770;
    if (b->castle & oppK) flags[nf++] = 771;
    if (b->castle & oppQ) flags[nf++] = 772;
    if (b->half >= 50) flags[nf++] = 773;
    for (int i = 0; i < nf; i++) addcol(h1, n->W1T + (size_t)flags[i] * W, W);
    for (int i = 0; i < W; i++) h1[i] = h1[i] > 0 ? h1[i] : 0;
    _Alignas(64) uint8_t qe[512];
    float se = 0;
    if (n->q8) {
        _Alignas(64) uint8_t qa[1024];
        float sa = qact(h1, W, n->qW2.stride, qa);
        for (int o = 0; o < n->w2; o++) { float s = n->b2[o] + qrow(&n->qW2, o, qa, sa); h2[o] = s > 0 ? s : 0; }
        sa = qact(h2, n->w2, n->qW3.stride, qa);
        for (int o = 0; o < E; o++) { float s = n->b3[o] + qrow(&n->qW3, o, qa, sa); e[o] = s > 0 ? s : 0; }
        se = qact(e, E, n->qWq.stride, qe);
    } else {
    for (int o = 0; o < n->w2; o++) { float s = n->b2[o] + dot(n->W2 + (size_t)o * W, h1, W); h2[o] = s > 0 ? s : 0; }
    for (int o = 0; o < E; o++) { float s = n->b3[o] + dot(n->W3 + (size_t)o * n->w2, h2, n->w2); e[o] = s > 0 ? s : 0; }
    }
    /* policy: only the q rows (from squares) and k rows (to squares) the legal moves need */
    float q[64][16], k[64][16];
    char hq[64] = {0}, hk[64] = {0};
    float lg[MAXMOVES], mx = -1e30f;
    for (int i = 0; i < nm; i++) {
        int f = MFROM(moves[i]), t = MTO(moves[i]);
        if (persp == BLACK) { f ^= 56; t ^= 56; }
        if (!hq[f]) { hq[f] = 1; for (int j = 0; j < QK; j++) q[f][j] = n->bq[f * QK + j] + (n->q8 ? qrow(&n->qWq, f * QK + j, qe, se) : dot(n->Wq + (size_t)(f * QK + j) * E, e, E)); }
        if (!hk[t]) { hk[t] = 1; for (int j = 0; j < QK; j++) k[t][j] = n->bk[t * QK + j] + (n->q8 ? qrow(&n->qWk, t * QK + j, qe, se) : dot(n->Wk + (size_t)(t * QK + j) * E, e, E)); }
        float l = 0;
        for (int j = 0; j < QK; j++) l += q[f][j] * k[t][j];
        int pr = MPROMO(moves[i]);
        if (pr && pr != QUEEN) l -= 3.0f;
        lg[i] = l;
        if (l > mx) mx = l;
    }
    float sum = 0;
    for (int i = 0; i < nm; i++) { prior[i] = expf(lg[i] - mx); sum += prior[i]; }
    for (int i = 0; i < nm; i++) prior[i] /= sum;
    int st = n->stacks > 1 ? stack_bucket(b, persp) : 0;
    float hv[256];
    for (int o = 0; o < n->hid; o++) {
        int r = st * n->hid + o;
        float s = n->bv1[r] + (n->q8 ? qrow(&n->qWv1, r, qe, se) : dot(n->Wv1 + (size_t)r * E, e, E));
        hv[o] = s > 0 ? s : 0;
    }
    float out[4];
    for (int j = 0; j < 4; j++) {
        float s = n->v2b[st * 4 + j];
        for (int o = 0; o < n->hid; o++) s += hv[o] * n->v2[((size_t)st * n->hid + o) * 4 + j];
        out[j] = s;
    }
    float m3 = fmaxf(out[0], fmaxf(out[1], out[2]));
    float z = 0;
    for (int j = 0; j < 3; j++) { wdl[j] = expf(out[j] - m3); z += wdl[j]; }
    for (int j = 0; j < 3; j++) wdl[j] /= z;
    *value = wdl[2] - wdl[0];
    *err = 1.0f / (1.0f + expf(-out[3]));
}

void net_eval_batch(const Net *n, int nb, const Board *const *bs, const Acc *const *accs, Move *const *moves, const int *nm,
                    float **prior, float *value, float *err, float (*wdl)[3]) {
    int W = n->width, E = n->emb, QK = n->qk;
    static float h1[MAXB][1024], h2[MAXB][1024], e[MAXB][512];
    for (int s = 0; s < nb; s++) {
        const Board *b = bs[s];
        int persp = b->stm;
        memcpy(h1[s], accs[s]->a[persp], W * 4);
        int flags[6], nf = 0;
        if (b->ep >= 0) flags[nf++] = 768;
        int ownK = persp == WHITE ? CR_WK : CR_BK, ownQ = persp == WHITE ? CR_WQ : CR_BQ;
        int oppK = persp == WHITE ? CR_BK : CR_WK, oppQ = persp == WHITE ? CR_BQ : CR_WQ;
        if (b->castle & ownK) flags[nf++] = 769;
        if (b->castle & ownQ) flags[nf++] = 770;
        if (b->castle & oppK) flags[nf++] = 771;
        if (b->castle & oppQ) flags[nf++] = 772;
        if (b->half >= 50) flags[nf++] = 773;
        for (int i = 0; i < nf; i++) addcol(h1[s], n->W1T + (size_t)flags[i] * W, W);
        for (int i = 0; i < W; i++) h1[s][i] = h1[s][i] > 0 ? h1[s][i] : 0;
    }
    for (int o = 0; o < n->w2; o++) {
        const float *row = n->W2 + (size_t)o * W;
        for (int s = 0; s < nb; s++) { float v = n->b2[o] + dot(row, h1[s], W); h2[s][o] = v > 0 ? v : 0; }
    }
    for (int o = 0; o < E; o++) {
        const float *row = n->W3 + (size_t)o * n->w2;
        for (int s = 0; s < nb; s++) { float v = n->b3[o] + dot(row, h2[s], n->w2); e[s][o] = v > 0 ? v : 0; }
    }
    /* q/k rows needed by any position in the batch, computed for those positions */
    static float q[MAXB][64][16], k[MAXB][64][16];
    U64 needq[MAXB] = {0}, needk[MAXB] = {0}, uq = 0, uk = 0;
    for (int s = 0; s < nb; s++) {
        int persp = bs[s]->stm;
        for (int i = 0; i < nm[s]; i++) {
            int f = MFROM(moves[s][i]), t = MTO(moves[s][i]);
            if (persp == BLACK) { f ^= 56; t ^= 56; }
            needq[s] |= 1ULL << f; needk[s] |= 1ULL << t;
        }
        uq |= needq[s]; uk |= needk[s];
    }
    while (uq) {
        int f = __builtin_ctzll(uq); uq &= uq - 1;
        for (int j = 0; j < QK; j++) {
            const float *row = n->Wq + (size_t)(f * QK + j) * E;
            for (int s = 0; s < nb; s++) if (needq[s] >> f & 1) q[s][f][j] = n->bq[f * QK + j] + dot(row, e[s], E);
        }
    }
    while (uk) {
        int t = __builtin_ctzll(uk); uk &= uk - 1;
        for (int j = 0; j < QK; j++) {
            const float *row = n->Wk + (size_t)(t * QK + j) * E;
            for (int s = 0; s < nb; s++) if (needk[s] >> t & 1) k[s][t][j] = n->bk[t * QK + j] + dot(row, e[s], E);
        }
    }
    for (int s = 0; s < nb; s++) {
        int persp = bs[s]->stm;
        float lg[MAXMOVES], mx = -1e30f;
        for (int i = 0; i < nm[s]; i++) {
            int f = MFROM(moves[s][i]), t = MTO(moves[s][i]);
            if (persp == BLACK) { f ^= 56; t ^= 56; }
            float l = 0;
            for (int j = 0; j < QK; j++) l += q[s][f][j] * k[s][t][j];
            int pr = MPROMO(moves[s][i]);
            if (pr && pr != QUEEN) l -= 3.0f;
            lg[i] = l;
            if (l > mx) mx = l;
        }
        float sum = 0;
        for (int i = 0; i < nm[s]; i++) { prior[s][i] = expf(lg[i] - mx); sum += prior[s][i]; }
        for (int i = 0; i < nm[s]; i++) prior[s][i] /= sum;
        int st = n->stacks > 1 ? stack_bucket(bs[s], persp) : 0;
        float hv[256], out[4];
        for (int o = 0; o < n->hid; o++) {
            int r = st * n->hid + o;
            float v = n->bv1[r] + dot(n->Wv1 + (size_t)r * E, e[s], E);
            hv[o] = v > 0 ? v : 0;
        }
        for (int j = 0; j < 4; j++) {
            float v = n->v2b[st * 4 + j];
            for (int o = 0; o < n->hid; o++) v += hv[o] * n->v2[((size_t)st * n->hid + o) * 4 + j];
            out[j] = v;
        }
        float m3 = fmaxf(out[0], fmaxf(out[1], out[2])), z = 0;
        for (int j = 0; j < 3; j++) { wdl[s][j] = expf(out[j] - m3); z += wdl[s][j]; }
        for (int j = 0; j < 3; j++) wdl[s][j] /= z;
        value[s] = wdl[s][2] - wdl[s][0];
        err[s] = 1.0f / (1.0f + expf(-out[3]));
    }
}
