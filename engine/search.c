/* PUCT search with the same rules as ncm_chess/x1/search.py; exposed to Python through ctypes. */
#include "board.h"
#include "nn.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define CPUCT 1.5
#define BATCH 8
#define FPU_RED 0.3
#define MAXDEPTH 512
#define MAXHIST 4096

typedef struct Node {
    int nm, expanded, is_term;
    float term, value, err;
    Move *moves;
    float *P;
    double *N, *W;
    struct Node **kids;
    Acc *acc;
} Node;

typedef struct {
    char *buf;
    size_t cap, used;
} Arena;

static void *aalloc(Arena *a, size_t n) {
    n = (n + 15) & ~(size_t)15;
    if (a->used + n > a->cap) return NULL;
    void *p = a->buf + a->used;
    a->used += n;
    return p;
}

typedef struct {
    Net net;
    Arena arena;
    int incremental, batched;
    U64 hist[MAXHIST + MAXDEPTH];
} Engine;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

void *eng_new(const char *weights, int incremental) {
    init_tables();
    Engine *e = calloc(1, sizeof(Engine));
    if (net_load(&e->net, weights) != 0) { free(e); return NULL; }
    e->arena.cap = (size_t)1 << 30;
    e->arena.buf = malloc(e->arena.cap);
    e->incremental = incremental & 1;
    e->batched = (incremental >> 1) & 1;
    if ((incremental >> 2) & 1) { net_quantise(&e->net); e->batched = 0; } /* bit 2: int8 dense layers (X3) */
    return e;
}

static Node *new_node(Engine *e) {
    Node *n = aalloc(&e->arena, sizeof(Node));
    if (n) memset(n, 0, sizeof(Node));
    return n;
}

static int expand(Engine *e, Node *n, const Board *b, const Move *moves, int nm, Acc *acc) {
    n->nm = nm;
    n->moves = aalloc(&e->arena, nm * sizeof(Move));
    n->P = aalloc(&e->arena, nm * sizeof(float));
    n->N = aalloc(&e->arena, nm * sizeof(double));
    n->W = aalloc(&e->arena, nm * sizeof(double));
    n->kids = aalloc(&e->arena, nm * sizeof(Node *));
    if (!n->kids) return -1;
    memcpy(n->moves, moves, nm * sizeof(Move));
    memset(n->N, 0, nm * sizeof(double));
    memset(n->W, 0, nm * sizeof(double));
    memset(n->kids, 0, nm * sizeof(Node *));
    float wdl[3];
    net_eval(&e->net, b, acc, moves, nm, n->P, &n->value, &n->err, wdl);
    n->acc = acc;
    n->expanded = 1;
    return 0;
}

static int select_child(const Node *n) {
    double tot = 0;
    for (int i = 0; i < n->nm; i++) tot += n->N[i];
    double sq = sqrt(tot + 1), fpu = n->value - FPU_RED, best = -1e300;
    int bi = 0;
    for (int i = 0; i < n->nm; i++) {
        double q = n->N[i] > 0 ? n->W[i] / (n->N[i] > 1 ? n->N[i] : 1) : fpu;
        double s = q + CPUCT * n->P[i] * sq / (1 + n->N[i]);
        if (s > best) { best = s; bi = i; }
    }
    return bi;
}

static int argmax_d(const double *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }
static int argmax_f(const float *x, int n) { int b = 0; for (int i = 1; i < n; i++) if (x[i] > x[b]) b = i; return b; }

/* repetition: an earlier position with the same key since the last zeroing move */
static int repeated(const U64 *hist, int top, int half) {
    U64 k = hist[top];
    for (int i = top - 1; i >= 0 && i >= top - half; i--)
        if (hist[i] == k) return 1;
    return 0;
}

/* returns 1 and sets *v if terminal (value for side to move) */
static int terminal(const Board *b, const Move *moves, int nm, const U64 *hist, int top, float *v) {
    if (nm == 0) { *v = in_check(b) ? -1.0f : 0.0f; return 1; }
    if (insufficient(b) || b->half >= 100 || repeated(hist, top, b->half)) { *v = 0.0f; return 1; }
    return 0;
}

typedef struct {
    Node *leaf;
    Board board;
    Move moves[MAXMOVES];
    int nm, need;
    Node *parent;
    Board pboard;
    int path_len;
    Node *pn[MAXDEPTH];
    int pi[MAXDEPTH];
} Leaf;

/* nodes>0: playout budget; movetime>0: seconds; smart: stopper. Writes a JSON record to out. */
int eng_search(void *ep, const char *fen, const char *moves_str, int nodes, double movetime, int smart, char *out, int outlen) {
    Engine *e = ep;
    double t0 = now();
    e->arena.used = 0;
    Board b;
    if (board_from_fen(&b, fen)) return -1;
    int top = 0;
    e->hist[top] = zkey(&b);
    const char *s = moves_str;
    while (s && *s) {
        while (*s == ' ') s++;
        if (!*s) break;
        Move m;
        if (parse_uci(&b, s, &m)) return -2;
        make_move(&b, m);
        e->hist[++top] = zkey(&b);
        if (top >= MAXHIST) return -3;
        while (*s && *s != ' ') s++;
    }
    Move rm[MAXMOVES];
    int rn = gen_legal(&b, rm);
    if (rn == 0) return -4;
    Node *root = new_node(e);
    Acc *racc = aalloc(&e->arena, sizeof(Acc));
    acc_full(&e->net, &b, racc);
    expand(e, root, &b, rm, rn, racc);
    float rwdl[3], rv, rerr, *rp = malloc(rn * sizeof(float));
    net_eval(&e->net, &b, racc, rm, rn, rp, &rv, &rerr, rwdl);
    free(rp);
    long used = 1;
    int batches = 0, changes = 0, last_change = 0, prev_best = -1;
    static Leaf L[BATCH];
    while (1) {
        if (nodes > 0 && used >= nodes) break;
        if (movetime > 0 && now() - t0 >= movetime) break;
        if (e->arena.used > e->arena.cap - ((size_t)64 << 20)) break; /* memory guard */
        for (int bi = 0; bi < BATCH; bi++) {
            Leaf *lf = &L[bi];
            Board cur = b, prev = b;
            Node *n = root, *kid;
            int depth = 0;
            while (1) {
                int i = select_child(n);
                lf->pn[depth] = n; lf->pi[depth] = i; depth++;
                n->N[i] += 1; n->W[i] -= 1;
                prev = cur;
                make_move(&cur, n->moves[i]);
                e->hist[top + depth] = zkey(&cur);
                kid = n->kids[i];
                if (!kid) {
                    kid = new_node(e);
                    n->kids[i] = kid;
                    lf->nm = gen_legal(&cur, lf->moves);
                    float tv;
                    if (terminal(&cur, lf->moves, lf->nm, e->hist, top + depth, &tv)) { kid->is_term = 1; kid->term = tv; }
                    break;
                }
                if (kid->is_term || !kid->expanded) { if (!kid->is_term) lf->nm = gen_legal(&cur, lf->moves); break; }
                n = kid;
            }
            lf->leaf = kid; lf->board = cur; lf->pboard = prev; lf->parent = n; lf->path_len = depth;
            lf->need = !kid->is_term && !kid->expanded;
        }
        {
            const Board *bb[BATCH]; const Acc *aa[BATCH]; Move *mm[BATCH]; int nn[BATCH]; Leaf *who[BATCH];
            int nb = 0;
            for (int bi = 0; bi < BATCH; bi++) {
                Leaf *lf = &L[bi];
                if (!lf->need) continue;
                int dup = 0;
                for (int j = 0; j < bi; j++) if (L[j].need && L[j].leaf == lf->leaf) { dup = 1; break; }
                if (dup) continue;
                Acc *acc = aalloc(&e->arena, sizeof(Acc));
                if (!acc) break;
                if (e->incremental) acc_update(&e->net, &lf->pboard, &lf->board, lf->parent->acc, acc);
                else acc_full(&e->net, &lf->board, acc);
                lf->leaf->acc = acc;
                bb[nb] = &lf->board; aa[nb] = acc; mm[nb] = lf->moves; nn[nb] = lf->nm; who[nb] = lf; nb++;
            }
            if (nb) {
                float *pp[BATCH], vv[BATCH], ee[BATCH], ww[BATCH][3];
                for (int j = 0; j < nb; j++) {
                    Node *nd = who[j]->leaf;
                    int nm = nn[j];
                    nd->nm = nm;
                    nd->moves = aalloc(&e->arena, nm * sizeof(Move));
                    nd->P = aalloc(&e->arena, nm * sizeof(float));
                    nd->N = aalloc(&e->arena, nm * sizeof(double));
                    nd->W = aalloc(&e->arena, nm * sizeof(double));
                    nd->kids = aalloc(&e->arena, nm * sizeof(Node *));
                    memcpy(nd->moves, mm[j], nm * sizeof(Move));
                    memset(nd->N, 0, nm * sizeof(double));
                    memset(nd->W, 0, nm * sizeof(double));
                    memset(nd->kids, 0, nm * sizeof(Node *));
                    pp[j] = nd->P;
                }
                if (e->batched) net_eval_batch(&e->net, nb, bb, aa, mm, nn, pp, vv, ee, ww);
                else for (int j = 0; j < nb; j++) net_eval(&e->net, bb[j], aa[j], mm[j], nn[j], pp[j], &vv[j], &ee[j], ww[j]);
                for (int j = 0; j < nb; j++) { Node *nd = who[j]->leaf; nd->value = vv[j]; nd->err = ee[j]; nd->expanded = 1; }
                used += nb;
            }
        }
        for (int bi = 0; bi < BATCH; bi++) if (L[bi].leaf->is_term) used++;
        for (int bi = 0; bi < BATCH; bi++) {
            Leaf *lf = &L[bi];
            double v = lf->leaf->is_term ? lf->leaf->term : lf->leaf->value;
            for (int d = lf->path_len - 1; d >= 0; d--) {
                v = -v;
                lf->pn[d]->W[lf->pi[d]] += v + 1;
            }
        }
        int best = argmax_d(root->N, root->nm);
        if (prev_best >= 0 && best != prev_best) { changes++; last_change = batches; }
        prev_best = best;
        batches++;
        if (smart && nodes > 0 && root->nm > 1) {
            double a = -1, c = -1;
            for (int i = 0; i < root->nm; i++) {
                if (root->N[i] > a) { c = a; a = root->N[i]; } else if (root->N[i] > c) c = root->N[i];
            }
            if (a - c > nodes - used) break;
        }
        if (nodes <= 0 && movetime <= 0) break;
    }
    int best = argmax_d(root->N, root->nm);
    int pol = argmax_f(root->P, root->nm);
    char mv[6], pm[6];
    move_uci(root->moves[best], mv);
    move_uci(root->moves[pol], pm);
    double q = root->N[best] > 0 ? root->W[best] / root->N[best] : 0;
    int k = snprintf(out, outlen,
        "{\"move\":\"%s\",\"nodes\":%ld,\"time\":%.5f,\"root_value\":%.5f,\"root_wdl\":[%.5f,%.5f,%.5f],\"root_uncertainty\":%.5f,"
        "\"search_value\":%.5f,\"policy_choice\":\"%s\",\"best_changes\":%d,\"last_change_batch\":%d,\"batches\":%d,\"candidates\":[",
        mv, used, now() - t0, root->value, rwdl[0], rwdl[1], rwdl[2], root->err, q, pm, changes, last_change, batches);
    /* top 5 by visits */
    int order[MAXMOVES];
    for (int i = 0; i < root->nm; i++) order[i] = i;
    for (int i = 0; i < root->nm && i < 5; i++)
        for (int j = i + 1; j < root->nm; j++)
            if (root->N[order[j]] > root->N[order[i]] || (root->N[order[j]] == root->N[order[i]] && order[j] < order[i])) { int t = order[i]; order[i] = order[j]; order[j] = t; }
    for (int i = 0; i < root->nm && i < 5; i++) {
        int o = order[i];
        char c[6];
        move_uci(root->moves[o], c);
        k += snprintf(out + k, outlen - k, "%s{\"move\":\"%s\",\"prior\":%.5f,\"visits\":%d,\"q\":%.5f}", i ? "," : "", c, root->P[o], (int)root->N[o],
                      root->N[o] > 0 ? root->W[o] / root->N[o] : 0.0);
    }
    k += snprintf(out + k, outlen - k, "]}");
    return 0;
}

/* evaluate one position: priors in legal-move order of this engine (moves written as uci, space separated) */
int eng_eval(void *ep, const char *fen, float *value, float *err, float *wdl, float *prior, char *moves_out, int outlen) {
    Engine *e = ep;
    Board b;
    if (board_from_fen(&b, fen)) return -1;
    Move m[MAXMOVES];
    int n = gen_legal(&b, m);
    Acc acc;
    acc_full(&e->net, &b, &acc);
    net_eval(&e->net, &b, &acc, m, n, prior, value, err, wdl);
    int k = 0;
    for (int i = 0; i < n; i++) { char c[6]; move_uci(m[i], c); k += snprintf(moves_out + k, outlen - k, "%s%s", i ? " " : "", c); }
    return n;
}

int legal_moves(const char *fen, char *out, int outlen) {
    init_tables();
    Board b;
    if (board_from_fen(&b, fen)) return -1;
    Move m[MAXMOVES];
    int n = gen_legal(&b, m), k = 0;
    for (int i = 0; i < n; i++) { char c[6]; move_uci(m[i], c); k += snprintf(out + k, outlen - k, "%s%s", i ? " " : "", c); }
    return n;
}
