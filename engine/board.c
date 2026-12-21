#include "board.h"
#include <stdio.h>
#include <string.h>
#include <ctype.h>

static U64 KN[64], KG[64], PA[2][64], RAY[8][64];
static U64 ZP[2][6][64], ZC[16], ZE[8], ZT;
static const int DX[8] = {1, -1, 0, 0, 1, 1, -1, -1};
static const int DY[8] = {0, 0, 1, -1, 1, -1, 1, -1};
/* directions 0..3 rook (E, W, N, S), 4..7 bishop (NE, SE, NW, SW) */
static const int POSDIR[8] = {1, 0, 1, 0, 1, 0, 1, 0}; /* ray goes to higher squares? */

static inline int lsb(U64 x) { return __builtin_ctzll(x); }
static inline int msb(U64 x) { return 63 - __builtin_clzll(x); }
static inline int popc(U64 x) { return __builtin_popcountll(x); }

static U64 rnd64(void) {
    static U64 s = 0x9E3779B97F4A7C15ULL;
    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
    return s;
}

void init_tables(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    for (int sq = 0; sq < 64; sq++) {
        int x = sq & 7, y = sq >> 3;
        static const int nx[8] = {1, 2, 2, 1, -1, -2, -2, -1}, ny[8] = {2, 1, -1, -2, -2, -1, 1, 2};
        for (int i = 0; i < 8; i++) {
            int a = x + nx[i], c = y + ny[i];
            if (a >= 0 && a < 8 && c >= 0 && c < 8) KN[sq] |= 1ULL << (c * 8 + a);
        }
        for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++) {
                if (!dx && !dy) continue;
                int a = x + dx, c = y + dy;
                if (a >= 0 && a < 8 && c >= 0 && c < 8) KG[sq] |= 1ULL << (c * 8 + a);
            }
        if (y < 7) {
            if (x > 0) PA[WHITE][sq] |= 1ULL << (sq + 7);
            if (x < 7) PA[WHITE][sq] |= 1ULL << (sq + 9);
        }
        if (y > 0) {
            if (x > 0) PA[BLACK][sq] |= 1ULL << (sq - 9);
            if (x < 7) PA[BLACK][sq] |= 1ULL << (sq - 7);
        }
        for (int d = 0; d < 8; d++) {
            int a = x + DX[d], c = y + DY[d];
            while (a >= 0 && a < 8 && c >= 0 && c < 8) {
                RAY[d][sq] |= 1ULL << (c * 8 + a);
                a += DX[d]; c += DY[d];
            }
        }
    }
    for (int c = 0; c < 2; c++)
        for (int p = 0; p < 6; p++)
            for (int s = 0; s < 64; s++) ZP[c][p][s] = rnd64();
    for (int i = 0; i < 16; i++) ZC[i] = rnd64();
    for (int i = 0; i < 8; i++) ZE[i] = rnd64();
    ZT = rnd64();
}

static inline U64 ray_att(int d, int sq, U64 occ) {
    U64 r = RAY[d][sq], bl = r & occ;
    if (bl) {
        int b = POSDIR[d] ? lsb(bl) : msb(bl);
        r ^= RAY[d][b];
    }
    return r;
}
/* POSDIR: E (+1) higher, W lower, N higher, S lower, NE higher, SE (x+1,y-1) lower, NW higher, SW lower */
static inline U64 rook_att(int sq, U64 occ) { return ray_att(0, sq, occ) | ray_att(1, sq, occ) | ray_att(2, sq, occ) | ray_att(3, sq, occ); }
static inline U64 bish_att(int sq, U64 occ) { return ray_att(4, sq, occ) | ray_att(5, sq, occ) | ray_att(6, sq, occ) | ray_att(7, sq, occ); }

U64 attackers_to(const Board *b, int sq, int by, U64 occ) {
    const U64 *p = b->pc[by];
    return (PA[by ^ 1][sq] & p[PAWN]) | (KN[sq] & p[KNIGHT]) | (KG[sq] & p[KING]) |
           (bish_att(sq, occ) & (p[BISHOP] | p[QUEEN])) | (rook_att(sq, occ) & (p[ROOK] | p[QUEEN]));
}

int in_check(const Board *b) {
    int k = lsb(b->pc[b->stm][KING]);
    return attackers_to(b, k, b->stm ^ 1, b->all) != 0;
}

int piece_on(const Board *b, int sq, int *color) {
    U64 m = 1ULL << sq;
    for (int c = 0; c < 2; c++)
        if (b->occ[c] & m)
            for (int p = 0; p < 6; p++)
                if (b->pc[c][p] & m) { if (color) *color = c; return p; }
    return -1;
}

static void refresh(Board *b) {
    for (int c = 0; c < 2; c++) {
        b->occ[c] = 0;
        for (int p = 0; p < 6; p++) b->occ[c] |= b->pc[c][p];
    }
    b->all = b->occ[0] | b->occ[1];
}

int board_from_fen(Board *b, const char *fen) {
    init_tables();
    memset(b, 0, sizeof(*b));
    int sq = 56;
    const char *s = fen;
    for (; *s && *s != ' '; s++) {
        if (*s == '/') { sq -= 16; continue; }
        if (isdigit((unsigned char)*s)) { sq += *s - '0'; continue; }
        const char *pcs = "pnbrqk";
        int c = isupper((unsigned char)*s) ? WHITE : BLACK;
        const char *f = strchr(pcs, tolower((unsigned char)*s));
        if (!f) return -1;
        b->pc[c][f - pcs] |= 1ULL << sq;
        sq++;
    }
    if (*s) s++;
    b->stm = (*s == 'b') ? BLACK : WHITE;
    while (*s && *s != ' ') s++;
    if (*s) s++;
    b->castle = 0;
    for (; *s && *s != ' '; s++) {
        if (*s == 'K') b->castle |= CR_WK;
        if (*s == 'Q') b->castle |= CR_WQ;
        if (*s == 'k') b->castle |= CR_BK;
        if (*s == 'q') b->castle |= CR_BQ;
    }
    if (*s) s++;
    b->ep = -1;
    if (*s && *s != '-') { b->ep = (s[0] - 'a') + 8 * (s[1] - '1'); }
    while (*s && *s != ' ') s++;
    b->half = 0; b->full = 1;
    if (*s) sscanf(s, "%d %d", &b->half, &b->full);
    refresh(b);
    /* clean castling rights as python-chess does: need king and rook on home squares */
    if (!(b->pc[WHITE][KING] & (1ULL << 4))) b->castle &= ~(CR_WK | CR_WQ);
    if (!(b->pc[WHITE][ROOK] & (1ULL << 7))) b->castle &= ~CR_WK;
    if (!(b->pc[WHITE][ROOK] & (1ULL << 0))) b->castle &= ~CR_WQ;
    if (!(b->pc[BLACK][KING] & (1ULL << 60))) b->castle &= ~(CR_BK | CR_BQ);
    if (!(b->pc[BLACK][ROOK] & (1ULL << 63))) b->castle &= ~CR_BK;
    if (!(b->pc[BLACK][ROOK] & (1ULL << 56))) b->castle &= ~CR_BQ;
    return 0;
}

static int legal_after(const Board *b, Move m) {
    Board c = *b;
    make_move(&c, m);
    int k = lsb(c.pc[b->stm][KING]);
    return attackers_to(&c, k, b->stm ^ 1, c.all) == 0;
}

static int push_moves(const Board *b, int from, U64 targets, Move *out, int n, int promo) {
    while (targets) {
        int to = lsb(targets);
        targets &= targets - 1;
        if (promo) {
            /* python-chess order: queen, rook, bishop, knight */
            for (int p = 4; p >= 1; p--) {
                Move m = from | (to << 6) | (p << 12);
                if (legal_after(b, m)) out[n++] = m;
            }
        } else {
            Move m = from | (to << 6);
            if (legal_after(b, m)) out[n++] = m;
        }
    }
    return n;
}

int gen_legal(const Board *b, Move *out) {
    int n = 0, us = b->stm, them = us ^ 1;
    U64 own = b->occ[us], opp = b->occ[them], empty = ~b->all;
    /* pawns */
    U64 P = b->pc[us][PAWN];
    U64 promoRank = us == WHITE ? 0xFF00000000000000ULL : 0xFFULL;
    while (P) {
        int s = lsb(P); P &= P - 1;
        U64 t = 0;
        int fwd = us == WHITE ? s + 8 : s - 8;
        if (fwd >= 0 && fwd < 64 && (empty >> fwd & 1)) {
            t |= 1ULL << fwd;
            int r = s >> 3;
            int dbl = us == WHITE ? s + 16 : s - 16;
            if (((us == WHITE && r == 1) || (us == BLACK && r == 6)) && (empty >> dbl & 1)) t |= 1ULL << dbl;
        }
        t |= PA[us][s] & opp;
        U64 ep = 0;
        if (b->ep >= 0 && (PA[us][s] >> b->ep & 1)) ep = 1ULL << b->ep;
        n = push_moves(b, s, t & ~promoRank, out, n, 0);
        n = push_moves(b, s, t & promoRank, out, n, 1);
        if (ep) n = push_moves(b, s, ep, out, n, 0);
    }
    U64 N = b->pc[us][KNIGHT];
    while (N) { int s = lsb(N); N &= N - 1; n = push_moves(b, s, KN[s] & ~own, out, n, 0); }
    U64 B = b->pc[us][BISHOP];
    while (B) { int s = lsb(B); B &= B - 1; n = push_moves(b, s, bish_att(s, b->all) & ~own, out, n, 0); }
    U64 R = b->pc[us][ROOK];
    while (R) { int s = lsb(R); R &= R - 1; n = push_moves(b, s, rook_att(s, b->all) & ~own, out, n, 0); }
    U64 Q = b->pc[us][QUEEN];
    while (Q) { int s = lsb(Q); Q &= Q - 1; n = push_moves(b, s, (rook_att(s, b->all) | bish_att(s, b->all)) & ~own, out, n, 0); }
    int k = lsb(b->pc[us][KING]);
    n = push_moves(b, k, KG[k] & ~own, out, n, 0);
    /* castling (standard): king e1/e8 to g/c */
    if (!attackers_to(b, k, them, b->all)) {
        int base = us == WHITE ? 0 : 56;
        int ks = us == WHITE ? CR_WK : CR_BK, qs = us == WHITE ? CR_WQ : CR_BQ;
        if ((b->castle & ks) && k == base + 4 && !(b->all & (3ULL << (base + 5))) &&
            !attackers_to(b, base + 5, them, b->all) && !attackers_to(b, base + 6, them, b->all))
            out[n++] = (base + 4) | ((base + 6) << 6);
        if ((b->castle & qs) && k == base + 4 && !(b->all & (7ULL << (base + 1))) &&
            !attackers_to(b, base + 3, them, b->all) && !attackers_to(b, base + 2, them, b->all))
            out[n++] = (base + 4) | ((base + 2) << 6);
    }
    return n;
}

void make_move(Board *b, Move m) {
    int from = MFROM(m), to = MTO(m), promo = MPROMO(m);
    int us = b->stm, them = us ^ 1, col;
    int p = piece_on(b, from, &col);
    int cap = piece_on(b, to, NULL);
    U64 fb = 1ULL << from, tb = 1ULL << to;
    int zero = (p == PAWN) || (cap >= 0);
    if (cap >= 0) b->pc[them][cap] &= ~tb;
    b->pc[us][p] &= ~fb;
    if (p == PAWN && to == b->ep) {
        int capsq = us == WHITE ? to - 8 : to + 8;
        b->pc[them][PAWN] &= ~(1ULL << capsq);
    }
    b->pc[us][promo ? promo : p] |= tb;
    if (p == KING && (to - from == 2 || from - to == 2)) {
        int base = us == WHITE ? 0 : 56;
        if (to > from) { b->pc[us][ROOK] &= ~(1ULL << (base + 7)); b->pc[us][ROOK] |= 1ULL << (base + 5); }
        else { b->pc[us][ROOK] &= ~(1ULL << base); b->pc[us][ROOK] |= 1ULL << (base + 3); }
    }
    b->ep = -1;
    if (p == PAWN && (to - from == 16 || from - to == 16)) b->ep = (from + to) / 2;
    /* castling rights */
    static const int lose[64] = {
        [0] = CR_WQ, [4] = CR_WK | CR_WQ, [7] = CR_WK, [56] = CR_BQ, [60] = CR_BK | CR_BQ, [63] = CR_BK};
    b->castle &= ~(lose[from] | lose[to]);
    b->half = zero ? 0 : b->half + 1;
    if (us == BLACK) b->full++;
    b->stm = them;
    refresh(b);
}

static int has_legal_ep(const Board *b) {
    if (b->ep < 0) return 0;
    int us = b->stm;
    U64 att = PA[us ^ 1][b->ep] & b->pc[us][PAWN];
    while (att) {
        int s = lsb(att); att &= att - 1;
        if (legal_after(b, s | (b->ep << 6))) return 1;
    }
    return 0;
}

U64 zkey(const Board *b) {
    U64 k = 0;
    for (int c = 0; c < 2; c++)
        for (int p = 0; p < 6; p++) {
            U64 x = b->pc[c][p];
            while (x) { k ^= ZP[c][p][lsb(x)]; x &= x - 1; }
        }
    k ^= ZC[b->castle];
    if (b->stm == BLACK) k ^= ZT;
    if (has_legal_ep(b)) k ^= ZE[b->ep & 7];
    return k;
}

static int side_insufficient(const Board *b, int c) {
    int o = c ^ 1;
    if (b->occ[c] & (b->pc[c][PAWN] | b->pc[c][ROOK] | b->pc[c][QUEEN])) return 0;
    if (b->pc[c][KNIGHT])
        return popc(b->occ[c]) <= 2 && !(b->occ[o] & ~b->pc[o][KING] & ~b->pc[o][QUEEN]);
    if (b->pc[c][BISHOP]) {
        U64 bishops = b->pc[0][BISHOP] | b->pc[1][BISHOP];
        const U64 DARK = 0xAA55AA55AA55AA55ULL;
        int same = !(bishops & DARK) || !(bishops & ~DARK);
        U64 pawns = b->pc[0][PAWN] | b->pc[1][PAWN], knights = b->pc[0][KNIGHT] | b->pc[1][KNIGHT];
        return same && !pawns && !knights;
    }
    return 1;
}

int insufficient(const Board *b) { return side_insufficient(b, 0) && side_insufficient(b, 1); }

void move_uci(Move m, char *out) {
    int f = MFROM(m), t = MTO(m), p = MPROMO(m);
    out[0] = 'a' + (f & 7); out[1] = '1' + (f >> 3);
    out[2] = 'a' + (t & 7); out[3] = '1' + (t >> 3);
    if (p) { out[4] = " nbrq"[p]; out[5] = 0; } else out[4] = 0;
}

int parse_uci(const Board *b, const char *s, Move *m) {
    Move moves[MAXMOVES];
    int n = gen_legal(b, moves);
    char buf[6];
    for (int i = 0; i < n; i++) {
        move_uci(moves[i], buf);
        if (!strncmp(buf, s, strlen(buf)) && (s[strlen(buf)] == 0 || s[strlen(buf)] == ' ')) { *m = moves[i]; return 0; }
    }
    return -1;
}
