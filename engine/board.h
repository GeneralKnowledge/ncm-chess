/* NCM Chess engine: board representation and legal move generation (standard chess). */
#ifndef NCM_BOARD_H
#define NCM_BOARD_H
#include <stdint.h>

typedef uint64_t U64;
enum { WHITE = 0, BLACK = 1 };
enum { PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING };
enum { CR_WK = 1, CR_WQ = 2, CR_BK = 4, CR_BQ = 8 };

typedef struct {
    U64 pc[2][6];
    U64 occ[2];
    U64 all;
    int stm, castle, ep, half, full;
} Board;

/* move: from | to<<6 | promo<<12 (promo: 0 none, 1 N, 2 B, 3 R, 4 Q) */
typedef uint16_t Move;
#define MFROM(m) ((m) & 63)
#define MTO(m) (((m) >> 6) & 63)
#define MPROMO(m) ((m) >> 12)
#define MAXMOVES 256

void init_tables(void);
int board_from_fen(Board *b, const char *fen);
int piece_on(const Board *b, int sq, int *color);
int gen_legal(const Board *b, Move *out);
void make_move(Board *b, Move m);
int in_check(const Board *b);
U64 attackers_to(const Board *b, int sq, int by, U64 occ);
U64 zkey(const Board *b);
int insufficient(const Board *b);
int parse_uci(const Board *b, const char *s, Move *m);
void move_uci(Move m, char *out);
#endif
