#include "board.h"
#include <stdio.h>
#include <stdlib.h>
static long perft(const Board *b, int d) {
    Move m[MAXMOVES];
    int n = gen_legal(b, m);
    if (d == 1) return n;
    long t = 0;
    for (int i = 0; i < n; i++) { Board c = *b; make_move(&c, m[i]); t += perft(&c, d - 1); }
    return t;
}
int main(int argc, char **argv) {
    Board b;
    board_from_fen(&b, argv[1]);
    printf("%ld\n", perft(&b, atoi(argv[2])));
    return 0;
}
