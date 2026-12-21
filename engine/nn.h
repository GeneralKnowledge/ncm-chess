/* X1 G/Gs network in C with an incremental (NNUE-style) first layer. */
#ifndef NCM_NN_H
#define NCM_NN_H
#include "board.h"

#define NFEAT 774
typedef struct {
    int width, emb, qk, stacks, hid;
    float *W1T, *b1;      /* [NFEAT][width] feature columns, [width] */
    float *W2, *b2;       /* [width][width] row = output */
    float *W3, *b3;       /* [emb][width] */
    float *Wq, *bq, *Wk, *bk; /* [64*qk][emb] */
    float *Wv1, *bv1;     /* [stacks*hid][emb] */
    float *v2, *v2b;      /* [stacks][hid][4], [stacks][4] */
} Net;

typedef struct { float a[2][1024]; } Acc; /* a[persp] where persp = side to move of the position viewed */

int net_load(Net *n, const char *path);
void acc_full(const Net *n, const Board *b, Acc *acc);
void acc_update(const Net *n, const Board *before, const Board *after, const Acc *src, Acc *dst);
/* evaluate position b (with accumulator acc); fills priors over legal moves, value (W-L), err, wdl */
void net_eval(const Net *n, const Board *b, const Acc *acc, const Move *moves, int nm, float *prior, float *value, float *err, float *wdl);
int stack_bucket(const Board *b, int persp);
#endif
#ifndef NCM_NN_BATCH
#define NCM_NN_BATCH
#define MAXB 16
/* batched evaluation: each weight row is read once for all positions (matrix-vector is memory-bound) */
void net_eval_batch(const Net *n, int nb, const Board *const *b, const Acc *const *acc, Move *const *moves, const int *nm,
                    float **prior, float *value, float *err, float (*wdl)[3]);
#endif
