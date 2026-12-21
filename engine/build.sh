#!/bin/sh
# Build the compiled NCM Chess engine (bitboard movegen + incremental evaluator + PUCT search).
set -e
cd "$(dirname "$0")"
gcc -O3 -march=native -ffast-math -fPIC -shared -o libncm.so board.c nn.c search.c -lm
gcc -O3 -march=native -o perft perft.c board.c
