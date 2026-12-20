#!/bin/bash
# Train all X1 arms, 4 at a time, 1 thread each. Skips finished runs.
cd "$(dirname "$0")/.."
jobs=""
for s in 1 2; do for a in G Gs S H Hn; do jobs="$jobs $a:$s"; done; done
printf "%s\n" $jobs | xargs -P 4 -I{} bash -c 'a=${0%%:*}; s=${0##*:}; [ -f runs/x1/$a-s$s.pt ] || python3 -m ncm_chess.x1.train $a $s > logs/x1-train-$a-s$s.log 2>&1' {}
