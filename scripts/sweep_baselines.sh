#!/usr/bin/env bash
# LSTM / GRU baselines on the same splits, seeds and budgets as the ESM-2 runs.
# One serial queue per listed GPU, so two jobs never share a card.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
STAGE=${1:-skempi}; ENCS=${2:-"lstm gru"}; LAMS=${3:-"0"}
BUDGETS=${4:-"3 8 -1"}; SEEDS=${5:-"0 1 2"}; GPUS=${6:-"2 3"}
LOGDIR="$ROOT/results/ft_${STAGE}/logs"; mkdir -p "$LOGDIR"
CELLS=()
for seed in $SEEDS; do for k in $BUDGETS; do for lam in $LAMS; do for e in $ENCS; do
  CELLS+=("$e:$lam:$k:$seed"); done; done; done; done
NG=$(echo $GPUS | wc -w)
echo "cells=${#CELLS[@]} gpus=[$GPUS]"
g=0
for gpu in $GPUS; do
  ( i=0
    for cell in "${CELLS[@]}"; do
      if [ $((i % NG)) -eq "$g" ]; then
        IFS=: read -r e lam k seed <<< "$cell"
        log="$LOGDIR/${e}_lam${lam}_k${k}_seed${seed}.log"
        echo "  gpu$gpu $e lam=$lam k=$k seed=$seed"
        CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/src/baselines_seq.py" \
          --stage "$STAGE" --encoder "$e" --lam "$lam" \
          --labels-per-group "$k" --seed "$seed" > "$log" 2>&1
      fi
      i=$((i+1))
    done ) &
  g=$((g+1))
done
wait
echo "all ${#CELLS[@]} baseline cells done"
