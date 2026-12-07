#!/usr/bin/env bash
# Reptile meta-learning, evaluated on the TEST split.
#
# Inner loop fixed at adam / lr 1e-3 / 50 steps / head-only. That setting was
# chosen on the SKEMPI VALIDATION complexes before any test complex was
# scored, by the loss-trace comparison in results/meta_tuning.md: it is the
# only configuration where the support loss actually falls (3.18 -> 0.58)
# AND held-out ranking improves. Adapting all 35M parameters on the 6 pairs
# that k=3 provides moves the support loss barely and hurts the query.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
NGPU=$(nvidia-smi --list-gpus | wc -l)
INNER="--inner-opt adam --inner-lr 1e-3 --inner-steps 50 --inner-head-only"

CELLS=()
for target in skempi hbd2; do
  for k in 3 8; do
    for seed in 0 1 2; do CELLS+=("$target:$k:$seed"); done
  done
done
echo "cells=${#CELLS[@]} gpus=$NGPU"

for gpu in $(seq 0 $((NGPU - 1))); do
  ( i=0
    for cell in "${CELLS[@]}"; do
      if [ $((i % NGPU)) -eq "$gpu" ]; then
        IFS=: read -r target k seed <<< "$cell"
        d="$ROOT/results/meta_${target}/logs"; mkdir -p "$d"
        log="$d/k${k}_seed${seed}.log"
        echo "  gpu$gpu $target k=$k seed=$seed -> $log"
        HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu "$PY" -u "$ROOT/src/meta.py" \
          --target "$target" --labels-per-group "$k" --seed "$seed" \
          --eval-split test --meta-iters 400 $INNER > "$log" 2>&1
      fi
      i=$((i + 1))
    done ) &
done
wait
echo "meta sweep done (${#CELLS[@]} cells)"
