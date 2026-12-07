#!/usr/bin/env bash
# Head-only MAML on SKEMPI, TEST split. Inner loop fixed from the validation
# grid in results/maml_skempi/val_grid (seed 0, k=3): exact second-order,
# 5 SGD steps, lr 0.01. lr 0.1 diverged (NaN); first-order variants did not
# beat the exact one on the adaptation gain; this was the only configuration
# whose adaptation gain was positive.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
NGPU=$(nvidia-smi --list-gpus | wc -l)
CELLS=(); for k in 3 8; do for s in 0 1 2; do CELLS+=("$k:$s"); done; done
mkdir -p "$ROOT/results/maml_skempi/logs"
for gpu in $(seq 0 $((NGPU - 1))); do
  ( i=0; for c in "${CELLS[@]}"; do
      if [ $((i % NGPU)) -eq "$gpu" ]; then
        IFS=: read -r k s <<< "$c"
        HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu "$PY" -u "$ROOT/src/maml.py" \
          --seed "$s" --labels-per-group "$k" --eval-split test --meta-iters 500 \
          --maml-inner-steps 5 --maml-inner-lr 0.01 \
          > "$ROOT/results/maml_skempi/logs/k${k}_seed${s}.log" 2>&1
      fi; i=$((i+1)); done ) &
done
wait; echo "maml sweep done"
