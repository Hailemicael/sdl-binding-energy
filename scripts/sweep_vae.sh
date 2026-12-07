#!/usr/bin/env bash
# VAE ablation grid. Each arm turns off one loss term so the methodology
# section can say which term does the work. 'raw' is the matched control:
# the same antisymmetric head on the frozen embedding, no VAE at all.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
STAGE=${1:-skempi}; BUDGETS=${2:-"3 8 -1"}; SEEDS=${3:-"0 1 2"}; GPU=${4:-0}
LOG="$ROOT/results/vae_${STAGE}/logs"; mkdir -p "$LOG"
# name:extra-flags
ARMS=(
  "raw:--no-vae 1"
  "full:--beta 1 --gamma 1 --delta 1"
  "nocyc:--beta 1 --gamma 0 --delta 1"
  "nokl:--beta 0 --gamma 1 --delta 1"
  "nodis:--beta 1 --gamma 1 --delta 0"
)
for seed in $SEEDS; do
  for k in $BUDGETS; do
    for arm in "${ARMS[@]}"; do
      name="${arm%%:*}"; flags="${arm#*:}"
      echo "  $name k=$k seed=$seed"
      HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU "$PY" -u "$ROOT/src/vae.py" \
        --stage "$STAGE" --labels-per-group "$k" --seed "$seed" \
        --vae-epochs 300 --head-epochs 400 $flags \
        > "$LOG/${name}_k${k}_seed${seed}.log" 2>&1
    done
  done
done
echo "vae grid done"
