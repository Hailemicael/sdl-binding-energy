#!/usr/bin/env bash
# Stage 2: fine-tune on hBD-2. Two arms, same seeds:
#   transfer -- initialised from the stage-1 (SKEMPI) checkpoint
#   direct   -- straight from pretrained ESM-2, no stage 1
# Without the direct arm there is no way to claim the second stage helped.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
LOGDIR="$ROOT/results/ft_hbd2/logs"; mkdir -p "$LOGDIR"

run() {  # gpu arm seed init
  local gpu=$1 arm=$2 seed=$3 init=$4
  local log="$LOGDIR/${arm}_seed${seed}.log"
  HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu "$PY" -u "$ROOT/src/finetune.py" \
    --stage hbd2 --lam 0 --seed "$seed" --epochs 10 --steps-per-epoch 100 \
    --out "$ROOT/results/ft_hbd2_$arm" ${init:+--init "$init"} > "$log" 2>&1
}

for seed in 0 1 2; do
  ck="$ROOT/results/ft_skempi/best_antisym_lam0.0_all_seed${seed}.pt"
  run $((seed))     transfer "$seed" "$ck" &
  run $((seed + 1)) direct   "$seed" ""   &
  wait
done
echo "stage 2 done"
