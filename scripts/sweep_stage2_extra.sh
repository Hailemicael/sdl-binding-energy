#!/usr/bin/env bash
# Seeds 3-9 for the hBD-2 fine-tuning arms (direct and two-stage transfer).
# Stage-1 SKEMPI checkpoints for these seeds are trained here, into their own
# directory so the SKEMPI tables (seeds 0-2) are unchanged.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
S1="$ROOT/results/ft_skempi_stage1_extra"; LOG="$ROOT/results/ft_hbd2/logs_extra"
mkdir -p "$S1" "$LOG"
one() {  # gpu seed
  local gpu=$1 seed=$2
  export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu
  "$PY" -u "$ROOT/src/finetune.py" --stage hbd2 --lam 0 --seed "$seed" --epochs 10 --steps-per-epoch 100 \
      --out "$ROOT/results/ft_hbd2_direct" > "$LOG/direct_seed$seed.log" 2>&1
  "$PY" -u "$ROOT/src/finetune.py" --stage skempi --lam 0 --labels-per-group -1 --seed "$seed" \
      --epochs 6 --steps-per-epoch 200 --out "$S1" > "$LOG/stage1_seed$seed.log" 2>&1
  "$PY" -u "$ROOT/src/finetune.py" --stage hbd2 --lam 0 --seed "$seed" --epochs 10 --steps-per-epoch 100 \
      --init "$S1/best_antisym_lam0.0_all_seed${seed}.pt" \
      --out "$ROOT/results/ft_hbd2_transfer" > "$LOG/transfer_seed$seed.log" 2>&1
}
( one 0 3; one 0 7 ) &
( one 1 4; one 1 8 ) &
( one 2 5; one 2 9 ) &
( one 3 6 ) &
wait; echo done
