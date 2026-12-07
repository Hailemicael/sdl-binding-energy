#!/usr/bin/env bash
# Gaussian process and LoRA on hBD-2, each with a clean-label SKEMPI control.
# SKEMPI is run at the full label count and cut to n=183, the hBD-2 training
# size, so "too few labels" is separated from "bad labels".
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
export HF_HUB_OFFLINE=1
L="$ROOT/results/gp/logs"; mkdir -p "$L"
LORA="--lora-rank 8 --lr-encoder 5e-4"

( CUDA_VISIBLE_DEVICES=0 $PY -u "$ROOT/src/gp.py" --target hbd2 > "$L/gp_hbd2.log" 2>&1 ) &
( CUDA_VISIBLE_DEVICES=1 $PY -u "$ROOT/src/gp.py" --target skempi > "$L/gp_skempi.log" 2>&1 ) &
( for s in 0 1 2 3 4 5 6 7 8 9; do
    CUDA_VISIBLE_DEVICES=2 $PY -u "$ROOT/src/finetune.py" --stage hbd2 $LORA --seed $s \
      --out "$ROOT/results/lora_hbd2" > "$L/lora_hbd2_s$s.log" 2>&1
  done
  for s in 0 1 2; do
    CUDA_VISIBLE_DEVICES=2 $PY -u "$ROOT/src/finetune.py" --stage skempi $LORA --seed $s --n-labels 183 \
      --out "$ROOT/results/lora_skempi_n183" > "$L/lora_skempi_n183_s$s.log" 2>&1
  done ) &
( for s in 0 1 2; do
    CUDA_VISIBLE_DEVICES=3 $PY -u "$ROOT/src/finetune.py" --stage skempi $LORA --seed $s \
      --out "$ROOT/results/lora_skempi" > "$L/lora_skempi_s$s.log" 2>&1
  done ) &
wait; echo "gp+lora sweep done"
