#!/usr/bin/env bash
# Multi-seed fine-tuning sweep, distributed over the available GPUs.
#
# The experiment: does the loop penalty help more when labels are scarce?
# Every (lambda, budget, seed) cell has a lambda=0 twin at the same budget and
# seed, so the comparison is within-seed and the paired test in
# scripts/analyse_finetune.py is valid.
#
#   ./scripts/sweep_finetune.sh skempi "0 10" "3 8 -1" "0 1 2"
#
# Stage 2 starts from a stage-1 checkpoint:
#   ./scripts/sweep_finetune.sh hbd2 "0 10" "-1" "0 1 2" 6 200 \
#       results/ft_skempi/best_antisym_lam10.0_k-1_seed0.pt
set -u

STAGE=${1:-skempi}
LAMS=${2:-"0 10"}
BUDGETS=${3:-"3 8 -1"}
SEEDS=${4:-"0 1 2"}
EPOCHS=${5:-6}
STEPS=${6:-200}
INIT=${7:-}

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-$HOME/miniconda3/envs/protguard/bin/python}
NGPU=$(nvidia-smi --list-gpus | wc -l)
LOGDIR="$ROOT/results/ft_${STAGE}/logs"
mkdir -p "$LOGDIR"

CELLS=()
for seed in $SEEDS; do
  for k in $BUDGETS; do
    for lam in $LAMS; do
      CELLS+=("$lam:$k:$seed")
    done
  done
done

echo "stage=$STAGE  cells=${#CELLS[@]}  gpus=$NGPU  epochs=$EPOCHS steps=$STEPS"
[ -n "$INIT" ] && echo "init=$INIT"

# One serial queue per GPU. Throttling on the *total* number of running jobs
# is not enough: with round-robin assignment by index, a finishing job on one
# GPU lets the next job start on a GPU that is still busy, and two fine-tuning
# runs on one 16 GB card OOM. Partitioning the cells into per-GPU queues makes
# "one job per GPU" structural instead of incidental.
for gpu in $(seq 0 $((NGPU - 1))); do
  (
    i=0
    for cell in "${CELLS[@]}"; do
      if [ $((i % NGPU)) -eq "$gpu" ]; then
        IFS=: read -r lam k seed <<< "$cell"
        log="$LOGDIR/lam${lam}_k${k}_seed${seed}.log"
        echo "  gpu$gpu  lam=$lam k=$k seed=$seed -> $log"
        HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$gpu "$PY" "$ROOT/src/finetune.py" \
          --stage "$STAGE" --lam "$lam" --labels-per-group "$k" --seed "$seed" \
          --epochs "$EPOCHS" --steps-per-epoch "$STEPS" \
          ${INIT:+--init "$INIT"} > "$log" 2>&1
      fi
      i=$((i + 1))
    done
  ) &
done

wait
echo "all ${#CELLS[@]} cells done"
