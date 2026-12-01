#!/usr/bin/env bash
# SAFE's stock training + evaluation (failure_prob.train) on converted cabinet rollouts:
# SAFE-MLP (indep) and SAFE-LSTM over SAFE's feature-reduction grid for pi0.
# Metrics (roc_auc/model_val_seen_tq1.0, ..._val_unseen_...) go to wandb;
# checkpoints to $LOGS_DIR. critical_index.py does the per-inference analysis.
#
# Usage:
#   SAFE_ROOT=<safe_root> SAFE_DATA=<safe_data_dir> LOGS_DIR=<logs_dir> \
#     failure_analysis/scripts/train_safe.sh
#
# Overrides: GPU (1), WANDB_MODE (offline; `wandb sync` later, or `online` after `wandb login`),
#            LRS ("1e-4,3e-4,1e-3"), REGS ("1e-2 1e-1"), SEEDS ("0-1-2")

set -euo pipefail
: "${SAFE_ROOT:?set SAFE_ROOT to the SAFE checkout}"
: "${SAFE_DATA:?set SAFE_DATA to the to_safe_format.py output dir}"
: "${LOGS_DIR:?set LOGS_DIR for SAFE logs/checkpoints}"
GPU="${GPU:-1}"
LRS="${LRS:-1e-4,3e-4,1e-3}"
REGS="${REGS:-1e-2 1e-1}"
SEEDS="${SEEDS:-0-1-2}"
export WANDB_MODE="${WANDB_MODE:-offline}"

SAFE_DATA="$(cd "$SAFE_DATA" && pwd)"
mkdir -p "$LOGS_DIR"
cd "$LOGS_DIR"   # hydra outputs/ and wandb/ land here

for MODEL in indep lstm; do
  for REG in $REGS; do
    CUDA_VISIBLE_DEVICES="$GPU" "$SAFE_ROOT/.venv/bin/python" -m failure_prob.train --multirun \
      train.wandb_group_name=openarm_cabinet_pi05 \
      dataset=pizero dataset.data_path="$SAFE_DATA" \
      dataset.horizon_idx_rel=0.0,1.0,mean \
      dataset.diff_idx_rel=0.0,1.0,mean \
      model="$MODEL" model.lr="$LRS" model.lambda_reg="$REG" \
      train.seed="$SEEDS" train.exp_suffix="$MODEL" \
      train.eval_save_ckpt=True train.logs_save_root="$LOGS_DIR/runs"
  done
done
