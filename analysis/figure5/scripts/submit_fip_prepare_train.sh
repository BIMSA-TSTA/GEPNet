#!/bin/bash
# Prepare the fixed all-data FIP assembly and train with the selected grid lambda.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/prepare_train}"
: "${FIP_MASTER:?}" "${FIP_DOSAGE_NPZ:?}" "${FIP_SNP_INDEX:?}"
: "${FIP_ENV_CSV:?}" "${FIP_ENV_SCHEMA:?}" "${FIP_LOSS_LAMBDA:?Set this to the validation-MacroPCC grid winner}"
mkdir -p "$FIG5_LOGDIR"

PREP=$(sbatch --parsable \
  --output="$FIG5_LOGDIR/prepare_%j.out" --error="$FIG5_LOGDIR/prepare_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN",FIP_MASTER="$FIP_MASTER",FIP_DOSAGE_NPZ="$FIP_DOSAGE_NPZ",FIP_SNP_INDEX="$FIP_SNP_INDEX",FIP_ENV_CSV="$FIP_ENV_CSV",FIP_ENV_SCHEMA="$FIP_ENV_SCHEMA" \
  "$FIG5_ROOT/slurm/prepare_fip.slurm")
PREP=${PREP%%;*}
TRAIN=$(sbatch --parsable --dependency="afterok:$PREP" \
  --output="$FIG5_LOGDIR/train_%j.out" --error="$FIG5_LOGDIR/train_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN",FIP_LOSS_LAMBDA="$FIP_LOSS_LAMBDA" \
  "$FIG5_ROOT/slurm/train_fip.slurm")
TRAIN=${TRAIN%%;*}
echo "prepare=$PREP"
echo "train=$TRAIN (afterok:$PREP; loss_lambda=$FIP_LOSS_LAMBDA)"
