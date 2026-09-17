#!/bin/bash
#SBATCH --job-name=g2f_v38_ih
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=48:00:00
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=3407
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}" "${SLURM_ARRAY_TASK_ID:?}"
"$PYTHON_BIN" -u "$FIG5_ROOT/src/export_g2f_background_ih_v38.py" \
  --root "$FIG5_ROOT" --env-index "$SLURM_ARRAY_TASK_ID" \
  --selection-csv "$FIG5_ROOT/config/G2F_FIG5_CANDIDATE_GALLERY_V38.csv" \
  --background-n 128 --seed 3407 --quadrature-points 25 \
  --record-batch-size "${G2F_V38_RECORD_BATCH_SIZE:-1}" \
  --background-batch-size "${G2F_V38_BACKGROUND_BATCH_SIZE:-4}"
