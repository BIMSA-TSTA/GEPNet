#!/bin/bash
#SBATCH --job-name=fip_v37_gxe
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=3407 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/export_fip_six_additional_background_ih_v37.py" \
  --root "$FIG5_ROOT" \
  --selection-csv "$FIG5_ROOT/config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv" \
  --background-n 128 --seed 3407 --quadrature-points 25 \
  --record-batch-size "${FIG5_V37_RECORD_BATCH_SIZE:-2}" \
  --background-batch-size "${FIG5_V37_BACKGROUND_BATCH_SIZE:-8}" \
  --factor-vjp-chunk 3
