#!/bin/bash
#SBATCH --job-name=fig5_prep_fip
#SBATCH --partition=bcc01
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=3407 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}" "${FIP_MASTER:?}" "${FIP_DOSAGE_NPZ:?}"
: "${FIP_SNP_INDEX:?}" "${FIP_ENV_CSV:?}" "${FIP_ENV_SCHEMA:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/prepare_fip_full.py" \
  --root "$FIG5_ROOT" \
  --master "$FIP_MASTER" \
  --dosage-npz "$FIP_DOSAGE_NPZ" \
  --snp-index-csv "$FIP_SNP_INDEX" \
  --environment-csv "$FIP_ENV_CSV" \
  --environment-schema-json "$FIP_ENV_SCHEMA"
