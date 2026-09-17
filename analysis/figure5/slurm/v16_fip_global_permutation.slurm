#!/bin/bash
#SBATCH --job-name=fipglob_perm
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=3407
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}" "${SLURM_ARRAY_TASK_ID:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/fip_global_label_hssi_v16.py" \
  --root "$FIG5_ROOT" --mode permutation --replicate "$SLURM_ARRAY_TASK_ID"
