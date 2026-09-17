#!/bin/bash
#SBATCH --job-name=fipall_bench
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=12:00:00
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=3407 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/fip_allsnp_hssi_v15.py" \
  --root "$FIG5_ROOT" --mode benchmark --records 64 --batch-sizes 16,32,48,64
