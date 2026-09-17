#!/bin/bash
#SBATCH --job-name=g2f_v38_bench
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=3407
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
"$PYTHON_BIN" -u "$FIG5_ROOT/src/benchmark_g2f_fig5_v38.py" \
  --root "$FIG5_ROOT" --smoke-records "${G2F_V38_BENCHMARK_RECORDS:-4}"
