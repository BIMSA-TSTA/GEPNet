#!/usr/bin/env bash
#SBATCH --partition=bcc01
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
set -euo pipefail
: "${PACKAGE_ROOT:?}" "${MODE:?}" "${SLURM_ARRAY_TASK_ID:?}"
PYTHON_BIN=${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=3407
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
cd "$PACKAGE_ROOT"
"$PYTHON_BIN" -u workflows/06_train_and_test_gepnet.py --mode "$MODE" --index "$SLURM_ARRAY_TASK_ID" --device cuda
