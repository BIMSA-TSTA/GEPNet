#!/usr/bin/env bash
#SBATCH --job-name=gepnetld16815
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/home/dcyang/g+e/slurm_logs/gepnet_g2f_ld16815_samepanel/%x_%A_%a.out
#SBATCH --error=/home/dcyang/g+e/slurm_logs/gepnet_g2f_ld16815_samepanel/%x_%A_%a.err

set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=3407
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
: "${PACKAGE_ROOT:?}" "${CONTROL_ROOT:?}" "${OUTPUT_ROOT:?}" "${FIVE_TRAIT_ROOT:?}" "${G2F_FULL_ROOT:?}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"

arguments=(
  "$PYTHON_BIN" -u "$PACKAGE_ROOT/scripts/run_task.py"
  --run-id "$SLURM_ARRAY_TASK_ID"
  --task-map "$CONTROL_ROOT/control/task_map_55.csv"
  --five-trait-root "$FIVE_TRAIT_ROOT"
  --g2f-full-root "$G2F_FULL_ROOT"
  --control-root "$CONTROL_ROOT"
  --output-root "$OUTPUT_ROOT"
)
if [[ "${SMOKE:-0}" == "1" ]]; then arguments+=(--smoke); fi
if [[ "${FORCE:-0}" == "1" ]]; then arguments+=(--force); fi
if [[ "${KEEP_CHECKPOINT:-0}" == "1" ]]; then arguments+=(--keep-checkpoint); fi
"${arguments[@]}"
