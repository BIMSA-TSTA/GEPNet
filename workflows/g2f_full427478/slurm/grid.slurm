#!/bin/bash
#SBATCH --job-name=g2fgepnetfull
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=18:00:00
#SBATCH --output=/home/dcyang/g+e/slurm_logs/g2f_gepnet_full427478/%x_%A_%a.out
#SBATCH --error=/home/dcyang/g+e/slurm_logs/g2f_gepnet_full427478/%x_%A_%a.err
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=3407 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
: "${PACKAGE_ROOT:?}" "${OUTPUT_ROOT:?}" "${FIVE_TRAIT_ROOT:?}" "${G2F_FULL_ROOT:?}" "${SNP_ROOT:?}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
args=("$PYTHON_BIN" -u "$PACKAGE_ROOT/scripts/run_task.py" --array-index "$SLURM_ARRAY_TASK_ID" --run-manifest "$OUTPUT_ROOT/control/gepnet_full427478_run_manifest.csv" --task-map "$OUTPUT_ROOT/control/g2f_full427478_task_map.csv" --five-trait-root "$FIVE_TRAIT_ROOT" --g2f-full-root "$G2F_FULL_ROOT" --snp-root "$SNP_ROOT" --output-root "$OUTPUT_ROOT")
if [[ "${FORCE:-0}" == '1' ]];then args+=(--force);fi
"${args[@]}"
