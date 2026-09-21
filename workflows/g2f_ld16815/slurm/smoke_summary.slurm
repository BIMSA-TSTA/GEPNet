#!/usr/bin/env bash
#SBATCH --job-name=gepnetld_smoke_sum
#SBATCH --partition=bcc01
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/home/dcyang/g+e/slurm_logs/gepnet_g2f_ld16815_samepanel/%x_%j.out
#SBATCH --error=/home/dcyang/g+e/slurm_logs/gepnet_g2f_ld16815_samepanel/%x_%j.err

set -euo pipefail
: "${PACKAGE_ROOT:?}" "${CONTROL_ROOT:?}" "${OUTPUT_ROOT:?}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
"$PYTHON_BIN" "$PACKAGE_ROOT/scripts/validate_smoke.py" \
  --control-root "$CONTROL_ROOT" \
  --smoke-output-root "$OUTPUT_ROOT"
