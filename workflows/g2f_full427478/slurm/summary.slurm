#!/bin/bash
#SBATCH --job-name=g2fgepnetsum
#SBATCH --partition=bcc01
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/dcyang/g+e/slurm_logs/g2f_gepnet_full427478/%x_%j.out
#SBATCH --error=/home/dcyang/g+e/slurm_logs/g2f_gepnet_full427478/%x_%j.err
set -euo pipefail
"${PYTHON_BIN:-python}" "$PACKAGE_ROOT/scripts/summarize.py" \
  --output-root "$OUTPUT_ROOT" --require-complete
