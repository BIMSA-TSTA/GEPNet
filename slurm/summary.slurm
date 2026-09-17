#!/usr/bin/env bash
#SBATCH --job-name=gep_fip_summary
#SBATCH --partition=bcc01
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
set -euo pipefail
: "${PACKAGE_ROOT:?}" "${MODE:?}"
PYTHON_BIN=${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}
"$PYTHON_BIN" "$PACKAGE_ROOT/workflows/07_summarize_gepnet_metrics.py" --mode "$MODE" --require-complete --summarize
