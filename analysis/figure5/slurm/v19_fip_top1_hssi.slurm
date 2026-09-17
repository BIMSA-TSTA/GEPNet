#!/bin/bash
#SBATCH --job-name=fiptop1_v19
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
set -euo pipefail
export PYTHONHASHSEED=3407 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/fip_top1_hssi_v19.py" --root "$FIG5_ROOT"
