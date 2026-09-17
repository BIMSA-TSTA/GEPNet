#!/bin/bash
#SBATCH --job-name=fipst99_v20
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
export PYTHONHASHSEED=3407 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/fip_top1_stable99_hssi_v20.py" --root "$FIG5_ROOT"
