#!/bin/bash
#SBATCH --job-name=fipglob_final
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
set -euo pipefail
export PYTHONHASHSEED=3407
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/fip_global_label_hssi_v16.py" \
  --root "$FIG5_ROOT" --mode finalize
