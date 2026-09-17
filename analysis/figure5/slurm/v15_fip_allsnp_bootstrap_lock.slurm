#!/bin/bash
#SBATCH --job-name=fipall_boot
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
set -euo pipefail
export PYTHONHASHSEED=3407 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/fip_allsnp_hssi_v15.py" \
  --root "$FIG5_ROOT" --mode bootstrap-lock
