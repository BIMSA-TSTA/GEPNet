#!/bin/bash
#SBATCH --job-name=fip_v37_merge
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
set -euo pipefail
export PYTHONHASHSEED=3407 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/assemble_fip_fig5d_gxe_v37.py" \
  --root "$FIG5_ROOT" \
  --selection-csv "$FIG5_ROOT/config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv"
