#!/bin/bash
#SBATCH --job-name=fip_fig5_final
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
set -euo pipefail
export PYTHONHASHSEED=3407 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/plot_fip_fig5_final_v43.py" \
  --root "$FIG5_ROOT" --dpi 600 --environment-top-n 15 \
  --selection-csv "$FIG5_ROOT/config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv"
