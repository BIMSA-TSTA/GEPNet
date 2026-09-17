#!/bin/bash
#SBATCH --job-name=g2f_fig5_v38_plot
#SBATCH --partition=bcc01
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
set -euo pipefail
export OMP_NUM_THREADS=8
export MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
"$PYTHON_BIN" -u "$FIG5_ROOT/src/assemble_plot_g2f_fig5_v38.py" \
  --root "$FIG5_ROOT" --dpi "${G2F_V38_DPI:-600}"
