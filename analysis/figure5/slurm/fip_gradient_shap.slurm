#!/bin/bash
#SBATCH --job-name=fip_gradshap
#SBATCH --partition=bcc01
#SBATCH --exclude=bup-prd-slc-04,bup-prd-slc-05
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=72:00:00
set -euo pipefail
export PYTHONHASHSEED=3407 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}"
"$PYTHON_BIN" -u "$FIG5_ROOT/src/verify_fidelity.py" \
  --root "$FIG5_ROOT" --task fip_hgr --n-samples 128 --tolerance 1e-5
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/shap_gradient_attribution.py" \
  --root "$FIG5_ROOT" --task fip_hgr --background-n 128 --nsamples 200 \
  --batch-size 4 --seed 3407
