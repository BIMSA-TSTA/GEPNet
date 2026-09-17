#!/bin/bash
#SBATCH --job-name=fig5_train_fip
#SBATCH --partition=bcc01
#SBATCH --gres=gpu:L40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=3407 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
: "${FIG5_ROOT:?}" "${PYTHON_BIN:?}" "${FIP_LOSS_LAMBDA:?}"
read -r PCC_WEIGHT MSE_WEIGHT < <(
  "$PYTHON_BIN" - "$FIG5_ROOT" "$FIP_LOSS_LAMBDA" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
value = float(sys.argv[2])
grid = json.loads((root / "config/grid_search.json").read_text())
allowed = [float(item) for item in grid["parameters"]["loss_lambda"]]
if value not in allowed:
    raise SystemExit(f"FIP_LOSS_LAMBDA={value} is not in the Methods grid {allowed}")
print(2.0 * value, 2.0 * (1.0 - value))
PY
)
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/train_fip_hgr.py" \
  --root "$FIG5_ROOT" --epochs 60 --patience 0 --batch-size 32 --num-workers 8 \
  --pcc-loss-weight "$PCC_WEIGHT" --rmse-weight "$MSE_WEIGHT"
