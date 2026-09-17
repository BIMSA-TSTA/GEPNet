#!/bin/bash
# Compute panels A and B after the locked FIP checkpoint is available.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/attributions}"
mkdir -p "$FIG5_LOGDIR"

A=$(sbatch --parsable \
  --output="$FIG5_LOGDIR/panel_a_%j.out" --error="$FIG5_LOGDIR/panel_a_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/fip_gradient_shap.slurm")
A=${A%%;*}
B=$(sbatch --parsable \
  --output="$FIG5_LOGDIR/panel_b_%j.out" --error="$FIG5_LOGDIR/panel_b_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v17_fip_environment_shap.slurm")
B=${B%%;*}
echo "panel_A_gradient_shap=$A"
echo "panel_B_environment_shap=$B"
