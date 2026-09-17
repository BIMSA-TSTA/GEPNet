#!/bin/bash
# Compute and merge only the six incremental GxE pairs used by the final D table.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fig5d_v37}"
mkdir -p "$FIG5_LOGDIR"

"$PYTHON_BIN" "$FIG5_ROOT/src/preflight_fip_fig5d_v37_gxe.py" --root "$FIG5_ROOT"
COMPUTE=$(sbatch --parsable \
  --output="$FIG5_LOGDIR/compute_%j.out" --error="$FIG5_LOGDIR/compute_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v37_fip_fig5d_gxe_compute.slurm")
COMPUTE=${COMPUTE%%;*}
ASSEMBLE=$(sbatch --parsable --dependency="afterok:$COMPUTE" \
  --output="$FIG5_LOGDIR/assemble_%j.out" --error="$FIG5_LOGDIR/assemble_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v37_fip_fig5d_gxe_assemble.slurm")
ASSEMBLE=${ASSEMBLE%%;*}
echo "v37_six_gxe_pairs=$COMPUTE"
echo "figure5d_gxe_merge=$ASSEMBLE (afterok:$COMPUTE)"
echo "No record-level first-order GradientSHAP gallery is computed."
