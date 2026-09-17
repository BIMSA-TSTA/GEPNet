#!/bin/bash
# Submit the four-pair background-IH GPU job used by final Figure 5D.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fip_fig5_v35}"
mkdir -p "$FIG5_LOGDIR"

"$PYTHON_BIN" "$FIG5_ROOT/src/preflight_fip_fig5d_background128_v35.py" \
  --root "$FIG5_ROOT"

IH_JOB=$(sbatch --parsable \
  --output="$FIG5_LOGDIR/background_ih_%j.out" \
  --error="$FIG5_LOGDIR/background_ih_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v35_fip_fig5d_background_ih.slurm")
IH_JOB=${IH_JOB%%;*}

echo "Submitted FIP Fig. 5D background-IH v35 calculation:"
echo "  four locked pairs, 128-genotype background (1 x L40): $IH_JOB"
echo "Monitor: squeue -j $IH_JOB"
echo "Logs: $FIG5_LOGDIR"
echo "No training, DML, HSS, bootstrap, or permutation is submitted."
