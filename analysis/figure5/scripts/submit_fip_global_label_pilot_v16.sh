#!/bin/bash
# Stage 1: validate the locked v15 observed scope and run one new global-label null.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fig5_fip_global_label_hssi_v16}"
mkdir -p "$FIG5_LOGDIR"

"$PYTHON_BIN" "$FIG5_ROOT/src/fip_global_label_hssi_v16.py" \
  --root "$FIG5_ROOT" --mode preflight

JOB=$(sbatch --parsable \
  --array=0 \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --output="$FIG5_LOGDIR/pilot_%A_%a.out" \
  --error="$FIG5_LOGDIR/pilot_%A_%a.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v16_fip_global_permutation.slurm")
JOB=${JOB%%;*}
cat <<EOF
FIP global-label null pilot submitted: $JOB (replicate 0)
One task uses one L40; nodes 04/05 are excluded.
This pilot globally permutes all 1,048 HGR labels, recomputes weights,
trains the fixed 60-epoch full-data null model, and computes sparse IH.
Do not submit all 100 replicates until this pilot is audited.
EOF
