#!/bin/bash
# Stage 1: benchmark exact all-SNP IH on 64 fixed records.  No formal result is changed.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fig5_fip_allsnp_hssi_v15}"
mkdir -p "$FIG5_LOGDIR" "$FIG5_ROOT/logs"

JOB=$(sbatch --parsable \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --output="$FIG5_LOGDIR/benchmark_%j.out" \
  --error="$FIG5_LOGDIR/benchmark_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v15_fip_allsnp_benchmark.slurm")
JOB=${JOB%%;*}
cat <<EOF
FIP all-SNP exact-IH pilot submitted: $JOB
Scope: 16,815 SNP x 53 factors, fixed 64 of 1,048 records, 25-point IH.
This pilot uses one L40 and changes no primary-analysis result.
Monitor: squeue -j $JOB
Log:     $FIG5_LOGDIR/benchmark_${JOB}.out
EOF
