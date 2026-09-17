#!/bin/bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
LOGDIR="${G2F_V38_LOGDIR:-/home/dcyang/g+e/slurm_logs/g2f_fig5_v38}"
mkdir -p "$LOGDIR"
"$PYTHON_BIN" "$FIG5_ROOT/src/preflight_g2f_fig5_v38.py" --root "$FIG5_ROOT"
JOB=$(sbatch --parsable \
  --output="$LOGDIR/benchmark_%j.out" --error="$LOGDIR/benchmark_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v38_g2f_benchmark.slurm")
JOB=${JOB%%;*}
echo "Submitted exact G2F v38 GPU benchmark: $JOB"
echo "Monitor: squeue -j $JOB"
echo "After completion: cat $FIG5_ROOT/results/g2f_ft/fig5_explainable_background128_v38/G2F_Fig5_v38_GPU_benchmark.json"
echo "This benchmark does not train, rerun HSS, or rerun permutations."
