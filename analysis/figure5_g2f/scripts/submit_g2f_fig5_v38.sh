#!/bin/bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
THROTTLE="${THROTTLE:-4}"
LOGDIR="${G2F_V38_LOGDIR:-/home/dcyang/g+e/slurm_logs/g2f_fig5_v38}"
mkdir -p "$LOGDIR"
"$PYTHON_BIN" "$FIG5_ROOT/src/preflight_g2f_fig5_v38.py" --root "$FIG5_ROOT"
if [[ "${1:-}" != "--submit" ]]; then
  echo "PREFLIGHT ONLY. First run: bash scripts/submit_g2f_fig5_v38_benchmark.sh"
  echo "Then inspect the benchmark JSON and submit with: THROTTLE=4 bash scripts/submit_g2f_fig5_v38.sh --submit"
  exit 0
fi
BENCHMARK="$FIG5_ROOT/results/g2f_ft/fig5_explainable_background128_v38/G2F_Fig5_v38_GPU_benchmark.json"
if [[ ! -s "$BENCHMARK" ]]; then
  echo "ERROR: exact GPU benchmark is missing: $BENCHMARK" >&2
  echo "Run bash scripts/submit_g2f_fig5_v38_benchmark.sh first." >&2
  exit 2
fi
"$PYTHON_BIN" - "$BENCHMARK" "${ALLOW_LONG_RUN:-NO}" <<'PY'
import json, sys
p=json.load(open(sys.argv[1]))
print(json.dumps(p["conservative_linear_estimate"], indent=2))
if p.get("status") != "PASS":
    raise SystemExit("benchmark did not pass")
if not p.get("formal_submission_safe_under_48h_per_task") and sys.argv[2] != "YES":
    raise SystemExit("estimated largest shard exceeds 48 h; inspect benchmark and set ALLOW_LONG_RUN=YES only after revising the time limit")
PY
SHAP_JOB=$(sbatch --parsable --array="0-23%${THROTTLE}" \
  --output="$LOGDIR/gshap_%A_%a.out" --error="$LOGDIR/gshap_%A_%a.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v38_g2f_gradientshap_array.slurm")
SHAP_JOB=${SHAP_JOB%%;*}
IH_JOB=$(sbatch --parsable --dependency="afterok:$SHAP_JOB" --array="0-23%${THROTTLE}" \
  --output="$LOGDIR/ih_%A_%a.out" --error="$LOGDIR/ih_%A_%a.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v38_g2f_background_ih_array.slurm")
IH_JOB=${IH_JOB%%;*}
PLOT_JOB=$(sbatch --parsable --dependency="afterok:$IH_JOB" \
  --output="$LOGDIR/plot_%j.out" --error="$LOGDIR/plot_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v38_g2f_plot.slurm")
PLOT_JOB=${PLOT_JOB%%;*}
echo "Submitted G2F Fig. 5 v38:"
echo "  24 environment GradientSHAP shards (4 Top10 SNPs): $SHAP_JOB"
echo "  24 environment background-IH shards (10 locked HSS pairs; afterok): $IH_JOB"
echo "  CPU merge and plotting (afterok): $PLOT_JOB"
echo "Monitor: squeue -j $SHAP_JOB,$IH_JOB,$PLOT_JOB"
echo "Check: bash scripts/check_g2f_fig5_v38.sh $SHAP_JOB $IH_JOB $PLOT_JOB"
echo "No training, DML, HSS, bootstrap, or permutation is submitted."
