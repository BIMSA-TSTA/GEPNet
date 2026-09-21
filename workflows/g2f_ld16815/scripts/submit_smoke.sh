#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/gepnet_g2f_ld16815_samepanel_5traits_environment_holdout_joint_holdout_seed3407}"
SMOKE_OUTPUT_ROOT="${SMOKE_OUTPUT_ROOT:-$OUTPUT_ROOT/smoke}"
FIVE_TRAIT_ROOT="${FIVE_TRAIT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/deployments/five_trait_g2f7_20260808_235420/exgep_g2f_five_trait_server_complete_unlocked}"
G2F_FULL_ROOT="${G2F_FULL_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/g2f_environment_holdout_joint_holdout_7models_seed3407}"
PANEL_ROOT="${PANEL_ROOT:-/home/dcyang/g+e/G2F_LD16815_CPU_panel_builder_seed3407_v1/outputs/panels/ld16815}"
THROTTLE="${THROTTLE:-4}"
LOG_ROOT="${LOG_ROOT:-/home/dcyang/g+e/slurm_logs/gepnet_g2f_ld16815_samepanel}"

mkdir -p "$OUTPUT_ROOT" "$SMOKE_OUTPUT_ROOT" "$LOG_ROOT"
bash "$PACKAGE_ROOT/tests/run_tests.sh"
"$PYTHON_BIN" "$PACKAGE_ROOT/scripts/prepare.py" \
  --five-trait-root "$FIVE_TRAIT_ROOT" \
  --g2f-full-root "$G2F_FULL_ROOT" \
  --panel-root "$PANEL_ROOT" \
  --output-root "$OUTPUT_ROOT"
"$PYTHON_BIN" "$PACKAGE_ROOT/scripts/preflight.py" --output-root "$OUTPUT_ROOT"

if [[ "${1:-}" != "--submit" ]]; then
  echo "PREFLIGHT_ONLY_PASS"
  echo "Submit with: THROTTLE=$THROTTLE bash scripts/submit_smoke.sh --submit"
  exit 0
fi

EXPORTS="ALL,PACKAGE_ROOT=$PACKAGE_ROOT,PYTHON_BIN=$PYTHON_BIN,CONTROL_ROOT=$OUTPUT_ROOT,OUTPUT_ROOT=$SMOKE_OUTPUT_ROOT,FIVE_TRAIT_ROOT=$FIVE_TRAIT_ROOT,G2F_FULL_ROOT=$G2F_FULL_ROOT,LOG_ROOT=$LOG_ROOT,SMOKE=1"
GRID=$(sbatch --parsable --array="0,10,11,21,22,32,33,43,44,54%${THROTTLE}" --export="$EXPORTS" "$PACKAGE_ROOT/slurm/grid.slurm")
GRID=${GRID%%;*}
SUMMARY_EXPORTS="ALL,PACKAGE_ROOT=$PACKAGE_ROOT,PYTHON_BIN=$PYTHON_BIN,CONTROL_ROOT=$OUTPUT_ROOT,OUTPUT_ROOT=$SMOKE_OUTPUT_ROOT,LOG_ROOT=$LOG_ROOT"
SUMMARY=$(sbatch --parsable --dependency="afterany:$GRID" --export="$SUMMARY_EXPORTS" "$PACKAGE_ROOT/slurm/smoke_summary.slurm")
SUMMARY=${SUMMARY%%;*}
echo "SMOKE_GRID_JOB_ID=$GRID"
echo "SMOKE_SUMMARY_JOB_ID=$SUMMARY"
echo "$GRID" > "$OUTPUT_ROOT/control/SMOKE_GRID_JOB_ID.txt"
echo "$SUMMARY" > "$OUTPUT_ROOT/control/SMOKE_SUMMARY_JOB_ID.txt"
