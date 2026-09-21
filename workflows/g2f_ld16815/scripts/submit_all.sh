#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/gepnet_g2f_ld16815_samepanel_5traits_environment_holdout_joint_holdout_seed3407}"
FIVE_TRAIT_ROOT="${FIVE_TRAIT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/deployments/five_trait_g2f7_20260808_235420/exgep_g2f_five_trait_server_complete_unlocked}"
G2F_FULL_ROOT="${G2F_FULL_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/g2f_environment_holdout_joint_holdout_7models_seed3407}"
PANEL_ROOT="${PANEL_ROOT:-/home/dcyang/g+e/G2F_LD16815_CPU_panel_builder_seed3407_v1/outputs/panels/ld16815}"
THROTTLE="${THROTTLE:-4}"
LOG_ROOT="${LOG_ROOT:-/home/dcyang/g+e/slurm_logs/gepnet_g2f_ld16815_samepanel}"

if (( THROTTLE < 1 || THROTTLE > 4 )); then
  echo "ERROR: THROTTLE must be 1..4" >&2
  exit 2
fi
mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
bash "$PACKAGE_ROOT/tests/run_tests.sh"
"$PYTHON_BIN" "$PACKAGE_ROOT/scripts/prepare.py" \
  --five-trait-root "$FIVE_TRAIT_ROOT" \
  --g2f-full-root "$G2F_FULL_ROOT" \
  --panel-root "$PANEL_ROOT" \
  --output-root "$OUTPUT_ROOT"
"$PYTHON_BIN" "$PACKAGE_ROOT/scripts/preflight.py" --output-root "$OUTPUT_ROOT"

"$PYTHON_BIN" - "$OUTPUT_ROOT/control/SMOKE_REPORT.json" <<'PY'
import json, sys
from pathlib import Path
path = Path(sys.argv[1])
if not path.is_file() or json.loads(path.read_text()).get("status") != "PASS":
    raise SystemExit("SMOKE gate is not PASS. Run bash scripts/submit_smoke.sh --submit first.")
print("SMOKE_GATE_PASS")
PY

if [[ "${1:-}" != "--submit" ]]; then
  echo "PREFLIGHT_AND_SMOKE_GATE_PASS"
  echo "Submit with: THROTTLE=$THROTTLE bash scripts/submit_all.sh --submit"
  exit 0
fi

EXPORTS="ALL,PACKAGE_ROOT=$PACKAGE_ROOT,PYTHON_BIN=$PYTHON_BIN,CONTROL_ROOT=$OUTPUT_ROOT,OUTPUT_ROOT=$OUTPUT_ROOT,FIVE_TRAIT_ROOT=$FIVE_TRAIT_ROOT,G2F_FULL_ROOT=$G2F_FULL_ROOT,LOG_ROOT=$LOG_ROOT,SMOKE=0"
GRID=$(sbatch --parsable --array="0-54%${THROTTLE}" --export="$EXPORTS" "$PACKAGE_ROOT/slurm/grid.slurm")
GRID=${GRID%%;*}
SUMMARY=$(sbatch --parsable --dependency="afterany:$GRID" --export="$EXPORTS" "$PACKAGE_ROOT/slurm/summary.slurm")
SUMMARY=${SUMMARY%%;*}
echo "FORMAL_GRID_JOB_ID=$GRID"
echo "FORMAL_SUMMARY_JOB_ID=$SUMMARY"
echo "TASKS=55 environment_holdout=50 joint_holdout=5 THROTTLE=$THROTTLE"
echo "$GRID" > "$OUTPUT_ROOT/control/FORMAL_GRID_JOB_ID.txt"
echo "$SUMMARY" > "$OUTPUT_ROOT/control/FORMAL_SUMMARY_JOB_ID.txt"
