#!/usr/bin/env bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/g2f_gepnet_full427478_seed3407}"
FIVE_TRAIT_ROOT="${FIVE_TRAIT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/deployments/five_trait_g2f7_20260808_235420/exgep_g2f_five_trait_server_complete_unlocked}"
G2F_FULL_ROOT="${G2F_FULL_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/g2f_environment_holdout_joint_holdout_7models_seed3407}"
SNP_ROOT="${SNP_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/data/processed/snp_all}"
THROTTLE="${THROTTLE:-4}"
if (( THROTTLE < 1 || THROTTLE > 4 )); then
  echo "ERROR: THROTTLE must be 1..4" >&2
  exit 2
fi
mkdir -p /home/dcyang/g+e/slurm_logs/g2f_gepnet_full427478 "$OUTPUT_ROOT"
"$PYTHON_BIN" -m compileall -q "$PACKAGE_ROOT/src" "$PACKAGE_ROOT/scripts"
"$PYTHON_BIN" "$PACKAGE_ROOT/scripts/preflight.py" \
  --five-trait-root "$FIVE_TRAIT_ROOT" \
  --g2f-full-root "$G2F_FULL_ROOT" \
  --snp-root "$SNP_ROOT" \
  --output-root "$OUTPUT_ROOT"
if [[ "${1:-}" != "--submit" ]]; then
  echo "PREFLIGHT ONLY. Re-run with: THROTTLE=$THROTTLE bash scripts/submit_all.sh --submit"
  exit 0
fi
EXPORTS="ALL,PACKAGE_ROOT=$PACKAGE_ROOT,PYTHON_BIN=$PYTHON_BIN,OUTPUT_ROOT=$OUTPUT_ROOT,FIVE_TRAIT_ROOT=$FIVE_TRAIT_ROOT,G2F_FULL_ROOT=$G2F_FULL_ROOT,SNP_ROOT=$SNP_ROOT"
GRID=$(sbatch --parsable --array="0-54%${THROTTLE}" --export="$EXPORTS" "$PACKAGE_ROOT/slurm/grid.slurm")
GRID=${GRID%%;*}
SUMMARY=$(sbatch --parsable --dependency="afterany:$GRID" --export="$EXPORTS" "$PACKAGE_ROOT/slurm/summary.slurm")
SUMMARY=${SUMMARY%%;*}
echo "G2F_GEPNet_FULL427478_GRID_JOB_ID=$GRID"
echo "G2F_GEPNet_FULL427478_SUMMARY_JOB_ID=$SUMMARY"
echo "TASKS=55"
