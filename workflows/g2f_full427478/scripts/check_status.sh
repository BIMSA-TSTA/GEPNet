#!/usr/bin/env bash
set -euo pipefail
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/g2f_v21_full427478_seed3407}"
COMPLETE=0
if [[ -d "$OUTPUT_ROOT/runs/V21_RES_GQ_EKV" ]]; then
  COMPLETE=$(find "$OUTPUT_ROOT/runs/V21_RES_GQ_EKV" -name COMPLETE -type f | wc -l)
fi
echo "COMPLETE=$COMPLETE/55"
if [[ -s "$OUTPUT_ROOT/summary/SUMMARY_REPORT.json" ]]; then
  "${PYTHON_BIN:-python}" -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])),indent=2))' "$OUTPUT_ROOT/summary/SUMMARY_REPORT.json"
fi
