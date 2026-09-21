#!/usr/bin/env bash
set -euo pipefail
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/g2f_gepnet_full427478_seed3407}"
COMPLETE=0
if [[ -d "$OUTPUT_ROOT/runs/full_snp_gepnet" ]]; then
  COMPLETE=$(find "$OUTPUT_ROOT/runs/full_snp_gepnet" -name COMPLETE -type f | wc -l)
fi
echo "COMPLETE=$COMPLETE/55"
if [[ -s "$OUTPUT_ROOT/summary/SUMMARY_REPORT.json" ]]; then
  "${PYTHON_BIN:-python}" -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1])),indent=2))' "$OUTPUT_ROOT/summary/SUMMARY_REPORT.json"
fi
