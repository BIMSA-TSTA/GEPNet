#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/gepnet_g2f_ld16815_samepanel_5traits_environment_holdout_joint_holdout_seed3407}"
complete=$(find "$OUTPUT_ROOT/runs" -type f -name COMPLETE 2>/dev/null | wc -l)
echo "COMPLETE=$complete/55"
find "$OUTPUT_ROOT/runs" -type f -name COMPLETE -printf '%h\n' 2>/dev/null | sort | tail -10
echo
squeue -u "${USER}" 2>/dev/null | grep -E 'gepnetld16815|JOBID' || true
