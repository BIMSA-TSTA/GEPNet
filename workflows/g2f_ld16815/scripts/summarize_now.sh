#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/home/dcyang/g+e/GE_model_three_model_comparison/outputs/paper109/gepnet_g2f_ld16815_samepanel_5traits_environment_holdout_joint_holdout_seed3407}"

"$PYTHON_BIN" "$PACKAGE_ROOT/scripts/summarize.py" --output-root "$OUTPUT_ROOT"
