#!/bin/bash
set -euo pipefail
ROOT="${FIG5_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
"$PYTHON_BIN" -m py_compile \
  "$ROOT/src/g2f_fig5_common_v38.py" \
  "$ROOT/src/preflight_g2f_fig5_v38.py" \
  "$ROOT/src/export_g2f_record_gradientshap_v38.py" \
  "$ROOT/src/export_g2f_background_ih_v38.py" \
  "$ROOT/src/benchmark_g2f_fig5_v38.py" \
  "$ROOT/src/assemble_plot_g2f_fig5_v38.py"
"$PYTHON_BIN" "$ROOT/src/preflight_g2f_fig5_v38.py" --root "$ROOT"
"$PYTHON_BIN" "$ROOT/tests/unit_test_g2f_v38_selected_attributions.py"
"$PYTHON_BIN" "$ROOT/src/assemble_plot_g2f_fig5_v38.py" \
  --root "$ROOT" --output-dir "$ROOT/results/g2f_ft/fig5_explainable_background128_v38/static_precheck" \
  --static-only --dpi 120
echo "G2F_FIG5_V38_PRE_SUBMIT=PASS"
echo "No model attribution, training, HSS, bootstrap, or permutation was run."
