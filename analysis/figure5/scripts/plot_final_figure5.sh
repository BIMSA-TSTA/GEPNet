#!/bin/bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/plot_fip_fig5_final_v43.py" \
  --root "$FIG5_ROOT" --dpi 600 --environment-top-n 15 \
  --selection-csv "$FIG5_ROOT/config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv"
