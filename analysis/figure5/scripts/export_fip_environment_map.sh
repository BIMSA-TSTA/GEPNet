#!/bin/bash
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${FIP_ENV_CSV:?Set FIP_ENV_CSV to environment_features_raw.csv}"
exec "$PYTHON_BIN" -u "$FIG5_ROOT/src/export_fip_environment_map.py" \
  --root "$FIG5_ROOT" --raw-environment-csv "$FIP_ENV_CSV"
