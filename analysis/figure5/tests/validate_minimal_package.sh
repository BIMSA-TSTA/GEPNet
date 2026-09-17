#!/bin/bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" -m compileall -q "$ROOT/src" "$ROOT/vendor" "$ROOT/tests"
for script in "$ROOT"/scripts/*.sh "$ROOT"/slurm/*.slurm; do
  bash -n "$script"
done
"$PYTHON_BIN" "$ROOT/tests/test_minimal_contracts.py"
"$PYTHON_BIN" "$ROOT/tests/unit_test_fip_environment_contract.py"
"$PYTHON_BIN" "$ROOT/tests/unit_test_fip_global_label_v16.py"
"$PYTHON_BIN" "$ROOT/tests/unit_test_fip_biocandidate_v21.py"
"$PYTHON_BIN" "$ROOT/tests/unit_test_minimal_fig5d_helpers.py"
echo "MINIMAL_FIGURE5_PACKAGE=PASS"
