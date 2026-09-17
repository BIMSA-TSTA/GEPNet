#!/usr/bin/env bash
set -euo pipefail

PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" -m compileall -q "$PACKAGE_ROOT/src" "$PACKAGE_ROOT/scripts" "$PACKAGE_ROOT/tests"
"$PYTHON_BIN" "$PACKAGE_ROOT/tests/test_manifest.py"
"$PYTHON_BIN" "$PACKAGE_ROOT/tests/test_static_contract.py"
"$PYTHON_BIN" "$PACKAGE_ROOT/tests/test_prepare_logic.py"
"$PYTHON_BIN" "$PACKAGE_ROOT/tests/test_v21_architecture.py"
echo "ALL_NON_CUDA_LOCAL_TESTS_PASS"
echo "CUDA_SMOKE_REQUIRES_L40_AND_IS_RUN_BY_scripts/submit_smoke.sh"
