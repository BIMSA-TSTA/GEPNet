#!/bin/bash
# Stage 2: all 1,048 observed records, then CPU material-bootstrap scope lock.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fig5_fip_allsnp_hssi_v15}"
mkdir -p "$FIG5_LOGDIR" "$FIG5_ROOT/logs"

"$PYTHON_BIN" - "$FIG5_ROOT" <<'PY'
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
path = root / "results/fip_hgr/all_snp_factor_hssi_sensitivity_v15/all_snp_batch_benchmark.json"
if not path.is_file():
    raise SystemExit(f"missing all-SNP benchmark: {path}")
payload = json.loads(path.read_text())
if payload.get("status") != "PASS":
    raise SystemExit(f"all-SNP benchmark did not pass: {path}")
print("All-SNP benchmark PASS; selected batch:", payload["selected_batch_size"])
print("Estimated observed-IH hours:", payload["estimated_full_IH_hours_from_selected_rate"])
PY

OBS=$(sbatch --parsable \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --output="$FIG5_LOGDIR/observed_%j.out" \
  --error="$FIG5_LOGDIR/observed_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v15_fip_allsnp_observed.slurm")
OBS=${OBS%%;*}
BOOT=$(sbatch --parsable \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --dependency="afterok:$OBS" \
  --output="$FIG5_LOGDIR/bootstrap_lock_%j.out" \
  --error="$FIG5_LOGDIR/bootstrap_lock_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v15_fip_allsnp_bootstrap_lock.slurm")
BOOT=${BOOT%%;*}
cat <<EOF
FIP all-SNP observed IH:       $OBS
FIP all-SNP bootstrap + lock:  $BOOT
Do not submit 100 permutations until the locked-scope size and one null pilot are reviewed.
EOF
