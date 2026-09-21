#!/bin/bash
# Stage 2: R=100 global-label nulls, at most four L40 GPUs, then finalize.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fig5_fip_global_label_hssi}"
mkdir -p "$FIG5_LOGDIR"

"$PYTHON_BIN" - "$FIG5_ROOT" <<'PY'
from pathlib import Path
import json, sys
root = Path(sys.argv[1])
branch = root / "results/fip_hgr/all_snp_factor_hssi_global_label_v16"
pilot = branch / "permutation/permutation_000.json"
preflight = branch / "preflight.json"
if not preflight.is_file() or json.loads(preflight.read_text()).get("status") != "PASS":
    raise SystemExit("v16 preflight PASS is missing")
if not pilot.is_file():
    raise SystemExit(f"global-label replicate-0 pilot is missing: {pilot}")
audit = json.loads(pilot.read_text())
if (
    audit.get("status") != "PASS"
    or audit.get("randomization") != "global phenotype permutation across all 1,048 records"
    or audit.get("environment_holdout_joint_holdout_split_used") is not False
):
    raise SystemExit("global-label replicate-0 pilot did not pass its audit")
print("Global-label pilot PASS")
print("training minutes:", audit["training_elapsed_seconds"] / 60.0)
print("IH minutes:", audit["ih_elapsed_seconds"] / 60.0)
print("estimated four-GPU wall hours:", audit["total_elapsed_seconds"] * 100 / 4 / 3600)
PY

PERM=$(sbatch --parsable \
  --array=0-99%4 \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --output="$FIG5_LOGDIR/permutation_%A_%a.out" \
  --error="$FIG5_LOGDIR/permutation_%A_%a.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/fip_global_permutation.slurm")
PERM=${PERM%%;*}
FINAL=$(sbatch --parsable \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --dependency="afterok:$PERM" \
  --output="$FIG5_LOGDIR/finalize_%j.out" \
  --error="$FIG5_LOGDIR/finalize_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/fip_global_finalize.slurm")
FINAL=${FINAL%%;*}
cat <<EOF
FIP global-label permutations: $PERM (0-99%4; maximum four L40 GPUs)
Finalize:                      $FINAL
Replicate 0 is reused; it is not recomputed.
Nodes 04/05 are excluded from every job.
No environment_holdout/joint_holdout split is used; all 1,048 records enter every fixed-epoch refit.
EOF
