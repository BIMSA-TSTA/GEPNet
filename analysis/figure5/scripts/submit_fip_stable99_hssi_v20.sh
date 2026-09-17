#!/bin/bash
# Corrected CPU-only stable>=0.99 filter. Final plotting is a separate step.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fig5_fip_stable99_hssi_v20}"
mkdir -p "$FIG5_LOGDIR"

"$PYTHON_BIN" - "$FIG5_ROOT" <<'PY'
from pathlib import Path
import json, sys

root = Path(sys.argv[1])
branch = root / "results/fip_hgr/all_snp_factor_hssi_global_label_top1_v19"
required = [
    branch / "HSSI_audit.json",
    branch / "high_stable_scope_top1.json",
    branch / "observed_bootstrap_summary_top1.npz",
    branch / "High_Stable_tested_cells.csv",
    branch / "top50_all_snp_IH_heatmap_signed.csv",
    root / "results/fip_hgr/gradient_shap_genomewide_scores.csv",
    root / "results/fip_hgr/environment_gradient_shap_scores_v17.csv",
    root / "results/fip_hgr/environment_gradient_shap_audit_v17.json",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit("missing reviewed v19 inputs:\n" + "\n".join(missing))
audit = json.loads((branch / "HSSI_audit.json").read_text())
expected = {
    "revision": "2026-09-01-fip-top1-hssi-strict-threshold-v19",
    "status": "PASS",
    "strength_n_cells": 8912,
}
bad = {key: (audit.get(key), value) for key, value in expected.items() if audit.get(key) != value}
if bad:
    raise SystemExit(f"reviewed v19 result changed: {bad}")
if int(audit.get("permutation_tested_n_cells", 0)) <= 0 or int(audit.get("n_candidates", -1)) < 0:
    raise SystemExit("v19 source contains invalid dynamic cell counts")
print("Reviewed v19 top-1% bootstrap frequencies and R=100 p-values are available.")
print("Correcting Stable from >=95/100 to >=99/100; no expensive analysis is rerun.")
PY

JOB=$(sbatch --parsable \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --output="$FIG5_LOGDIR/stable99_%j.out" \
  --error="$FIG5_LOGDIR/stable99_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v20_fip_stable99_hssi.slurm")
JOB=${JOB%%;*}

cat <<EOF
FIP corrected Stable>=99/100 HSSI submitted: $JOB

CPU only; no GPU is requested.
No model, SHAP, IH, bootstrap, or permutation is recomputed.

Monitor:
  squeue -j $JOB
  tail -F "$FIG5_LOGDIR/stable99_${JOB}.out"
EOF
