#!/bin/bash
# CPU-only strict-threshold refinalization. Final plotting is a separate step.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
FIG5_LOGDIR="${FIG5_LOGDIR:-$FIG5_ROOT/logs/fig5_fip_top1_hssi_v19}"
mkdir -p "$FIG5_LOGDIR"

"$PYTHON_BIN" - "$FIG5_ROOT" <<'PY'
from pathlib import Path
import json, sys

root = Path(sys.argv[1])
base = root / "results/fip_hgr"
v15 = base / "all_snp_factor_hssi_sensitivity_v15"
v16 = base / "all_snp_factor_hssi_global_label_v16"
required = [
    v15 / "factor_IH_material_all_snps.npz",
    v15 / "top50_all_snp_IH_heatmap_signed.csv",
    v16 / "HSSI_audit.json",
    v16 / "High_Stable_tested_cells.csv",
    base / "gradient_shap_genomewide_scores.csv",
    base / "environment_gradient_shap_scores_v17.csv",
    base / "environment_gradient_shap_audit_v17.json",
]
missing = [str(path) for path in required if not path.is_file()]
if missing:
    raise SystemExit("missing reviewed source files:\n" + "\n".join(missing))
audit = json.loads((v16 / "HSSI_audit.json").read_text())
expected = {
    "revision": "2026-08-31-fip-global-label-hssi-v16",
    "status": "PASS",
    "permutation_replicates": 100,
}
bad = {key: (audit.get(key), value) for key, value in expected.items() if audit.get(key) != value}
if bad:
    raise SystemExit(f"reviewed v16 source audit changed: {bad}")
if int(audit.get("permutation_tested_n_cells", 0)) <= 0 or int(audit.get("n_candidates", -1)) < 0:
    raise SystemExit("v16 source contains invalid dynamic cell counts")
print("Reviewed all-SNP IH and R=100 global-label p-values are available.")
print("This run recomputes only top-1% bootstrap membership and CPU summaries/figures.")
PY

JOB=$(sbatch --parsable \
  --exclude=bup-prd-slc-04,bup-prd-slc-05 \
  --output="$FIG5_LOGDIR/top1_%j.out" \
  --error="$FIG5_LOGDIR/top1_%j.err" \
  --export=ALL,FIG5_ROOT="$FIG5_ROOT",PYTHON_BIN="$PYTHON_BIN" \
  "$FIG5_ROOT/slurm/v19_fip_top1_hssi.slurm")
JOB=${JOB%%;*}

cat <<EOF
FIP strict top-1% HSSI submitted: $JOB

CPU only; no GPU is requested.
Reused: model, GradientSHAP, observed all-SNP IH, and all 100 global-label permutations.
Recomputed: bootstrap top-1% membership and the strict candidate table.

Monitor:
  squeue -j $JOB
  tail -F "$FIG5_LOGDIR/top1_${JOB}.out"
EOF
