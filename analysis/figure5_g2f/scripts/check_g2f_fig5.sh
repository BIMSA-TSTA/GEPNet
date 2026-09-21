#!/bin/bash
set -euo pipefail
ROOT="${FIG5_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-/home/dcyang/.conda/envs/ge_dl/bin/python}"
if (($#)); then
  sacct -j "$(IFS=,; echo "$*")" --format=JobID,JobName,State,Elapsed,ExitCode
fi
OUT="$ROOT/results/g2f_ft/fig5_explainable_background128_v38"
SHAP_N=0
IH_N=0
if [[ -d "$OUT/gradientshap_shards" ]]; then
  SHAP_N=$(find "$OUT/gradientshap_shards" -maxdepth 1 -type f -name 'G2F_record_GradientSHAP_env_*_v38.csv.gz' | wc -l)
fi
if [[ -d "$OUT/ih_shards" ]]; then
  IH_N=$(find "$OUT/ih_shards" -maxdepth 1 -type f -name 'G2F_background_IH_env_*_v38.csv.gz' | wc -l)
fi
echo "GRADIENTSHAP_SHARDS=$SHAP_N/24"
echo "BACKGROUND_IH_SHARDS=$IH_N/24"
if [[ -s "$OUT/G2F_Fig5_v38_audit.json" ]]; then
  "$PYTHON_BIN" - "$OUT/G2F_Fig5_v38_audit.json" <<'PY'
import json,sys
p=json.load(open(sys.argv[1])); print("FINAL_STATUS="+str(p.get("status")))
print("MAIN_FIGURE="+str(p.get("outputs",{}).get("main")))
PY
else
  echo "FINAL_STATUS=NOT_YET_AVAILABLE"
fi
