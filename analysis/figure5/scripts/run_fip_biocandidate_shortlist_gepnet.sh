#!/bin/bash
# Build the annotation/literature review set.  No HSSI result is changed.
set -euo pipefail
PACKAGE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FIG5_ROOT="${FIG5_ROOT:-$PACKAGE_ROOT}"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${WHEAT_GENE_ANNOTATION:?Set WHEAT_GENE_ANNOTATION to an IWGSC gene GFF3/interval table}"

WHEAT_MARKER_ASSEMBLY="${WHEAT_MARKER_ASSEMBLY:-IWGSC_RefSeq_v1.0}"
WHEAT_GENE_ASSEMBLY="${WHEAT_GENE_ASSEMBLY:-IWGSC_RefSeq_v1.0}"

ARGS=(
  shortlist
  --root "$FIG5_ROOT"
  --gene-annotation "$WHEAT_GENE_ANNOTATION"
  --marker-assembly "$WHEAT_MARKER_ASSEMBLY"
  --gene-assembly "$WHEAT_GENE_ASSEMBLY"
  --shortlist-n 15
)
if [ -n "${WHEAT_MARKER_MAP:-}" ]; then
  ARGS+=(--marker-map "$WHEAT_MARKER_MAP")
fi

"$PYTHON_BIN" "$FIG5_ROOT/src/fip_biocandidate_gepnet.py" "${ARGS[@]}"

cat <<EOF

Shortlist ready:
  $FIG5_ROOT/results/fip_hgr/biocandidate_dml_gepnet/biological_shortlist_for_review.csv

Evidence form to review manually:
  $FIG5_ROOT/results/fip_hgr/biocandidate_dml_gepnet/literature_evidence_template.csv

Optional Europe PMC metadata search (search hits are not automatically verified):
  "$PYTHON_BIN" "$FIG5_ROOT/src/fip_biocandidate_gepnet.py" literature --root "$FIG5_ROOT"
EOF
