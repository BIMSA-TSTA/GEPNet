# Packaging change audit

## Scientific workflow

- FIP and G2F use six paired loss candidates.
- The candidate values are `0.50, 0.60, 0.70, 0.75, 0.80, 0.90`.
- PCC weight is `2 * lambda`; MSE weight is `2 * (1 - lambda)`.
- Candidate and checkpoint selection use validation MacroPCC.
- Held-out test observations are not used for model selection.
- Association weights are calculated from training records only.
- Split membership and the released figure calculations are retained.

## Public-package organization

- Internal experiment labels were replaced by descriptive workflow names.
- The duplicated legacy preprocessing/training reference directory was removed;
  preprocessing and training are exposed through the maintained package code.
- Version suffixes were removed from public analysis and architecture filenames.
- FIP, complete-SNP G2F and LD-panel G2F training entry points are included.
- The G2F trainer now accepts both paired loss weights and supports
  validation-only search trials.
- Large model-ready inputs and outputs remain external to the repository.
- Eight controlled FIP component-ablation variants are included and reuse the
  authoritative package trainer; external-model comparisons are not included.
