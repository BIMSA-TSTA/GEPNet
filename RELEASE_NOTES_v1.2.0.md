# GEPNet v1.2.0

GEPNet v1.2.0 is the first unified public release of the GEPNet research
software for genotype-by-environment prediction and interpretation.

## Included

- Data preparation and input-validation workflows.
- Training-data-only GWAS and G×E association-weight calculation.
- Six-candidate paired loss-weight search for FIP and G2F training.
- GEPNet model training, validation-based checkpoint selection and held-out
  evaluation.
- Eight controlled FIP component-ablation variants and a summary workflow.
- Reproducible FIP and G2F split definitions generated using seed 3407.
- Workflows supporting the reported variance-component and interpretability
  analyses.
- An installable Python package with documented command-line entry points.

## Loss-search contract

The candidate values are `lambda = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]`.
For each candidate, the PCC weight is `2 * lambda` and the MSE weight is
`2 * (1 - lambda)`. This produces six paired candidates, not a Cartesian
product. Selection uses validation MacroPCC, without using held-out test data.

## Verification

- Package source compilation and clean installation were tested.
- Installable-package contract tests cover all training entry points.
- Split integrity and train/validation/test separation are checked.
- Public filenames and documentation use descriptive workflow names rather
  than internal experiment labels.

## External data

Large genotype matrices, phenotype records, environmental measurements,
trained checkpoints and other derived outputs are not redistributed. Required
inputs and expected layouts are described in `DATA_REQUIREMENTS.md`.

GEPNet is released under the MIT License.
