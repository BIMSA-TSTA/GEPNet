# GEPNet v1.2.0

This is the first unified public release of the GEPNet FIP and G2F research
software.

## Included

- FIP preprocessing interfaces, train-only GWAS/GxE weight calculation,
  six-candidate loss search, training and held-out evaluation.
- Formal G2F `V21_RES_GQ_EKV` training for the full 427,478-SNP input across
  five traits and 55 M2/M3 tasks.
- Supplementary G2F LD16,815 workflow.
- Fixed seed-3407 FIP and G2F split definitions.
- Selected FIP Figure 4 and FIP/G2F Figure 5 workflows.
- Installable Python package and command-line entry points.

## Verification

- Package build and clean installation passed.
- Four installable-package contract tests passed.
- The FIP frozen-split audit passed 3,593 checks across 120 tasks.
- The formal full-SNP G2F scientific source files were retained byte-for-byte.
- V18, V25, ablation and external-model comparison scripts are not included.

## External materials

Large genotype matrices, full phenotype/environment tables, task-specific
prior arrays, predictions and trained checkpoints are not redistributed. See
`MISSING_EXTERNAL_INPUTS.md` for the required external inputs.

## Installation

```bash
python -m pip install .
gepnet-info
```

The software is released under the MIT License. The archival DOI will be added
after the GitHub release is deposited with Zenodo.
