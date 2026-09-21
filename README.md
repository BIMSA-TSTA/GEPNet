# GEPNet

GEPNet is an installable research package for genotype-by-environment
prediction and interpretation with the FIP and G2F datasets.

Repository: https://github.com/BIMSA-TSTA/GEPNet

## Included workflows

- FIP input preparation, split audit, training-only association weights,
  loss-weight search, model training and held-out evaluation.
- G2F training with the complete 427,478-SNP input.
- G2F training with the supplementary 16,815-SNP LD panel.
- Reproducible split definitions generated with seed 3407.
- Eight controlled FIP component-ablation variants.
- Selected variance-component and interpretability workflows for the paper.

External-model comparison implementations remain outside the public package;
the FIP component-ablation workflow is included.

The authoritative installable training implementation is under `src/gepnet/`.
The obsolete preprocessing/training reference directory was removed to prevent
conflicting loss definitions. Self-contained workflow mirrors are retained only
where needed for HPC batch submission and are checked against the same loss
contract.

## Installation

```bash
python -m pip install .
gepnet-info
```

For editable development installation, use `python -m pip install -e .`.

## Loss-weight search

All released training applications use the same six paired candidates:

```text
lambda = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]
PCC weight = 2 * lambda
MSE weight = 2 * (1 - lambda)
```

These are six paired combinations, not a Cartesian product. Candidate models
are selected by validation MacroPCC. Held-out test data are not used for loss
selection or checkpoint selection.

## FIP workflow

Run the numbered scripts in order:

```bash
python workflows/01_import_fip_data.py --help
python workflows/02_audit_fip_splits.py
python workflows/03_preflight_fip.py --help
python workflows/04_compute_association_weights.py --help
python workflows/05_search_loss_weights.py --task-id 10 --dry-run
python workflows/06_train_and_test_gepnet.py --task-id 10 --mode search --device cuda
python workflows/07_summarize_gepnet_metrics.py --mode search --summarize
python workflows/08_run_fip_ablation.py --help
```

Association weights are calculated from training records only. Mini-batches
are randomly shuffled during training.

The ablation workflow removes one specified component or component pair while
retaining the same frozen split, training-only priors, loss recipe and
validation checkpoint rule. See `analysis/ablation/README.md`.

## G2F workflow

The complete-SNP and LD-panel training entry points are:

```bash
gepnet-g2f-full --help
gepnet-g2f-ld --help
gepnet-g2f-search --help
```

Use `gepnet-g2f-search --runner full` for the 427,478-SNP input or
`gepnet-g2f-search --runner ld` for the 16,815-SNP panel. Pass the ordinary
single-task training arguments after the search arguments. The search command
runs the six validation-only candidates and can evaluate the selected model
once with `--run-final`.

Standalone workflow sources are also available under
`workflows/g2f_full427478/` and `workflows/g2f_ld16815/`.

## Data and analyses

- `data/` contains released split definitions and indices.
- `analysis/figure4/` contains the variance-component and plotting scripts.
- `analysis/ablation/` documents and summarizes the FIP component ablations.
- `analysis/figure5/` contains the selected FIP interpretability workflow.
- `analysis/figure5_g2f/` contains the selected G2F interpretability workflow.

Most files in the repository are fixed split CSV/JSON files under `data/`.
They are retained because they define the exact train, validation and test
membership used for reproducibility; they are not duplicate model code.

Large genotype matrices, phenotype records, environmental measurements,
trained checkpoints and derived predictions are not redistributed. Required
inputs are described in `DATA_REQUIREMENTS.md`.

## Citation and license

Citation metadata are provided in `CITATION.cff`. GEPNet is released under the
MIT License; copyright © 2026 BIMSA-TSTA.
