# GEPNet

Unified installable Python package and ordered reproducibility workflows for
the FIP and G2F analyses.

Repository: https://github.com/BIMSA-TSTA/GEPNet

The main released paths are:

- FIP training, held-out evaluation, Figure 4 and Figure 5;
- formal G2F V21 training on all 427,478 SNPs across 55 five-trait M2/M3 tasks;
- the G2F LD16,815 same-panel workflow as a supplementary analysis;
- the selected G2F Figure 5 interpretability workflow.

The repository reports GEPNet's own held-out metrics. Baseline models, V18,
V25, component ablations and external-model comparison workflows are excluded.

## Installation

```bash
python -m pip install -e .
gepnet-info
```

The regular installation is:

```bash
python -m pip install .
```

## FIP workflow

```bash
python workflows/01_import_fip_data.py --help
python workflows/02_audit_fip_splits.py
python workflows/03_preflight_fip.py --help
python workflows/04_compute_association_weights.py --help
python workflows/05_search_loss_weights.py --task-id 146 --dry-run
python workflows/06_train_and_test_gepnet.py --task-id 146 --mode search --device cuda
python workflows/07_summarize_gepnet_metrics.py --mode search --summarize
```

The FIP loss search contains exactly six paired candidates:
`lambda = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]`,
`PCC weight = 2*lambda`, and `MSE weight = 2*(1-lambda)`. It is not a Cartesian
product. FIP mini-batches retain ordinary random shuffling. The supplied
GWAS/G×E implementation is unchanged; its continuous outputs guide the model
and are not presented as confirmatory locus-level G×E significance tests.

## Formal G2F full-SNP workflow

The manuscript-scale G2F path is under `workflows/g2f_full427478/`:

```bash
cd workflows/g2f_full427478
python tests/static_validation.py
python scripts/prepare.py --help
python scripts/preflight.py --help
SNP_ROOT=/path/to/snp_all bash scripts/submit_all.sh
```

Its locked contract is:

- `V21_RES_GQ_EKV` / `V21-Dosage-V15ResidualCA-EnvHead-FixedDH`;
- 427,478 SNPs from `snp_all`;
- traits GY, PH, FT, GTW and GM;
- 50 M2 and 5 M3 tasks, seed 3407;
- `1.5 * MacroPCCLoss + 0.5 * MSE`;
- checkpoint selection by validation MacroPCC;
- environment-balanced sampling, batch size 128, at most 60 epochs, patience 7.

The installable single-task entry point is:

```bash
gepnet-g2f-full --train-csv /path/to/train.csv --snp-root /path/to/snp_all [training options]
```

Historical raw metrics can retain an obsolete base-trainer `model` string.
The authoritative identifiers are `formal_variant`, `model_name`, and
`architecture_audit`, which are written by the V21 wrapper.

## Supplementary G2F LD16,815 workflow

The locked LD-panel workflow remains under `workflows/g2f_ld16815/` and is
available through:

```bash
gepnet-g2f-ld --help
```

It uses the supplied fixed objective `1.5 * MacroPCCLoss + 0.5 * MSE`. The FIP
six-value loss search is not applied to either G2F workflow.

## Data and figures

- `data/` contains the released FIP split files.
- `data/g2f/` contains the G2F seed-3407 split indices and specification.
- `analysis/figure4/` contains FIP variance-component and plotting scripts.
- `analysis/figure5/` contains the selected FIP Figure 5 workflow.
- `analysis/figure5_g2f/` contains the selected G2F Figure 5 v38/v40 workflow.

Large genotype memmaps, phenotype/environment tables, train-only prior arrays,
predictions and checkpoints are not embedded in the repository. See
`MISSING_EXTERNAL_INPUTS.md`.

Package conversion changes imports, resource discovery, entry points and
workflow organization only. The supplied scientific equations, architecture,
sampling rules, split membership and association calculations are retained.

## Citation

If you use this software, cite the associated article and the archived software
release. Citation metadata are provided in `CITATION.cff`; the Zenodo DOI will
be added after deposition.

## License

Copyright (c) 2026 BIMSA-TSTA. Released under the MIT License; see `LICENSE`.

Redistribution rights for study data and bundled sources should be considered
separately from the software license.
