# GEPNet (v1.2.0)

**GEPNet: GWAS-informed deep learning for cross-environment genomic prediction and interpretation of genotype-by-environment interactions**

MIT License (see `LICENSE`). Third-party data sources are listed in `DATA_SOURCES.tsv`.

## Contents

- `software/GEPNet-1.2.0/` — Installable Python package (`src/gepnet/`, configs, tests).
- `data/` — Processed phenotypes, environmental covariates, FIP and GABI genotypes, manifests, and compact fixed splits (`data/FIP/fip_splits.csv`, `data/GABI/gabi_splits.csv`, `data/G2F/g2f_splits_55.npz`).
- `workflows/` — Data preparation, train-only GWAS and G×E weighting, validation-only loss-weight search, model training, benchmarks, and variance-component scripts.
- `analysis/` — GradientSHAP/Integrated Hessians interpretability calibration (`05_interpretability/`) and simulation validation (`06_hss_ih_validation/`).
- `figures/` — Plotting scripts for main and supplementary figures.

## Quick Start

1. **Install GEPNet** (Python >= 3.10):
   ```sh
   python -m pip install ./software/GEPNet-1.2.0
   gepnet-info
   ```
2. **Reconstruct per-task split directories** (optional, for task-level scripts):
   ```sh
   python data/materialize_splits.py
   ```
3. **Add G2F maize genotype matrices** (for G2F workflows):
   Download `GEPNet_v1.2.0_G2F_Genotypes.zip` from the GitHub `v1.2.0` Release or Zenodo and extract it into the same parent directory so `data/G2F/genotype/full427478/` and `data/G2F/genotype/ld16815/` are placed under `data/G2F/genotype/`.

## Integrity Verification

```sh
shasum -a 256 -c SHA256SUMS.txt
```
