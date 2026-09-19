# GEPNet v1.2.0

GEPNet v1.2.0 is the first public release of the GEPNet research software for genotype-by-environment prediction and interpretation.

The release provides a unified and installable codebase for analyses using the FIP and G2F datasets. Both applications follow a consistent workflow, with dataset-specific input preparation where required.

## Included

* Data preparation and input-validation workflows.
* Training-data-only GWAS and G×E association-weight calculation.
* Six-candidate paired loss-weight search.
* GEPNet model training, validation-based checkpoint selection, and held-out evaluation.
* Reproducible data-split definitions generated using seed 3407.
* Workflows supporting the reproduction of the reported variance-component and interpretability analyses.
* An installable Python package with command-line interfaces and documented workflow entry points.

## Verification

* Package building and clean installation were successfully tested.
* All installable-package contract tests passed.
* Data-split integrity and separation of training, validation, and test records were verified.
* Association weights are calculated using training data only.
* Held-out test data are not used for hyperparameter selection or checkpoint selection.

## External data

Large genotype matrices, phenotype records, environmental measurements, trained model checkpoints, and other derived outputs are not redistributed in this repository.

Users should obtain the source datasets from their respective providers and prepare them according to the instructions in `MISSING_EXTERNAL_INPUTS.md`.

## Installation

```bash
python -m pip install .
gepnet-info
```

GEPNet is released under the MIT License.

The archival DOI will be added after this GitHub release is deposited with Zenodo.
