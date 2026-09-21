# Code and Data Availability

The GEPNet source code and reproducibility workflows are publicly available at
[https://github.com/BIMSA-TSTA/GEPNet](https://github.com/BIMSA-TSTA/GEPNet).
The repository provides an installable Python package containing the FIP and
G2F data-preparation interfaces, fixed data-split definitions, training-only
GWAS and G×E association-weight calculations, six-candidate paired loss-weight
search, model training, validation-based checkpoint selection, held-out
evaluation, and the released variance-component and interpretability
workflows. The loss candidates use
`lambda = [0.50, 0.60, 0.70, 0.75, 0.80, 0.90]`, with PCC weight
`2 * lambda` and MSE weight `2 * (1 - lambda)`. Large genotype matrices,
phenotype records, environmental measurements, trained checkpoints,
prediction outputs and other derived data are not redistributed. Source data
should be obtained from the providers cited in the manuscript and prepared
according to the repository documentation.
