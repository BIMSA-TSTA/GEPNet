# External materials

The repository contains executable FIP and G2F code and released split files,
but intentionally excludes large study artifacts.

Formal execution may require:

- FIP and G2F model-ready genotype memmaps;
- phenotype and environmental-covariate tables referenced by task manifests;
- full-SNP normalization vectors and SNP metadata;
- task-specific train-only G and G×E Fast-EMMAX prior arrays;
- the locked LD16,815 panel for the supplementary workflow;
- trained checkpoints for Figure 5 attribution reproduction;
- a compatible PyTorch/CUDA environment for formal training and attribution.

The full-SNP G2F training entry point itself is included. The corresponding
large data are not redistributed.
