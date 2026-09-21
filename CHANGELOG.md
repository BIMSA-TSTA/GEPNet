# Changelog

All notable changes to the public GEPNet software release are documented here.

## 1.2.0 - 2026-09-17

- Unified the FIP and G2F reproducibility workflows in one installable package.
- Added the formal G2F GEPNet workflow for 427,478 SNPs and 55 environment_holdout/joint_holdout tasks.
- Retained the supplementary G2F LD16,815 workflow.
- Included released FIP and G2F split definitions and selected Figure 4 and
  Figure 5 analysis workflows.
- Added the six paired FIP loss-search candidates described in the Methods.
- Added explicit full-SNP resource-path configuration for portable G2F runs.
- Added package, split-integrity and static scientific-contract checks.
- Added eight controlled FIP component-ablation variants using the same
  validation-selected loss and checkpoint contract as the complete model.
- Excluded baseline comparisons, external-model implementations, large
  model-ready inputs, trained checkpoints and generated results.
