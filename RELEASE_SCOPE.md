# Release scope

GEPNet v1.2.0 is a unified FIP and G2F research-software release.

Included:

- FIP preparation, split audit, association weights, loss search, training and
  held-out evaluation;
- G2F training for the complete 427,478-SNP input;
- supplementary G2F training for the 16,815-SNP LD panel;
- fixed seed-3407 FIP and G2F split definitions;
- eight controlled FIP component-ablation variants;
- selected variance-component and interpretability workflows;
- installable command-line entry points and package tests.

Not included:

- baseline-model and external-model comparison workflows;
- large genotype matrices, phenotype and environment tables;
- trained checkpoints, prediction outputs and task-specific prior arrays.

The public workflow names describe their function and input panel rather than
internal experiment iterations.
