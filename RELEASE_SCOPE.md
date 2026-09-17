# Release scope

Version 1.2.0 is the unified FIP and G2F GEPNet release.

Included:

- complete released FIP workflow and frozen split files;
- formal full-SNP G2F V21 workflow for 427,478 SNPs and 55 M2/M3 tasks;
- supplementary G2F LD16,815 workflow;
- G2F five-trait seed-3407 split indices and specification;
- selected FIP Figure 4 and FIP/G2F Figure 5 workflows;
- installable commands for FIP, G2F full-SNP and G2F LD training;
- GEPNet-only held-out metric summaries.

Excluded:

- V18 and V25 controlled comparison models;
- component-ablation and baseline-model workflows;
- external-model comparison and comparison-plotting code;
- large genotype/phenotype inputs, prior arrays, predictions and checkpoints.

The formal G2F model is `V21_RES_GQ_EKV`. Server evidence confirmed 427,478
SNPs and 55 completed tasks. Historical raw metrics may retain an obsolete
base-trainer `model` label; the V21 wrapper's `model_name` and
`architecture_audit` fields are authoritative.
