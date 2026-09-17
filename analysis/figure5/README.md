# GEPNet Figure 5 — minimal FIP reproducibility code

This directory contains only the FIP-HGR computation needed for the current
main Figure 5 (panels A-D). It removes the G2F supplementary branch, DML,
historical HSSI implementations, old plotting revisions and the unused
record-level first-order candidate gallery.

## Scope

| Panel | Quantity | Main output |
|---|---|---|
| A | genome-wide SNP GradientSHAP | `results/fip_hgr/gradient_shap_genomewide_scores.csv` |
| B | environment GradientSHAP | `results/fip_hgr/environment_gradient_shap_scores_v17.csv` |
| C | all 16,815 SNP × 53-factor HSSI; top 1%, Stable ≥99/100, global-label cellwise p<0.01 | `results/fip_hgr/all_snp_factor_hssi_global_label_top1_stable99_v20/` |
| D | record-level background Integrated Hessians for the locked G×E examples | `results/fip_hgr/fig5_candidate_gallery_v37/FIP_Fig5D_10_GxE_record_values_background128_v37.csv.gz` |

The final plotting entry is `src/plot_fip_fig5_final_v43.py`. Its internal
revision and output basename are v44; the supplied source filename remains
v43 for provenance.

Raw data, trained checkpoints and computed result tables are not included.
They must be generated or staged at the paths described below.

## Loss-grid contract

The Methods grid is locked in `config/grid_search.json`:

```text
lambda = 0.50, 0.60, 0.70, 0.75, 0.80, 0.90
pcc_loss_weight = 2 * lambda
mse_loss_weight = 2 * (1 - lambda)
selection metric = validation MacroPCC
```

Run that grid in the main FIP training package first. Set
`FIP_LOSS_LAMBDA` to the winning value when creating the full-data Figure 5
refit. The v16 permutation code reads the loss coefficients from the main
refit's `assembly.json`, so every null refit uses the same selected loss.

If a new grid winner changes the HSSI candidate set, the supplied v35/v37
biological candidate configuration must be reviewed again. The preflight
scripts intentionally stop when an old locked pair is no longer a strict-HSS
candidate.

## Environment

```bash
export FIG5_ROOT=$PWD
export PYTHON_BIN=/path/to/conda/env/bin/python
python -m pip install -r requirements.txt
```

The SLURM files contain the original cluster partition and node exclusions.
Edit only these scheduler directives when moving to another cluster.

## Run order

### 1. Prepare and refit the FIP model

Set the five raw-input paths and the validation-MacroPCC grid winner:

```bash
export FIP_MASTER=/path/to/training_master_height_max_growth_rate.csv
export FIP_DOSAGE_NPZ=/path/to/genotype_allele2_count.npz
export FIP_SNP_INDEX=/path/to/snp_index.csv
export FIP_ENV_CSV=/path/to/environment_features_raw.csv
export FIP_ENV_SCHEMA=/path/to/environment_feature_schema.json
export FIP_LOSS_LAMBDA=0.75  # example only: use the actual grid winner

bash scripts/submit_fip_prepare_train.sh
```

Preparation checks the locked 1,048-record, 308-material, 7-environment and
16,815-SNP FIP profile. Training uses all records for a fixed 60 epochs; no
validation/test checkpoint selection is performed in this explanatory refit.

### 2. Compute panels A and B

```bash
bash scripts/submit_fip_attributions.sh
```

Both attribution jobs require CUDA. Panel A first runs the endpoint prediction
fidelity check.

### 3. Compute panel C

Run each guarded stage only after the previous stage has completed and its
audit is `PASS`:

```bash
bash scripts/submit_fip_allsnp_pilot_v15.sh
bash scripts/submit_fip_allsnp_observed_v15.sh
bash scripts/submit_fip_global_label_pilot_v16.sh
bash scripts/submit_fip_global_label_permutations_v16.sh
bash scripts/submit_fip_top1_hssi_v19.sh
bash scripts/submit_fip_stable99_hssi_v20.sh
```

The v15 stage supplies observed all-SNP IH and material-bootstrap scope; the
formal p-values used downstream are the v16 global-label permutations. V19
recomputes exact top-1% bootstrap membership, and v20 applies Stable ≥99/100.

### 4. Create annotation input for panel D

Only the `shortlist`/gene-annotation output is required; DML is not run.

```bash
export WHEAT_GENE_ANNOTATION=/path/to/IWGSC_gene_annotation.gff3
# Optional if the SNP index lacks usable physical coordinates:
export WHEAT_MARKER_MAP=/path/to/marker_map.csv
bash scripts/run_fip_biocandidate_shortlist_v21.sh
```

Then create the seven-environment value map without computing the unused v27
768-pair record-IH tensor:

```bash
bash scripts/export_fip_environment_map.sh
```

### 5. Compute panel D

First compute the four v35 pairs, then the six incremental v37 G×E pairs and
merge the ten-pair record table:

```bash
bash scripts/submit_fip_fig5d_background128_v35.sh
# after the v35 job is COMPLETED:
bash scripts/submit_fip_fig5d_v37_gxe.sh
```

The final figure displays locked candidate orders 1, 3, 5 and 8. The ten-pair
table is retained because it is the audited candidate-gallery source from
which those four were fixed. The unused first-order gallery is not computed.

### 6. Draw the final figure

```bash
bash scripts/plot_final_figure5.sh
```

Expected outputs are PNG, SVG and PDF below the v20 results directory, plus a
JSON plotting audit.

## Validation

```bash
bash tests/validate_minimal_package.sh
```

This performs Python syntax compilation, Bash syntax checks and package-scope
contracts. Full numerical validation needs the locked data, checkpoint and GPU.

## Important interpretation limits

- GradientSHAP and Integrated Hessians are model-attribution quantities, not
  causal effects.
- The global-label p-values are cellwise empirical screening p-values; no maxT
  or FWER claim is made.
- Gene/literature annotation is downstream biological interpretation and does
  not alter HSSI selection.
- This package reproduces FIP main Figure 5 only. G2F interpretability belongs
  to Supplementary Figure S5 and is intentionally excluded.
