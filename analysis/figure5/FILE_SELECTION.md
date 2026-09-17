# File selection rationale

## Retained

| Group | Retained role |
|---|---|
| `prepare_fip_full.py`, `train_fip_hgr.py` | full-data explanatory refit and null-model refits |
| `shap_gradient_attribution.py`, `environment_gradient_shap_v17.py` | Figure 5A/B calculation |
| `factor_ih.py`, `fip_allsnp_hssi_v15.py`, `fip_global_label_hssi_v16.py`, `fip_top1_hssi_v19.py`, `fip_top1_stable99_hssi_v20.py` | Figure 5C observed IH, bootstrap, global-label permutation and final thresholds |
| `fip_biocandidate_v21.py` | creates the gene-annotated strict-HSS table used by panel D; its DML modes are not invoked |
| v35/v37 background-IH exporters | Figure 5D calculation |
| `export_fip_environment_map.py` | map-only extraction replacing the unused v27 record-IH branch |
| `assemble_fip_fig5d_gxe_v37.py` | merges only the G×E record tables needed by final panel D |
| `plot_fip_fig5_final_v43.py` | sole final Figure 5 plotter |
| minimal FIP vendor files | exact model construction/training dependencies |

## Deliberately excluded

- all standalone `g2f_*` source, configuration, scripts and SLURM jobs; a few
  dormant G2F branches remain inside shared model/attribution modules retained
  byte-for-byte for FIP compatibility, but the public CLIs accept FIP only;
- all DML estimation, p-value recalculation and DML plotting code;
- historical HSSI v12-v14 and obsolete top-100 branches;
- final plot revisions v39-v42 and all teacher/explainable/lollipop drafts;
- the v32/v33/v37 record-level first-order candidate-gallery exporters;
- the v27 768-pair record-IH, evidence-query, dependence-ranking and dependence-plot branch;
- generic network, Integrated Gradients and unrelated core-figure plotters;
- duplicate byte-identical architecture files formerly under
  `vendor/g2f_trainer/v15_architecture/`; the required prior-weight helper was
  retained under the clearer name `vendor/fip_prior_weights.py`.

The two new small utilities do not change a scientific calculation. They
extract the environment-map operation and G×E table merge from larger scripts
that also performed outputs unused by the final Figure 5.
