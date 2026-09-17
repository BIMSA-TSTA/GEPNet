# FIP Figure 4 variance composition and predictability code

This directory contains only the FIP variance-component calculation and the
two requested FIP plotting scripts. It does not include G2F, baseline-model
comparisons, or the Figure 4 ablation workflow.

## Current files

| File | Role | Main output |
| --- | --- | --- |
| `compute_figure4_variance_components.R` | Compute G, E, G×E and residual variance components for the five FIP traits | `variance_components_fip5.csv` |
| `plot_figure4_panel_c_variance_composition.py` | Draw the FIP variance-composition panel | `figure4_variance_composition_fip.png/pdf` |
| `plot_figure4_panel_d_predictability.py` | Draw the FIP GEPNet predictability panel | `figure4_predictability_fip.png/pdf` |

## Reproduction order

```bash
Rscript compute_figure4_variance_components.R
python plot_figure4_panel_c_variance_composition.py \
  --variance-csv /path/to/variance_components_fip5.csv \
  --output-dir /path/to/output
python plot_figure4_panel_d_predictability.py \
  --variance-csv /path/to/variance_components_fip5.csv \
  --metrics-dir /path/to/fip/metric_tables \
  --output-dir /path/to/output
```

Update `OUT_DIR`, `FIP_PLOT_FILE`, and `HGR_FILE` near the top of the R script
for the execution environment before running it. The Python plotting scripts
take paths as command-line arguments.
