# Packaging change audit

## Scientific calculations retained

- FIP loss search remains the six paired lambda candidates.
- FIP sampling and GWAS/G×E calculations are unchanged.
- Formal G2F full-SNP training retains `1.5 * MacroPCCLoss + 0.5 * MSE`,
  environment-balanced sampling, full V21 architecture and validation-MacroPCC
  checkpoint selection.
- G2F LD16,815 retains its supplied fixed objective and sampling behavior.
- Split membership and Figure 4/Figure 5 calculations are unchanged.

## Organizational changes

- version updated to `gepnet-research 1.2.0`;
- formal G2F V21 modules added under `gepnet.g2f_full`;
- `gepnet-g2f-full` entry point added;
- full-SNP data location is exposed through `--snp-root`/`SNP_ROOT` instead of
  depending on the original server's absolute path;
- the 55-task full-SNP workflow was separated from the supplied Final4
  comparison package;
- V18, V25, baseline comparison and ablation code were excluded;
- canonical V21 metadata fields are written without changing historical raw
  metrics or scientific outputs.

The V21 scientific model and epoch modules are byte-identical to their supplied
formal full-SNP sources. The new wrappers change resource paths, select only
`V21_RES_GQ_EKV`, and organize GEPNet-only outputs.
