# FIP component ablation

This directory documents the eight controlled FIP component-removal
experiments used to assess the contribution of the GEPNet branches and
environment pathways.

The complete model is not retrained inside an ablation run. Each reduced model
is trained from scratch with the same frozen data split, training-only
association weights, architecture settings, seed and checkpoint rule as the
complete model.

## Variants

- `NO_ENV_HEAD`: remove the standalone environment prediction head.
- `NO_CA_ENT`: remove cross-attention and the environment-token pathway.
- `NO_G`: remove the SNP main-effect branch.
- `NO_GXE`: remove the SNP-by-environment branch.
- `NO_D`: remove the dominance branch.
- `NO_H`: remove the heterozygosity token branch and global residual.
- `NO_G_GXE`: remove the SNP main-effect and SNP-by-environment branches.
- `NO_D_H`: remove both dominance and heterozygosity components.

## Loss and model selection

The reported controlled ablations use `lambda=0.75`, corresponding to PCC
weight `1.5` and MSE weight `0.5`. This is one member of the same six-candidate
paired grid used by the main workflow. Fixing the selected loss recipe across
component removals isolates architecture effects rather than retuning the loss
for each reduced model.

Checkpoints are selected by validation MacroPCC. Held-out test observations
are not used for loss or checkpoint selection.

## Run one task

```bash
python workflows/08_run_fip_ablation.py \
  --task-id 10 \
  --component-ablation NO_GXE \
  --device cuda \
  --dry-run
```

Remove `--dry-run` to train. Add `--smoke` for a two-epoch pipeline check.
Repeat over the eight variants and the released FIP task IDs for the complete
ablation analysis.

Generate the complete run manifest with:

```bash
python analysis/ablation/create_run_manifest.py
```

The resulting CSV contains one row for every released FIP task and each of the
eight variants. Its `run_id`, `task_id` and `component_ablation` columns can be
used directly by a local loop or a scheduler array.

## Summarize

```bash
python analysis/ablation/summarize_ablation.py \
  --results-root results/ablation \
  --output results/ablation/ablation_summary.csv
```

Large checkpoints, predictions and logs are intentionally not redistributed.
