# G2F GEPNet full 427,478-SNP workflow

This is the formal five-trait G2F GEPNet training path selected from the supplied
`g2f_overall_final4_v15_gepnet_gqnores_eqnores_seed3407` source package.

Locked contract:

- model variant: `full_snp_gepnet`;
- model name: `GEPNet-Dosage-V15ResidualCA-EnvHead-FixedDH`;
- full `snp_all` input with 427,478 SNPs;
- traits: GY, PH, FT, GTW and GM;
- 55 tasks: 50 environment_holdout and 5 joint_holdout;
- seed 3407;
- loss: `paired PCC/MSE weights selected by validation MacroPCC`;
- checkpoint selection: validation MacroPCC;
- batch size 128, at most 60 epochs, patience 7;
- environment-balanced sampling inherited from the supplied trainer.

Run from this directory:

```bash
python tests/static_validation.py
python scripts/prepare.py --help
python scripts/preflight.py --help
SNP_ROOT=/path/to/snp_all bash scripts/submit_all.sh
SNP_ROOT=/path/to/snp_all bash scripts/submit_all.sh --submit
bash scripts/check_status.sh
```

The workflow contains only GEPNet GEPNet. GEPNet, GEPNet, baseline comparison,
ablation, and comparison-plotting code from the source package are excluded.
Large genotype memmaps, phenotype/environment tables, train-only Fast-EMMAX
priors, predictions and checkpoints remain external.

Historical raw metrics may retain the old trainer field
`model=V16-ConcatLinearFusion-DirectCA-NoEnvHead-FixedDH`. The authoritative
fields added by the GEPNet wrapper are `formal_variant`, `model_name`, and
`architecture_audit`; they identify the actual GEPNet architecture used.
