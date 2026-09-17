# G2F V21 full 427,478-SNP workflow

This is the formal five-trait G2F V21 training path selected from the supplied
`g2f_overall_final4_v15_v21_gqnores_eqnores_seed3407` source package.

Locked contract:

- model variant: `V21_RES_GQ_EKV`;
- model name: `V21-Dosage-V15ResidualCA-EnvHead-FixedDH`;
- full `snp_all` input with 427,478 SNPs;
- traits: GY, PH, FT, GTW and GM;
- 55 tasks: 50 M2 and 5 M3;
- seed 3407;
- loss: `1.5 * MacroPCCLoss + 0.5 * MSE`;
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

The workflow contains only GEPNet V21. V18, V25, baseline comparison,
ablation, and comparison-plotting code from the source package are excluded.
Large genotype memmaps, phenotype/environment tables, train-only Fast-EMMAX
priors, predictions and checkpoints remain external.

Historical raw metrics may retain the old trainer field
`model=V16-ConcatLinearFusion-DirectCA-NoEnvHead-FixedDH`. The authoritative
fields added by the V21 wrapper are `formal_variant`, `model_name`, and
`architecture_audit`; they identify the actual V21 architecture used.
