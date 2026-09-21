# G2F full-GEPNet workflow on the locked LD16,815 panel

This directory contains the supplied five-trait G2F workflow for 55 frozen
seed-3407 tasks: 50 environment_holdout tasks and 5 strict joint_holdout tasks covering GY, PH, FT, GTW and
GM. It trains the full GEPNet architecture, with no ablation.

The fixed supplied training contract is:

- 16,815 selected SNPs from a 427,478-SNP source panel;
- `paired PCC/MSE weights selected by validation MacroPCC`;
- batch size 128 and 16 samples per environment;
- at most 60 epochs, patience 5;
- checkpoint selection by validation MacroPCC.

Run locally available non-CUDA checks first:

```bash
bash tests/run_tests.sh
```

Then prepare, preflight, smoke-test and submit:

```bash
python scripts/prepare.py --help
python scripts/preflight.py --help
bash scripts/submit_smoke.sh
bash scripts/submit_all.sh
```

The comparison scripts from the source bundle are intentionally excluded. A
few internal manifest fields retain `GE-BiFormer` in their names because the
LD panel and task identities were originally frozen as a common panel; here
those fields serve only as panel/task provenance checks.

Large server data are not copied into this repository. See the repository-level
`DATA_REQUIREMENTS.md` for the exact execution boundary.
