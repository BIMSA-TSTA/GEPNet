# G2F full-V21 workflow on the locked LD16,815 panel

This directory contains the supplied five-trait G2F workflow for 55 frozen
seed-3407 tasks: 50 M2 tasks and 5 strict M3 tasks covering GY, PH, FT, GTW and
GM. It trains the full V21 architecture, with no ablation.

The fixed supplied training contract is:

- 16,815 selected SNPs from a 427,478-SNP source panel;
- `1.5 * MacroPCCLoss + 0.5 * MSE`;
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
`MISSING_EXTERNAL_INPUTS.md` for the exact execution boundary.
