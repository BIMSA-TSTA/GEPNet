# Provenance and curation changes

Source archive:

- `GEPNet_Fig5_current_code_20260915.tar.gz`
- SHA-256: `0ef894b5577347693bd2719edab81346403aa2c4d2a81d2c4470a8b3de688971`

Final plot source supplied separately:

- `plot_fip_fig5_final_v43.py`
- SHA-256: `62aaedcb3b8f4a6335ceedf59ed2b99d8150aa46434a467bb91f4300f55d7c22`
- This was byte-identical to the v43 file in the source archive before curation.

The source tree was reduced from 322 non-cache files (4.2 MiB) to 84 files
before this note and checksum manifest were added (about 1.1 MiB).

Scientific settings retained:

- seed 3407;
- 128-genotype GradientSHAP/background-IH background;
- 200 GradientSHAP samples;
- 25-point Integrated Hessians;
- FIP all-SNP 16,815 × 53 HSSI lattice;
- exact High top 1%, Stable ≥99/100, global-label cellwise p<0.01;
- final Figure 5D candidate orders 1, 3, 5 and 8.

Portability/correctness edits in the curated package:

1. Removed server-absolute paths from active FIP entry points and wrappers.
2. Used the package-local wheat preprocessing functions instead of importing
   an unbundled server module.
3. Reused one architecture copy instead of two byte-identical directories.
4. Made v16 null refits read the selected Methods-grid loss coefficients and
   raw dosage path from the primary refit's audited outputs.
5. Replaced result-specific v16/v19 candidate-count assertions with structural
   contracts so a legitimate new grid-selected refit is not rejected merely
   because its candidate count differs.
6. Extracted an environment-map-only utility from v27; it avoids calculating
   the unused 768-pair record-IH tensor.
7. Added a G×E-only v37 assembler; it avoids the unused record-level
   first-order candidate gallery.
8. Removed intermediate/obsolete plotting jobs. The only final plotter is v43
   (internal output revision v44).

No manuscript text or reported result was edited. No full-data/GPU rerun was
performed during curation. PyTorch-dependent numerical tests require the
project environment and remain for server-side execution.
