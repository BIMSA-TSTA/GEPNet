#!/usr/bin/env python3
"""Pure unit tests for the FIP global-label HSSI v16 contract."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fip_allsnp_hssi as v15
import fip_global_label_hssi as v16


def test_global_permutation() -> None:
    values = np.arange(24, dtype=np.float32)
    env = np.repeat(["E1", "E2", "E3"], 8)
    frame = pd.DataFrame({
        "sample_id": [f"S{i}" for i in range(len(values))],
        "material_id": [f"M{i}" for i in range(len(values))],
        "environment_id": env,
        "phenotype": values,
    })
    first, audit = v16.global_permutation_frame(frame, 3407)
    second, _ = v16.global_permutation_frame(frame, 3407)
    other, _ = v16.global_permutation_frame(frame, 3408)
    shuffled = first["phenotype"].to_numpy(dtype=np.float32)
    assert np.array_equal(shuffled, second["phenotype"].to_numpy(dtype=np.float32))
    assert not np.array_equal(shuffled, other["phenotype"].to_numpy(dtype=np.float32))
    assert np.array_equal(np.sort(shuffled), values)
    assert audit["overall_phenotype_multiset_preserved"] is True
    assert audit["environment_specific_distributions_preserved"] is False
    assert audit["environment_means_changed"] > 0
    # A global shuffle must not preserve every environment-specific value set.
    preserved = []
    for name in np.unique(env):
        mask = env == name
        preserved.append(np.array_equal(np.sort(values[mask]), np.sort(shuffled[mask])))
    assert not all(preserved)


def test_cellwise_empirical_p() -> None:
    observed = np.asarray([10.0, 10.0])
    null = np.zeros((100, 2), dtype=np.float64)
    null[:4, 0] = 11.0
    null[:5, 1] = 11.0
    p = v16.empirical_cellwise_p(observed, null)
    assert np.isclose(p[0], 5.0 / 101.0)
    assert np.isclose(p[1], 6.0 / 101.0)
    assert p[0] < 0.05
    assert p[1] >= 0.05


def test_version_and_scheduler_contract() -> None:
    assert v16.ANALYSIS_NAME != v15.ANALYSIS_NAME
    assert v16.PERMUTATION_R == 100
    assert v16.FIXED_EPOCHS == 60
    assert v16.EXPECTED_RECORDS == 1048
    submit = (ROOT / "scripts/submit_fip_global_label_permutations.sh").read_text()
    assert "--array=0-99%4" in submit
    assert "bup-prd-slc-04,bup-prd-slc-05" in submit
    slurm = (ROOT / "slurm/fip_global_permutation.slurm").read_text()
    assert "--gres=gpu:L40:1" in slurm
    assert "--exclude=bup-prd-slc-04,bup-prd-slc-05" in slurm


def test_synthetic_finalize() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        summary = v15.summary_path(root)
        summary.parent.mkdir(parents=True, exist_ok=True)
        shape = (v16.EXPECTED_SNPS, v16.EXPECTED_FACTORS)
        mean_abs = np.zeros(shape, dtype=np.float32)
        mean_signed = np.zeros(shape, dtype=np.float32)
        strength = np.zeros(shape, dtype=bool)
        stability = np.zeros(shape, dtype=np.float32)
        stable = np.zeros(shape, dtype=bool)
        candidate_flat = np.asarray([0, 1, v16.EXPECTED_FACTORS], dtype=np.int64)
        mean_abs.ravel()[candidate_flat] = 10.0
        mean_signed.ravel()[candidate_flat] = [1.0, -1.0, 2.0]
        strength.ravel()[candidate_flat] = True
        stability.ravel()[candidate_flat] = 1.0
        stable.ravel()[candidate_flat] = True
        np.savez_compressed(
            summary,
            mean_abs_ih=mean_abs,
            mean_signed_ih=mean_signed,
            strength_top5pct=strength,
            bootstrap_frequency=stability,
            stability_pass=stable,
        )
        source_heatmap = v15.output_dir(root) / "top50_all_snp_IH_heatmap_signed.csv"
        source_heatmap.parent.mkdir(parents=True, exist_ok=True)
        source_heatmap.write_text("snp_index,mean_abs_ih_across_primary_factors\n0,1\n")
        scope = {
            "revision": v15.REVISION,
            "scope_fingerprint": "synthetic-scope",
            "candidate_flat_indices": candidate_flat.tolist(),
            "primary_environment_factor_names": [
                f"factor_{i}" for i in range(v16.EXPECTED_FACTORS)
            ],
            "primary_model_factor_indices": list(range(v16.EXPECTED_FACTORS)),
        }
        for replicate in range(100):
            values = np.asarray([
                11.0 if replicate < 4 else 0.0,
                11.0 if replicate < 5 else 0.0,
                0.0,
            ], dtype=np.float32)
            path = v16.permutation_npz(root, replicate)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                candidate_mean_abs_ih=values,
                candidate_flat_indices=candidate_flat,
            )
            v15.write_json(v16.permutation_json(root, replicate), {
                "status": "PASS",
                "scope_fingerprint": "synthetic-scope",
                "randomization": "global phenotype permutation across all 1,048 records",
                "phenotype_permutation_seed": 3407 + replicate,
                "training_elapsed_seconds": 1.0,
                "ih_elapsed_seconds": 1.0,
                "total_elapsed_seconds": 2.0,
            })
        original_scope = v16.source_scope
        original_metadata = v15._snp_metadata
        try:
            v16.source_scope = lambda _: scope
            v15._snp_metadata = lambda _: pd.DataFrame({
                "snp_index": np.arange(v16.EXPECTED_SNPS, dtype=np.int64),
                "snp_id": [f"SNP_{i}" for i in range(v16.EXPECTED_SNPS)],
                "chrom": ["chr1"] * v16.EXPECTED_SNPS,
                "pos": np.arange(v16.EXPECTED_SNPS, dtype=np.int64),
            })
            audit = v16.mode_finalize(root)
        finally:
            v16.source_scope = original_scope
            v15._snp_metadata = original_metadata
        tested = pd.read_csv(v16.output_dir(root) / "High_Stable_tested_cells.csv")
        candidates = pd.read_csv(v16.output_dir(root) / "HSSI_candidates.csv")
        assert np.isclose(tested.loc[0, "global_label_permutation_p"], 5 / 101)
        assert np.isclose(tested.loc[1, "global_label_permutation_p"], 6 / 101)
        assert len(candidates) == 2
        assert audit["n_candidates"] == 2
        assert audit["environment_holdout_joint_holdout_split_used"] is False


def main() -> None:
    test_global_permutation()
    test_cellwise_empirical_p()
    test_version_and_scheduler_contract()
    test_synthetic_finalize()
    print("GLOBAL Y: all 1,048 HGR labels are permuted across records")
    print("environment_holdout/joint_holdout: not used in fixed-epoch full-data explanatory refits")
    print("HSSI: top5% AND bootstrap>=0.95 AND global-label cellwise p<0.05")
    print("UNIT TEST FIP GLOBAL-LABEL HSSI V16 PASSED")


if __name__ == "__main__":
    main()
