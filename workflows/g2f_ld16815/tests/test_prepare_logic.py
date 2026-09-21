#!/usr/bin/env python3
from pathlib import Path
import tempfile
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    source = pd.DataFrame({
        "snp_index": np.arange(6),
        "chrom": [1, 1, 1, 2, 2, 2],
        "pos": [10, 20, 30, 40, 50, 60],
        "vcf_id": [f"S{i}" for i in range(6)],
    })
    source.to_csv(root / "gwas_snp_index.csv", index=False)
    selected = np.array([0, 2, 5], dtype=np.int64)
    panel = source.iloc[selected].reset_index(drop=True)
    old = prepare.SOURCE_SNPS
    prepare.SOURCE_SNPS = 6
    try:
        assert prepare.verify_source_order(root / "gwas_snp_index.csv", panel, selected) == "ID:vcf_id->vcf_id"
        broken = panel.copy()
        broken.loc[1, "vcf_id"] = "WRONG"
        try:
            prepare.verify_source_order(root / "gwas_snp_index.csv", broken, selected)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched SNP order was accepted")
    finally:
        prepare.SOURCE_SNPS = old

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    source = root / "source_prior"
    source.mkdir()
    np.save(source / "g_weight.npy", np.arange(6, dtype=np.float32))
    np.save(source / "gxe_weight.npy", np.arange(6, dtype=np.float32) + 10)
    source_index = pd.DataFrame({
        "vcf_id": [f"S{i}" for i in range(6)],
        "chrom": [1, 1, 1, 2, 2, 2], "pos": [10, 20, 30, 40, 50, 60],
    })
    source_index.to_csv(source / "gwas_snp_index.csv", index=False)
    (source / "fast_emmax_manifest.json").write_text(
        '{"task":{"train_index_sha256":"' + "a" * 64 + '"}}\n'
    )
    (source / "COMPLETE").write_text("COMPLETE\n")
    five = root / "five"
    full = root / "full"
    (five / "data/manifests").mkdir(parents=True)
    (full / "yield_control").mkdir(parents=True)
    pd.DataFrame({"task_id": [0]}).to_csv(
        full / "yield_control/exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv", index=False
    )
    pd.DataFrame({"task_id": ["x"]}).to_csv(
        five / "data/manifests/task_manifest.csv", index=False
    )
    task_map = pd.DataFrame({"run_id": [0], "scope": ["yield"]})
    selected = np.array([0, 2, 5], dtype=np.int64)
    panel = source_index.iloc[selected].reset_index(drop=True)
    old_source_snps = prepare.SOURCE_SNPS
    old_selected_snps = prepare.SELECTED_SNPS
    old_weight_source = prepare.weight_source
    prepare.SOURCE_SNPS = 6
    prepare.SELECTED_SNPS = 3
    prepare.weight_source = lambda *args, **kwargs: source
    try:
        records = prepare.build_subset_priors(
            task_map, five, full, root / "control", selected, panel
        )
        destination = root / "control/ld16815_priors/run_000"
        assert len(records) == 1
        assert np.array_equal(np.load(destination / "g_weight.npy"), [0, 2, 5])
        assert np.array_equal(np.load(destination / "gxe_weight.npy"), [10, 12, 15])
        assert (destination / "COMPLETE").is_file()
        manifest = __import__("json").loads(
            (destination / "fast_emmax_manifest.json").read_text()
        )
        assert manifest["task"]["train_index_sha256"] == "a" * 64
        assert manifest["ld16815_subset"]["test_phenotypes_used"] is False
    finally:
        prepare.SOURCE_SNPS = old_source_snps
        prepare.SELECTED_SNPS = old_selected_snps
        prepare.weight_source = old_weight_source
print("PRIOR_PANEL_ORDER_GUARD_PASS")
