#!/usr/bin/env python3
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fip_biocandidate_gepnet as bio


genes = pd.DataFrame({
    "gene_chrom": ["1A", "1B", "2A"],
    "gene_start": [100, 1000, 2000],
    "gene_end": [300, 1300, 2400],
    "gene_id": ["TraesCS1A01G000100", "TraesCS1B01G000200", "TraesCS2A01G000300"],
    "gene_name": ["HEAT1", "DROUGHT1", "LIGHT1"],
    "gene_description": [
        "heat shock growth regulator", "drought ABA height regulator", "photosynthesis light development",
    ],
    "gene_strand": ["+", "-", "+"],
    "gene_biotype": ["protein_coding"] * 3,
    "gene_assembly": [bio.DEFAULT_ASSEMBLY] * 3,
})
candidates = pd.DataFrame({
    "flat_index": [10, 11, 12],
    "snp_index": [0, 1, 2],
    "environment_factor": [
        "temperature_air_200cm__heat_hours", "precipitation_200cm__sum", "irradiance_solar_200cm__mean",
    ],
    "material_mean_abs_ih": [3.0, 2.0, 1.0],
    "bootstrap_frequency": [1.0, 0.99, 1.0],
    "resolved_marker_id": ["m0", "m1", "environment_holdout"],
    "resolved_chrom": ["1A", "1B", "2A"],
    "resolved_pos": [200, 1100, 2200],
})
annotated = bio.annotate_genes(candidates, genes, 1_000_000)
assert annotated["gene_relation"].eq("exact_overlap").all()
scored = bio.score_annotation(annotated)
assert scored["annotation_keyword_score"].min() >= 2
assert set(scored["environment_family"]) == {
    "temperature_heat_frost", "water_humidity_drought", "light_radiation_photosynthesis",
}

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    out = bio.out_dir(root)
    out.mkdir(parents=True)
    rows = []
    factors = [
        "temperature_air_200cm__heat_hours", "precipitation_200cm__sum",
        "irradiance_solar_200cm__mean", "season_days",
        "temperature_air_200cm__frost_hours", "humidity_air_10cm__min",
    ]
    for index, factor in enumerate(factors):
        family, _ = bio.factor_family(factor)
        rows.append({
            "review_rank": index + 1, "pair_id": f"FIP_HGR_{index}", "flat_index": index,
            "snp_index": index, "environment_factor": factor, "environment_family": family,
            "resolved_marker_id": f"marker{index}", "resolved_chrom": f"{index + 1}A",
            "resolved_pos": 1000 + index, "gene_id": f"TraesGene{index}", "gene_name": f"GENE{index}",
            "gene_relation": "exact_overlap", "shortlist_score": 10 - index / 10,
            "material_mean_abs_ih": 1.0 - index / 100, "bootstrap_frequency": 1.0,
        })
    shortlist = pd.DataFrame(rows)
    shortlist["literature_query"] = shortlist.apply(bio.build_literature_query, axis=1)
    shortlist.to_csv(out / "biological_shortlist_for_review.csv", index=False)
    evidence = bio.evidence_template(shortlist)
    evidence["verified"] = True
    evidence["evidence_grade"] = ["A", "A", "B", "B", "B", "B"]
    evidence["evidence_summary"] = "Full-text evidence links this wheat gene to the matched stress and growth."
    evidence["same_gene_supported"] = True
    evidence["same_environment_family_supported"] = True
    evidence["growth_or_height_supported"] = True
    evidence["reviewer"] = "unit-test reviewer"
    evidence_path = out / "reviewed.csv"
    evidence.to_csv(evidence_path, index=False)
    rng = np.random.default_rng(3407)
    dosage = rng.integers(0, 3, size=(80, len(factors))).astype(np.float32)
    dosage_path = root / "dosage.npz"
    np.savez(dosage_path, allele2_dosage=dosage)
    args = SimpleNamespace(
        root=root, evidence=evidence_path, dosage_npz=dosage_path,
        lock_n=5, max_per_family=2, max_ld_r2=0.80,
    )
    payload = bio.mode_lock(args)
    locked = pd.read_csv(out / "five_pairs_locked_for_dml.csv")
    assert payload["status"] == "LOCKED"
    assert len(locked) == 5
    assert locked["resolved_marker_id"].nunique() == 5

print("GENE ANNOTATION: exact overlap and factor-family matching PASS")
print("EVIDENCE LOCK: exactly five verified A/B, LD-diverse pairs PASS")
print("UNIT TEST FIP BIOCANDIDATE GEPNet PASSED")
