#!/usr/bin/env python3
"""Strict-threshold CPU refinalization of the FIP all-SNP HSSI screen.

This branch changes only the three HSSI gates:

* High: exact top 1% of all 16,815 SNP x 53 factor cells;
* Stable: membership in the bootstrap top 1% in at least 95/100 material
  cluster bootstrap replicates; and
* Significant: global-label cellwise empirical p < 0.01.

The observed all-SNP Integrated-Hessian material tensor and the 100 global-
label permutation p-values are reused.  No model, GradientSHAP, IH, or null
model is recomputed.  The new High-and-Stable set must be a subset of the old
top-5%-and-Stable scope; this invariant is checked before p-values are reused.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import fip_allsnp_hssi_v15 as v15
import fip_global_label_hssi_v16 as v16
from hss_common import cluster_fingerprint


REVISION = "2026-09-01-fip-top1-hssi-strict-threshold-v19"
ANALYSIS_NAME = "all_snp_factor_hssi_global_label_top1_v19"
TASK = v15.TASK
SEED = v15.SEED
EXPECTED_SNPS = v15.EXPECTED_SNPS
EXPECTED_FACTORS = v15.EXPECTED_FACTORS
EXPECTED_MATERIALS = v15.EXPECTED_MATERIALS
FULL_LATTICE_N = EXPECTED_SNPS * EXPECTED_FACTORS
STRENGTH_FRACTION = 0.01
STABILITY_THRESHOLD = 0.95
BOOTSTRAP_R = 100
PERMUTATION_R = 100
CELLWISE_ALPHA = 0.01


def output_dir(root: Path) -> Path:
    return v15.base_results(root) / ANALYSIS_NAME


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(v15.json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def strict_scope_fingerprint(
    candidate_flat: np.ndarray,
    material_ids: np.ndarray,
    factor_indices: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    digest.update(REVISION.encode("utf-8"))
    digest.update(np.asarray(candidate_flat, dtype=np.int64).tobytes())
    digest.update(np.asarray(factor_indices, dtype=np.int64).tobytes())
    digest.update(cluster_fingerprint(np.asarray(material_ids).astype(str)).encode("utf-8"))
    return digest.hexdigest()


def compute_top_bootstrap(
    material_abs: np.ndarray,
    *,
    strength_fraction: float = STRENGTH_FRACTION,
    bootstrap_r: int = BOOTSTRAP_R,
    seed: int = SEED,
    stability_threshold: float = STABILITY_THRESHOLD,
    progress: bool = False,
) -> dict[str, np.ndarray | int]:
    """Compute exact observed High and material-bootstrap Stable membership."""
    values = np.asarray(material_abs, dtype=np.float32)
    if values.ndim != 3 or values.shape[0] < 2:
        raise ValueError("material_abs must have shape materials x SNPs x factors")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("material_abs must be finite and nonnegative")
    if not 0.0 < float(strength_fraction) < 1.0:
        raise ValueError("strength_fraction must lie in (0,1)")
    if int(bootstrap_r) <= 0:
        raise ValueError("bootstrap_r must be positive")
    if not 0.0 <= float(stability_threshold) <= 1.0:
        raise ValueError("stability_threshold must lie in [0,1]")

    n_materials = int(values.shape[0])
    n_cells = int(np.prod(values.shape[1:]))
    k = max(1, int(math.ceil(float(strength_fraction) * n_cells)))
    flat_material = values.reshape(n_materials, n_cells)
    mean_abs = flat_material.mean(axis=0, dtype=np.float64).astype(np.float32)
    high_flat = v15._top_k(mean_abs, k)
    high = np.zeros(n_cells, dtype=bool)
    high[high_flat] = True

    counts = np.zeros(n_cells, dtype=np.uint16)
    for replicate in range(int(bootstrap_r)):
        rng = np.random.default_rng(int(seed) + replicate)
        sampled = rng.integers(0, n_materials, size=n_materials)
        weights = np.bincount(sampled, minlength=n_materials).astype(np.float32)
        weights /= float(n_materials)
        bootstrap_mean = weights @ flat_material
        counts[v15._top_k(bootstrap_mean, k)] += 1
        if progress:
            print(
                f"top-1% material bootstrap: {replicate + 1}/{int(bootstrap_r)}",
                flush=True,
            )
    frequency = counts.astype(np.float32) / float(bootstrap_r)
    stable = frequency >= float(stability_threshold)
    high_stable = high & stable
    return {
        "k": int(k),
        "mean_abs": mean_abs.reshape(values.shape[1:]),
        "high": high.reshape(values.shape[1:]),
        "bootstrap_frequency": frequency.reshape(values.shape[1:]),
        "stable": stable.reshape(values.shape[1:]),
        "high_stable": high_stable.reshape(values.shape[1:]),
    }


def p_to_null_exceedances(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all():
        raise ValueError("permutation p-values must be one finite vector")
    exceedance = np.rint(p * (PERMUTATION_R + 1) - 1.0).astype(np.int64)
    reconstructed = (1.0 + exceedance) / float(PERMUTATION_R + 1)
    if not np.allclose(p, reconstructed, rtol=0.0, atol=1e-12):
        raise ValueError("p-values are not on the R=100 empirical grid")
    if np.any(exceedance < 0) or np.any(exceedance > PERMUTATION_R):
        raise ValueError("null exceedance count outside 0..100")
    return exceedance


def _validate_sources(root: Path) -> dict[str, Any]:
    required = [
        v15.material_path(root),
        v15.output_dir(root) / "top50_all_snp_IH_heatmap_signed.csv",
        v16.output_dir(root) / "HSSI_audit.json",
        v16.output_dir(root) / "High_Stable_tested_cells.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing strict-threshold source files:\n" + "\n".join(missing))
    audit = v15.read_json(v16.output_dir(root) / "HSSI_audit.json")
    if (
        audit.get("revision") != v16.REVISION
        or audit.get("status") != "PASS"
        or int(audit.get("permutation_replicates", -1)) != PERMUTATION_R
        or int(audit.get("permutation_tested_n_cells", 0)) <= 0
        or int(audit.get("n_candidates", -1)) < 0
    ):
        raise ValueError("v16 R=100 global-label HSSI source contract failed")
    return audit


def run(root: Path) -> dict[str, Any]:
    root = root.resolve()
    source_audit = _validate_sources(root)
    out = output_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    observed = v15.load_observed(root)
    if observed["material_abs"].shape != (
        EXPECTED_MATERIALS, EXPECTED_SNPS, EXPECTED_FACTORS,
    ):
        raise ValueError("observed all-SNP IH material tensor changed")
    result = compute_top_bootstrap(observed["material_abs"], progress=True)
    mean_abs = np.asarray(result["mean_abs"], dtype=np.float32)
    mean_signed = observed["material_signed"].mean(axis=0, dtype=np.float64).astype(np.float32)
    high = np.asarray(result["high"], dtype=bool)
    frequency = np.asarray(result["bootstrap_frequency"], dtype=np.float32)
    stable = np.asarray(result["stable"], dtype=bool)
    high_stable = np.asarray(result["high_stable"], dtype=bool)
    candidate_flat = np.flatnonzero(high_stable.ravel()).astype(np.int64)
    if int(result["k"]) != 8_912 or int(high.sum()) != 8_912:
        raise RuntimeError("exact top-1% lattice membership is not 8,912 cells")

    # Lock and save the strict High-and-Stable scope before reading any
    # previously calculated permutation p-value.
    factor_indices = np.asarray(observed["model_factor_indices"], dtype=np.int64)
    scope_fingerprint = strict_scope_fingerprint(
        candidate_flat, observed["material_ids"], factor_indices,
    )
    scope = {
        "revision": REVISION,
        "status": "LOCKED",
        "task": TASK,
        "full_lattice_shape": [EXPECTED_SNPS, EXPECTED_FACTORS],
        "full_lattice_n_cells": FULL_LATTICE_N,
        "strength_fraction": STRENGTH_FRACTION,
        "strength_n_cells": int(high.sum()),
        "stability_definition": "top-1% membership frequency across material-cluster bootstraps",
        "stability_threshold": STABILITY_THRESHOLD,
        "bootstrap_replicates": BOOTSTRAP_R,
        "stable_n_cells_full_lattice": int(stable.sum()),
        "candidate_n_cells": int(len(candidate_flat)),
        "candidate_flat_indices": candidate_flat.tolist(),
        "scope_fingerprint": scope_fingerprint,
        "source_top5_scope_fingerprint": source_audit["scope_fingerprint"],
        "permutation_results_read_before_lock": False,
        "material_fingerprint": cluster_fingerprint(observed["material_ids"]),
        "aggregation": "record IH -> within-material mean -> equal material mean",
    }
    write_json(out / "high_stable_scope_top1.json", scope)

    source = pd.read_csv(
        v16.output_dir(root) / "High_Stable_tested_cells.csv", low_memory=False,
    )
    if len(source) != int(source_audit["permutation_tested_n_cells"]):
        raise ValueError("v16 tested-cell table row count changed")
    if source["flat_index"].duplicated().any():
        raise ValueError("v16 tested-cell flat indices are not unique")
    p_to_null_exceedances(
        pd.to_numeric(source["global_label_permutation_p"], errors="raise").to_numpy(float)
    )

    source_flat = source["flat_index"].to_numpy(dtype=np.int64)
    source_set = set(source_flat.tolist())
    missing_from_source = [int(value) for value in candidate_flat if int(value) not in source_set]
    if missing_from_source:
        raise RuntimeError(
            "new top-1% High-and-Stable set is not a subset of the reviewed "
            f"top-5% permutation scope; missing examples={missing_from_source[:12]}"
        )

    indexed = source.set_index("flat_index", drop=False)
    rows = indexed.loc[candidate_flat].copy().reset_index(drop=True)
    rename = {
        "strength_top5pct": "source_strength_top5pct",
        "bootstrap_frequency": "source_top5_bootstrap_frequency",
        "stability_pass": "source_top5_stability_pass",
        "global_label_permutation_pass": "source_global_label_p_lt_0_05",
        "pass_all": "source_top5_hssi_pass",
    }
    rows = rows.rename(columns={key: value for key, value in rename.items() if key in rows.columns})
    rows["strength_top1pct"] = True
    rows["bootstrap_frequency"] = frequency.ravel()[candidate_flat]
    rows["stability_pass"] = stable.ravel()[candidate_flat]
    p = pd.to_numeric(rows["global_label_permutation_p"], errors="raise").to_numpy(float)
    exceedance = p_to_null_exceedances(p)
    significant = p < CELLWISE_ALPHA
    if not np.array_equal(significant, exceedance == 0):
        raise RuntimeError("p<0.01 must equal zero null exceedances when R=100")
    rows["null_exceedance_count_R100"] = exceedance
    rows["global_label_permutation_pass"] = significant
    rows["pass_all"] = significant
    if not rows["stability_pass"].all():
        raise RuntimeError("top-1% tested scope contains a non-stable cell")
    rows.to_csv(out / "High_Stable_tested_cells.csv", index=False)
    candidates = rows.loc[rows["pass_all"]].copy()
    candidates.to_csv(out / "HSSI_candidates.csv", index=False)

    metadata = v15._snp_metadata(root)
    factor_names = np.asarray(observed["factor_names"], dtype=str)
    high_flat = np.flatnonzero(high.ravel()).astype(np.int64)
    high_table = pd.DataFrame({
        "flat_index": high_flat,
        "snp_index": high_flat // EXPECTED_FACTORS,
        "environment_factor_position": high_flat % EXPECTED_FACTORS,
        "environment_factor": factor_names[high_flat % EXPECTED_FACTORS],
        "material_mean_abs_ih": mean_abs.ravel()[high_flat],
        "material_mean_signed_ih": mean_signed.ravel()[high_flat],
        "bootstrap_frequency": frequency.ravel()[high_flat],
        "stability_pass": stable.ravel()[high_flat],
    }).merge(metadata, on="snp_index", how="left", validate="many_to_one")
    high_table.to_csv(
        out / "High_top1pct_cells.csv.gz", index=False, compression="gzip",
    )
    np.savez_compressed(
        out / "observed_bootstrap_summary_top1.npz",
        mean_abs_ih=mean_abs,
        mean_signed_ih=mean_signed,
        strength_top1pct=high,
        bootstrap_frequency=frequency,
        stability_pass=stable,
        candidate_high_stable=high_stable,
    )

    scope["new_scope_is_subset_of_source_top5_scope"] = True
    scope["permutation_results_read_only_after_top1_bootstrap_scope_was_computed"] = True
    write_json(out / "high_stable_scope_top1.json", scope)
    shutil.copy2(
        v15.output_dir(root) / "top50_all_snp_IH_heatmap_signed.csv",
        out / "top50_all_snp_IH_heatmap_signed.csv",
    )

    audit = {
        "revision": REVISION,
        "status": "PASS",
        "task": TASK,
        "analysis_role": "strict-threshold sensitivity branch; source model attribution unchanged",
        "full_lattice_n_cells": FULL_LATTICE_N,
        "strength_n_cells": int(high.sum()),
        "permutation_tested_n_cells": int(len(rows)),
        "permutation_not_tested_n_cells": int(FULL_LATTICE_N - len(rows)),
        "n_candidates": int(len(candidates)),
        "candidate_unique_snp_count": int(candidates["snp_index"].nunique()) if len(candidates) else 0,
        "candidate_unique_environment_factor_count": (
            int(candidates["environment_factor"].nunique()) if len(candidates) else 0
        ),
        "high_strength": "exact top 1 percent of all 16,815 SNP x 53 factor cells",
        "stable": "material-cluster bootstrap top-1% membership frequency >=0.95",
        "significant": "cellwise global-label empirical p<0.01",
        "significant_equivalence_R100": "zero of 100 null |IH| values >= observed |IH|",
        "bootstrap_replicates": BOOTSTRAP_R,
        "permutation_replicates": PERMUTATION_R,
        "minimum_possible_p": 1.0 / 101.0,
        "p_lt_0_01_max_null_exceedances": 0,
        "global_null_models_retrained": 0,
        "observed_IH_recomputed": False,
        "bootstrap_membership_recomputed_for_top1": True,
        "source_global_label_p_values_reused": True,
        "source_global_label_revision": v16.REVISION,
        "source_top5_tested_cells": int(len(source)),
        "new_scope_is_subset_of_source_top5_scope": True,
        "maxT_used": False,
        "FWER_claim": False,
        "conditional_GxE_claim": False,
        "scope_fingerprint": scope_fingerprint,
        "elapsed_seconds": float(time.time() - started),
    }
    write_json(out / "HSSI_audit.json", audit)
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    run(args.root)


if __name__ == "__main__":
    main()
