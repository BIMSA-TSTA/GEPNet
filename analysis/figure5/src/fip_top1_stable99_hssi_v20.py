#!/usr/bin/env python3
"""Final strict FIP HSSI filter: High top1%, Stable >=0.99, p<0.01.

The top-1% bootstrap membership frequencies calculated by v19 are reused.
This script only applies the corrected 99/100 stability gate and reuses the
R=100 global-label p-values already present for the enclosing v19 scope.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import fip_allsnp_hssi_v15 as v15
import fip_top1_hssi_v19 as v19


REVISION = "2026-09-01-fip-top1-stable99-p001-hssi-v20"
ANALYSIS_NAME = "all_snp_factor_hssi_global_label_top1_stable99_v20"
TASK = v15.TASK
EXPECTED_SNPS = v15.EXPECTED_SNPS
EXPECTED_FACTORS = v15.EXPECTED_FACTORS
FULL_LATTICE_N = EXPECTED_SNPS * EXPECTED_FACTORS
STRENGTH_FRACTION = 0.01
STABILITY_THRESHOLD = 0.99
BOOTSTRAP_R = 100
CELLWISE_ALPHA = 0.01
PERMUTATION_R = 100


def output_dir(root: Path) -> Path:
    return v15.base_results(root) / ANALYSIS_NAME


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(v15.json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def scope_fingerprint(candidate_flat: np.ndarray, source_fingerprint: str) -> str:
    digest = hashlib.sha256()
    digest.update(REVISION.encode("utf-8"))
    digest.update(np.asarray(candidate_flat, dtype=np.int64).tobytes())
    digest.update(str(source_fingerprint).encode("utf-8"))
    return digest.hexdigest()


def corrected_masks(
    high: np.ndarray,
    bootstrap_frequency: np.ndarray,
    *,
    stability_threshold: float = STABILITY_THRESHOLD,
) -> tuple[np.ndarray, np.ndarray]:
    high_array = np.asarray(high, dtype=bool)
    frequency = np.asarray(bootstrap_frequency, dtype=np.float32)
    if high_array.shape != frequency.shape or high_array.ndim != 2:
        raise ValueError("High and bootstrap-frequency arrays must be matching 2D matrices")
    if not np.isfinite(frequency).all() or np.any((frequency < 0) | (frequency > 1)):
        raise ValueError("bootstrap frequency outside [0,1]")
    stable = frequency >= float(stability_threshold)
    return stable, high_array & stable


def _validate_v19(root: Path) -> dict[str, Any]:
    branch = v19.output_dir(root)
    required = [
        branch / "HSSI_audit.json",
        branch / "high_stable_scope_top1.json",
        branch / "observed_bootstrap_summary_top1.npz",
        branch / "High_Stable_tested_cells.csv",
        branch / "top50_all_snp_IH_heatmap_signed.csv",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing reviewed v19 files:\n" + "\n".join(missing))
    audit = v15.read_json(branch / "HSSI_audit.json")
    if (
        audit.get("revision") != v19.REVISION
        or audit.get("status") != "PASS"
        or int(audit.get("strength_n_cells", -1)) != 8_912
        or int(audit.get("permutation_tested_n_cells", 0)) <= 0
        or int(audit.get("n_candidates", -1)) < 0
        or int(audit.get("bootstrap_replicates", -1)) != BOOTSTRAP_R
        or int(audit.get("permutation_replicates", -1)) != PERMUTATION_R
    ):
        raise ValueError("v19 top-1%/stable95 source contract failed")
    return audit


def run(root: Path) -> dict[str, Any]:
    root = root.resolve()
    source_audit = _validate_v19(root)
    source_branch = v19.output_dir(root)
    out = output_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    with np.load(source_branch / "observed_bootstrap_summary_top1.npz", allow_pickle=False) as data:
        required = {
            "mean_abs_ih", "mean_signed_ih", "strength_top1pct",
            "bootstrap_frequency",
        }
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"v19 top-1% summary lacks {sorted(missing)}")
        mean_abs = np.asarray(data["mean_abs_ih"], dtype=np.float32)
        mean_signed = np.asarray(data["mean_signed_ih"], dtype=np.float32)
        high = np.asarray(data["strength_top1pct"], dtype=bool)
        frequency = np.asarray(data["bootstrap_frequency"], dtype=np.float32)
    expected = (EXPECTED_SNPS, EXPECTED_FACTORS)
    if any(array.shape != expected for array in (mean_abs, mean_signed, high, frequency)):
        raise ValueError("v19 top-1% summary matrix shape changed")
    if int(high.sum()) != 8_912:
        raise ValueError("v19 exact top-1% membership changed")

    stable, high_stable = corrected_masks(high, frequency)
    candidate_flat = np.flatnonzero(high_stable.ravel()).astype(np.int64)
    source_scope = v15.read_json(source_branch / "high_stable_scope_top1.json")
    fingerprint = scope_fingerprint(candidate_flat, source_scope["scope_fingerprint"])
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
        "stability_minimum_count": 99,
        "bootstrap_replicates": BOOTSTRAP_R,
        "stable_n_cells_full_lattice": int(stable.sum()),
        "candidate_n_cells": int(len(candidate_flat)),
        "candidate_flat_indices": candidate_flat.tolist(),
        "scope_fingerprint": fingerprint,
        "source_v19_scope_fingerprint": source_scope["scope_fingerprint"],
        "permutation_results_read_before_lock": False,
    }
    write_json(out / "high_stable_scope_top1_stable99.json", scope)

    source = pd.read_csv(source_branch / "High_Stable_tested_cells.csv", low_memory=False)
    if len(source) != int(source_audit["permutation_tested_n_cells"]):
        raise ValueError("v19 tested-cell row count changed")
    if source["flat_index"].duplicated().any():
        raise ValueError("v19 tested-cell flat indices are not unique")
    source_set = set(source["flat_index"].astype(np.int64).tolist())
    missing_p = [int(value) for value in candidate_flat if int(value) not in source_set]
    if missing_p:
        raise RuntimeError(
            "stable99 scope is not a subset of the v19 stable95 p-value scope; "
            f"missing examples={missing_p[:12]}"
        )
    scope["new_scope_is_subset_of_v19_stable95_scope"] = True
    scope["permutation_results_read_only_after_stable99_scope_was_locked"] = True
    write_json(out / "high_stable_scope_top1_stable99.json", scope)

    rows = source.set_index("flat_index", drop=False).loc[candidate_flat].copy().reset_index(drop=True)
    rows = rows.rename(columns={
        "bootstrap_frequency": "source_top1_stable95_bootstrap_frequency",
        "stability_pass": "source_top1_stable95_pass",
        "global_label_permutation_pass": "source_p_lt_0_01_pass",
        "pass_all": "source_top1_stable95_hssi_pass",
    })
    rows["bootstrap_frequency"] = frequency.ravel()[candidate_flat]
    rows["stability_pass"] = rows["bootstrap_frequency"] >= STABILITY_THRESHOLD
    p = pd.to_numeric(rows["global_label_permutation_p"], errors="raise").to_numpy(float)
    exceedance = v19.p_to_null_exceedances(p)
    significant = p < CELLWISE_ALPHA
    if not np.array_equal(significant, exceedance == 0):
        raise RuntimeError("R=100 p<0.01 must equal zero null exceedances")
    rows["null_exceedance_count_R100"] = exceedance
    rows["global_label_permutation_pass"] = significant
    rows["pass_all"] = significant
    rows.to_csv(out / "High_Stable_tested_cells.csv", index=False)
    candidates = rows.loc[rows["pass_all"]].copy()
    candidates.to_csv(out / "HSSI_candidates.csv", index=False)

    metadata = v15._snp_metadata(root)
    factor_names = np.asarray(
        v15.feature_contract(TASK)["hss_feature_names"], dtype=str,
    )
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
    high_table.to_csv(out / "High_top1pct_cells.csv.gz", index=False, compression="gzip")
    np.savez_compressed(
        out / "observed_bootstrap_summary_top1_stable99.npz",
        mean_abs_ih=mean_abs,
        mean_signed_ih=mean_signed,
        strength_top1pct=high,
        bootstrap_frequency=frequency,
        stability_pass=stable,
        candidate_high_stable=high_stable,
    )
    shutil.copy2(
        source_branch / "top50_all_snp_IH_heatmap_signed.csv",
        out / "top50_all_snp_IH_heatmap_signed.csv",
    )

    audit = {
        "revision": REVISION,
        "status": "PASS",
        "task": TASK,
        "analysis_role": "corrected strict-threshold branch",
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
        "stable": "material-cluster bootstrap top-1% membership frequency >=0.99",
        "stability_minimum_count": "at least 99 of 100 bootstrap replicates",
        "significant": "cellwise global-label empirical p<0.01",
        "significant_equivalence_R100": "zero of 100 null |IH| values >= observed |IH|",
        "bootstrap_replicates": BOOTSTRAP_R,
        "permutation_replicates": PERMUTATION_R,
        "minimum_possible_p": 1.0 / 101.0,
        "p_lt_0_01_max_null_exceedances": 0,
        "models_retrained": 0,
        "observed_IH_recomputed": False,
        "bootstrap_recomputed": False,
        "top1_bootstrap_frequency_reused_from_v19": True,
        "source_global_label_p_values_reused": True,
        "source_v19_candidates_at_stable95": int(source_audit["n_candidates"]),
        "new_scope_is_subset_of_v19_stable95_scope": True,
        "maxT_used": False,
        "FWER_claim": False,
        "conditional_GxE_claim": False,
        "scope_fingerprint": fingerprint,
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
