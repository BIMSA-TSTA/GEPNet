#!/usr/bin/env python3
"""Export the seven-environment value map required by final Figure 5D.

This is the environment-map-only portion of ``export_record_ih_v27.py``.  It
does not compute the unused 768-pair record-IH tensor.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EXPECTED_ENVIRONMENTS = 7


def find_environment_id_column(frame: pd.DataFrame) -> str:
    lower = {str(column).lower(): str(column) for column in frame.columns}
    for candidate in ("environment_id", "env", "environment", "env_label"):
        if candidate in lower:
            return lower[candidate]
    raise ValueError("raw environment table has no environment ID column")


def load_model_environment(root: Path) -> tuple[list[str], list[str], np.ndarray]:
    base = root / "results/fip_hgr"
    assembly = json.loads((base / "assembly.json").read_text(encoding="utf-8"))
    path = Path(assembly["env_features_npz"])
    if not path.is_file():
        fallback = root / "data/fip_hgr_full/env_features.npz"
        path = fallback if fallback.is_file() else path
    with np.load(path, allow_pickle=False) as saved:
        vectors = np.asarray(saved["vectors"], dtype=np.float32)
        environment_ids = [str(value) for value in saved["env_ids"].tolist()]
        feature_names = [str(value) for value in saved["feature_names"].tolist()]
    if len(environment_ids) != EXPECTED_ENVIRONMENTS:
        raise ValueError(f"expected seven FIP environments, found {len(environment_ids)}")
    if vectors.shape != (len(environment_ids), len(feature_names)):
        raise ValueError("environment vector shape does not match IDs/features")
    return environment_ids, feature_names, vectors


def environment_value_map(
    environment_ids: list[str], feature_names: list[str], vectors: np.ndarray,
    factors: list[str], raw_environment_csv: Path,
) -> pd.DataFrame:
    missing_factors = sorted(set(factors) - set(feature_names))
    if missing_factors:
        raise ValueError(f"configured factors absent from the model: {missing_factors}")
    raw = pd.read_csv(raw_environment_csv, low_memory=False)
    id_column = find_environment_id_column(raw)
    raw[id_column] = raw[id_column].astype(str)
    if raw[id_column].duplicated().any():
        raise ValueError("raw environment table contains duplicate environment IDs")
    indexed = raw.set_index(id_column)
    feature_index = {name: index for index, name in enumerate(feature_names)}

    rows: list[dict[str, Any]] = []
    for environment_index, environment_id in enumerate(environment_ids):
        for factor in factors:
            raw_value = np.nan
            if environment_id in indexed.index and factor in indexed.columns:
                parsed = pd.to_numeric(
                    pd.Series([indexed.at[environment_id, factor]]), errors="coerce",
                ).iloc[0]
                if pd.notna(parsed):
                    raw_value = float(parsed)
            model_value = float(vectors[environment_index, feature_index[factor]])
            use_raw = bool(np.isfinite(raw_value))
            rows.append({
                "environment_id": environment_id,
                "environment_index": environment_index,
                "environment_factor": factor,
                "model_scaled_value": model_value,
                "raw_value": raw_value,
                "plot_value": raw_value if use_raw else model_value,
                "plot_scale": "raw" if use_raw else "model_scaled",
                "raw_environment_source": str(raw_environment_csv.resolve()),
            })
    result = pd.DataFrame(rows)
    for factor, group in result.groupby("environment_factor", sort=False):
        if int(group["raw_value"].notna().sum()) != len(environment_ids):
            mask = result["environment_factor"].eq(factor)
            result.loc[mask, "plot_value"] = result.loc[mask, "model_scaled_value"]
            result.loc[mask, "plot_scale"] = "model_scaled"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--raw-environment-csv", type=Path, required=True)
    parser.add_argument("--selection-csv", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    selection_path = (
        args.selection_csv or root / "config/FIP_FIG5_CANDIDATE_GALLERY_V37.csv"
    ).resolve()
    selection = pd.read_csv(selection_path, low_memory=False, keep_default_na=False)
    factors = (
        selection.loc[selection["analysis"].eq("gxe_ih"), "environment_factor"]
        .astype(str).drop_duplicates().tolist()
    )
    environment_ids, feature_names, vectors = load_model_environment(root)
    result = environment_value_map(
        environment_ids, feature_names, vectors, factors,
        args.raw_environment_csv.resolve(),
    )
    out = root / "results/fip_hgr/hss_annotation_dependence_v27"
    out.mkdir(parents=True, exist_ok=True)
    output_path = out / "environment_value_map_v27.csv"
    result.to_csv(output_path, index=False)
    audit = {
        "status": "PASS",
        "calculation": "environment map only; no record-level IH",
        "n_environments": len(environment_ids),
        "n_environment_factors": len(factors),
        "all_factors_use_raw_scale": bool(
            result.groupby("environment_factor")["plot_scale"]
            .apply(lambda values: set(values) == {"raw"}).all()
        ),
        "output": str(output_path.resolve()),
    }
    (out / "environment_value_map_v27_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
