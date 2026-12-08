#!/usr/bin/env python3
"""Record-level environment assignment and maximum-null calibration utilities."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd

BRANCH = "all_snp_factor_hssi_global_label_top1_stable99_v20"
DATA_LEAF = {"fip_hgr": "fip_hgr_full", "g2f_ft": "g2f_ft_full"}
ROW_COLUMN = {"fip_hgr": "material_row", "g2f_ft": "snp_row_index"}


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    def clean(x):
        if isinstance(x, Path):
            return str(x)
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, np.generic):
            return clean(x.item())
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, float) and not np.isfinite(x):
            return None
        return x
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_recorded_path(root: Path, value) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def require(path: Path, label: str) -> Path:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def environment_bases(environment):
    """Linear environment and standardized squared environment by environment ID."""
    environment = np.asarray(environment, dtype=np.float64)
    square = environment ** 2
    scale = square.std(axis=0)
    scale[scale <= 1e-12] = 1.0
    square = (square - square.mean(axis=0)) / scale
    return environment, square


def standardize_columns(raw):
    raw = np.asarray(raw, dtype=np.float64)
    mean = raw.mean(axis=0)
    std = raw.std(axis=0)
    std[std <= 1e-12] = 1.0
    return (raw - mean) / std


class RecordScore:
    """Normalized interaction maxima for irregular records.

    Phenotypes are centered within environment ID. Permuting the centered
    phenotype within the same environment-ID groups is exactly equivalent to
    permuting the raw phenotype and then recentering, and preserves every
    environment-specific phenotype multiset and mean.
    """

    def __init__(self, genotype_records, env_index, phenotype, environment):
        self.g = np.asarray(genotype_records, dtype=np.float64)
        self.env_index = np.asarray(env_index, dtype=np.int64)
        self.y = np.asarray(phenotype, dtype=np.float64)
        self.environment = np.asarray(environment, dtype=np.float64)
        self.bases = environment_bases(self.environment)
        self.groups = [np.flatnonzero(self.env_index == e) for e in range(len(self.environment))]
        if any(len(idx) < 2 for idx in self.groups):
            raise ValueError("Every environment ID needs at least two records for permutation")
        self.residual = self.y.copy()
        for idx in self.groups:
            self.residual[idx] -= self.residual[idx].mean()
        self.group_squares = np.sum(self.g ** 2, axis=0)
        self.residual_ss = float(np.sum(self.residual ** 2))
        if self.residual_ss <= 1e-20:
            raise ValueError("No within-environment phenotype variation remains")
        self.basis_ss = [np.sum(basis ** 2, axis=0) for basis in self.bases]
        self.denominator = []
        for ss in self.basis_ss:
            den = np.sqrt(self.group_squares[:, None] * ss[None, :] * self.residual_ss)
            den[den <= 1e-20] = 1.0
            self.denominator.append(den)

    def _group_sums(self, residual):
        return np.stack([self.g[idx].T @ residual[idx] for idx in self.groups], axis=1)

    def maxima(self, residual=None):
        residual = self.residual if residual is None else np.asarray(residual, dtype=np.float64)
        sums = self._group_sums(residual)
        scores = []
        for basis, denominator in zip(self.bases, self.denominator):
            numerator = sums @ basis
            scores.append(np.abs(numerator / denominator))
        # Maximum over linear/quadratic forms and all environment features.
        return np.maximum(scores[0], scores[1]).max(axis=1)

    def permuted_residual(self, rng):
        shuffled = self.residual.copy()
        for idx in self.groups:
            shuffled[idx] = shuffled[rng.permutation(idx)]
        return shuffled

    def calibrate(self, replicates, seed):
        observed = self.maxima()
        null = np.empty((int(replicates), self.g.shape[1]), dtype=np.float64)
        exceedances = np.zeros(self.g.shape[1], dtype=np.int64)
        rng = np.random.default_rng(int(seed))
        for r in range(int(replicates)):
            values = self.maxima(self.permuted_residual(rng))
            null[r] = values
            exceedances += values >= observed
            if (r + 1) % 100 == 0 or r + 1 == replicates:
                print(f"MAXNULL {r + 1}/{replicates}", flush=True)
        p = (1.0 + exceedances) / (int(replicates) + 1.0)
        return observed, p, null


def load_candidates(path: Path):
    frame = pd.read_csv(require(path, "original HSS-IH candidates"), low_memory=False)
    required = {"snp_index", "environment_factor"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Candidate table lacks {sorted(missing)}")
    frame = frame.copy()
    frame["snp_index"] = pd.to_numeric(frame["snp_index"], errors="raise").astype(np.int64)
    frame["environment_factor"] = frame["environment_factor"].astype(str)
    if frame.empty:
        raise ValueError("Original HSS-IH candidate table is empty")
    if frame.duplicated(["snp_index", "environment_factor"]).any():
        raise ValueError("Original candidate table has duplicate SNP-environment pairs")
    return frame


def load_task_data(root: Path, task: str, candidate_snps, strict_profile: bool = True):
    result_dir = root / "results" / task
    data_dir = root / "data" / DATA_LEAF[task]
    assembly_path = require(result_dir / "assembly.json", "task assembly")
    assembly = read_json(assembly_path)
    sample_path = result_dir / "samples.csv"
    if not sample_path.is_file():
        sample_path = data_dir / "samples.csv"
    sample_path = require(sample_path, "record samples")
    samples = pd.read_csv(sample_path, low_memory=False)
    row_col = ROW_COLUMN[task]
    required = {row_col, "env_index"}
    if not required.issubset(samples.columns):
        raise ValueError(f"{sample_path} lacks {sorted(required - set(samples.columns))}")
    target_col = next((c for c in ("target", "phenotype", "y") if c in samples.columns), None)
    if target_col is None:
        raise ValueError(f"{sample_path} lacks target/phenotype/y")
    y = pd.to_numeric(samples[target_col], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError("Phenotypes contain NaN/Inf")
    env_index = pd.to_numeric(samples["env_index"], errors="raise").to_numpy(dtype=np.int64)
    genotype_rows = pd.to_numeric(samples[row_col], errors="raise").to_numpy(dtype=np.int64)

    env_value = assembly.get("env_features_npz")
    env_path = resolve_recorded_path(root, env_value) if env_value else data_dir / "env_features.npz"
    env_path = require(env_path, "environment features")
    with np.load(env_path, allow_pickle=False) as archive:
        vectors = np.asarray(archive["vectors"], dtype=np.float64)
        env_ids = archive["env_ids"].astype(str).tolist()
        feature_names = archive["feature_names"].astype(str).tolist()
    if task == "fip_hgr":
        keep = [i for i, name in enumerate(feature_names) if name != "harvest_year"]
        vectors = vectors[:, keep]
        feature_names = [feature_names[i] for i in keep]
    if len(env_ids) != len(vectors) or env_index.min() < 0 or env_index.max() >= len(vectors):
        raise ValueError("Environment IDs/vectors and samples.env_index are inconsistent")
    if not np.isfinite(vectors).all():
        raise ValueError("Environment vectors contain NaN/Inf")

    unique_rows = np.unique(genotype_rows)
    if strict_profile:
        observed_profile = (len(samples), len(unique_rows), len(vectors), len(feature_names))
        expected_profile = (1048, 308, 7, 53) if task == "fip_hgr" else (len(samples), len(unique_rows), 24, 34)
        if observed_profile != expected_profile:
            raise ValueError(
                f"{task} is not the locked original Fig. 5 input: "
                f"observed (records, genotype rows, environment IDs, HSS features)={observed_profile}, "
                f"expected={expected_profile}. The 1,045-row/six-environment CV files are not a substitute "
                "for the 1,048-row/seven-environment FIP full-data attribution input."
            )
    if task == "fip_hgr":
        prepare_path = require(data_dir / "prepare_audit.json", "FIP preparation audit")
        prepare = read_json(prepare_path)
        dosage_path = require(resolve_recorded_path(root, prepare["dosage"]["path"]), "raw FIP dosage")
        with np.load(dosage_path, allow_pickle=False) as archive:
            raw = np.asarray(archive["allele2_dosage"][np.ix_(unique_rows, candidate_snps)], dtype=np.float64)
        # All-data material means, matching the full-data Fig. 5 preparation.
        means = np.nanmean(raw, axis=0)
        means[~np.isfinite(means)] = 0.0
        bad = np.flatnonzero(~np.isfinite(raw))
        if len(bad):
            raw[~np.isfinite(raw)] = means[np.where(~np.isfinite(raw))[1]]
        genotype_source = str(dosage_path)
    else:
        memmap_path = require(resolve_recorded_path(root, assembly["full_memmap"]), "G2F genotype memmap")
        matrix = np.memmap(memmap_path, dtype=np.float32, mode="r", shape=tuple(assembly["memmap_shape"]))
        raw = np.asarray(matrix[np.ix_(unique_rows, candidate_snps)], dtype=np.float64)
        median_path = require(resolve_recorded_path(root, assembly["snp_median_npy"]), "G2F SNP medians")
        medians = np.load(median_path)[candidate_snps].astype(np.float64)
        bad = ~np.isfinite(raw)
        if bad.any():
            raw[bad] = medians[np.where(bad)[1]]
        genotype_source = str(memmap_path)
    standardized_unique = standardize_columns(raw)
    row_lookup = {int(row): i for i, row in enumerate(unique_rows)}
    record_positions = np.asarray([row_lookup[int(row)] for row in genotype_rows], dtype=np.int64)
    genotype_records = standardized_unique[record_positions]
    return {
        "samples": samples, "y": y, "env_index": env_index,
        "genotype_records": genotype_records, "environment": vectors,
        "feature_names": feature_names, "env_ids": env_ids,
        "assembly_path": assembly_path, "sample_path": sample_path,
        "env_path": env_path, "genotype_source": genotype_source,
        "n_unique_genotype_rows": len(unique_rows), "target_column": target_col,
    }


def metadata_by_snp(candidates):
    excluded = {
        "flat_index", "environment_factor_position", "environment_factor_index", "environment_factor",
        "material_mean_abs_ih", "material_mean_signed_ih", "global_label_permutation_p",
        "source_global_label_p_lt_0_05", "null_exceedance_count_R100", "pass_all",
    }
    columns = [c for c in candidates.columns if c not in excluded]
    metadata = candidates[columns].drop_duplicates("snp_index").copy()
    source = candidates.groupby("snp_index", sort=True).agg(
        original_pair_count=("environment_factor", "size"),
        original_environment_factors=("environment_factor", lambda x: ";".join(sorted(set(map(str, x))))),
        source_max_material_mean_abs_ih=("material_mean_abs_ih", "max") if "material_mean_abs_ih" in candidates else ("snp_index", "size"),
    ).reset_index()
    if "material_mean_abs_ih" not in candidates:
        source = source.drop(columns=["source_max_material_mean_abs_ih"])
    return metadata.merge(source, on="snp_index", how="left", validate="one_to_one")


def shap_overlap(path: Path, final_snps, original_count):
    if not path.is_file():
        return {"status": "NOT_AVAILABLE", "path": str(path)}
    shap = pd.read_csv(path, low_memory=False)
    if not {"snp_index", "mean_abs_shap"}.issubset(shap.columns):
        return {"status": "INVALID", "path": str(path), "reason": "requires snp_index and mean_abs_shap"}
    shap = shap.copy()
    shap["snp_index"] = pd.to_numeric(shap["snp_index"], errors="raise").astype(np.int64)
    shap = shap.sort_values(["mean_abs_shap", "snp_index"], ascending=[False, True], kind="stable")
    final_snps = set(map(int, final_snps))
    n = len(final_snps)
    top_n = set(shap.head(n)["snp_index"].astype(int)) if n else set()
    top_original = set(shap.head(int(original_count))["snp_index"].astype(int))
    final_overlap = final_snps & top_n
    return {
        "status": "PASS", "path": str(path), "comparison": "equal-sized Top N; N is final SNP count",
        "final_snp_count": n, "top_n": n, "shared_snps": len(final_overlap),
        "shared_snp_indices": sorted(final_overlap),
        "percent_of_final": 100.0 * len(final_overlap) / n if n else None,
        "sensitivity_original_top_count": int(original_count),
        "sensitivity_original_top_shared_with_final": len(final_snps & top_original),
    }
