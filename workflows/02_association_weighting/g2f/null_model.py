"""Train-only full EMMAX null fit with exact material-space whitening.

Let Z be the record-to-hybrid incidence matrix and D = Z.T @ Z its
diagonal of record counts. If K is the hybrid kinship, Z K Z.T has
the same nonzero spectrum as sqrt(D) K sqrt(D). Its orthogonal
complement has eigenvalue zero. We use this identity to apply the
same symmetric record-space whitening without forming a record-by-
record matrix.
"""
from dataclasses import dataclass
import math
import time

import numpy as np
import pandas as pd
from scipy import linalg

RIDGE = 1e-8
N_PCS = 3
DELTA_GRID = np.logspace(-3.0, 3.0, 41)
RANK_TOLERANCE = 1e-10
SCALE_TOLERANCE = 1e-12


def _marker_indices(indices, n_snps):
    columns = np.asarray(indices)
    if columns.ndim != 1 or columns.dtype.kind not in "iu" or not len(columns):
        raise ValueError("Expected a nonempty, one-dimensional array of integer marker indices.")
    if columns.min() < 0 or columns.max() >= n_snps:
        raise ValueError("Marker indices are outside the genotype matrix.")
    return columns.astype(np.intp, copy=False)


def _standardized_markers(genotype, genotype_rows, columns):
    # Impute and scale across unique training hybrids only. Missing values
    # equal the training mean, so centered missing values become exactly 0.
    values = np.asarray(genotype[np.ix_(genotype_rows, columns)], dtype=np.float64)
    finite = np.isfinite(values)
    present = finite.sum(axis=0)
    np.copyto(values, 0.0, where=~finite)
    means = np.divide(values.sum(axis=0), present, out=np.zeros(len(columns)), where=present > 0)
    values -= means
    np.copyto(values, 0.0, where=~finite)
    sd = np.sqrt(np.einsum("ij,ij->j", values, values) / len(values))
    return values / np.where(sd > SCALE_TOLERANCE, sd, 1.0)


def _material_grams(genotype, genotype_rows, counts, block_size, marker_indices):
    n_materials = len(genotype_rows)
    pc_gram = np.zeros((n_materials, n_materials), dtype=np.float64)
    weighted_kinship = np.zeros_like(pc_gram)
    total = int(counts.sum())
    sqrt_counts = np.sqrt(counts)
    last_report = -1
    for start in range(0, len(marker_indices), block_size):
        columns = marker_indices[start : start + block_size]
        x = _standardized_markers(genotype, genotype_rows, columns)
        pc_gram += x @ x.T
        record_mean = (counts @ x) / total
        weighted_x = sqrt_counts[:, None] * (x - record_mean)
        record_scale = np.sqrt(np.einsum("ij,ij->j", weighted_x, weighted_x) / total)
        weighted_x /= np.where(record_scale > SCALE_TOLERANCE, record_scale, 1.0)
        weighted_kinship += weighted_x @ weighted_x.T
        stop = start + len(columns)
        completed = 10 * stop // len(marker_indices)
        if completed > last_report:
            print(f"NULL GRM markers {stop:,}/{len(marker_indices):,}", flush=True)
            last_report = completed
    weighted_kinship /= len(marker_indices)
    return pc_gram, weighted_kinship


def _drop_first_environments(environments):
    levels, groups = np.unique(np.asarray(environments, dtype=str), return_inverse=True)
    one_hot = np.zeros((len(groups), len(levels) - 1), dtype=np.float64)
    valid = groups > 0
    one_hot[np.flatnonzero(valid), groups[valid] - 1] = 1
    return one_hot, levels.tolist()


def _aggregate_orthonormal(values, material_rows, sqrt_counts):
    sums = np.zeros((len(sqrt_counts), values.shape[1]), dtype=np.float64)
    np.add.at(sums, material_rows, values)
    return sums / sqrt_counts[:, None]


def _fit_delta(y, covariates, material_rows, sqrt_counts, eigvals, eigvecs):
    data = np.column_stack([covariates, y])
    projected = _aggregate_orthonormal(data, material_rows, sqrt_counts)
    orthogonal = data - (projected / sqrt_counts[:, None])[material_rows]
    # One QR compresses the orthogonal complement's sufficient least-squares
    # data. Its entire covariance is (ridge + delta) I for every grid point.
    r = linalg.qr(orthogonal, mode="r", check_finite=False)[0][: data.shape[1]]
    projected = eigvecs.T @ projected
    n = len(y)
    rows = []
    for delta in DELTA_GRID:
        variance = eigvals + RIDGE + delta
        orthogonal_variance = RIDGE + delta
        weighted = np.vstack([projected / np.sqrt(variance[:, None]), r / np.sqrt(orthogonal_variance)])
        design, response = weighted[:, :-1], weighted[:, -1]
        coefficients = linalg.lstsq(design, response, check_finite=False)[0]
        error = response - design @ coefficients
        rss = max(float(error @ error), 1e-12)
        log_det = float(np.log(variance).sum() + (n - len(sqrt_counts)) * np.log(orthogonal_variance))
        rows.append({"delta": float(delta), "null_nll": log_det + n * math.log(rss / n), "rss": rss})
    grid = pd.DataFrame(rows)
    best = float(grid.loc[grid["null_nll"].idxmin(), "delta"])
    return best, grid


@dataclass
class NullModel:
    delta: float
    delta_grid: pd.DataFrame
    q_base: np.ndarray
    y_res: np.ndarray
    env_w: np.ndarray
    audit: dict
    _genotype: np.ndarray
    _genotype_rows: np.ndarray
    _sqrt_counts: np.ndarray
    _material_whitener: np.ndarray
    _material_rows: np.ndarray
    _environment_dummies: np.ndarray
    _orthogonal_scale: float
    _correction: np.ndarray

    def whiten_marker_block(self, start_indices):
        """Return symmetric-whitened marker values, one row per train hybrid."""
        columns = _marker_indices(start_indices, self._genotype.shape[1])
        x = _standardized_markers(self._genotype, self._genotype_rows, columns)
        return (self._material_whitener @ (self._sqrt_counts[:, None] * x)) / self._sqrt_counts[:, None]

    def whiten_record_block(self, values):
        """Apply the fitted symmetric record-space whitener to raw records."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] != len(self._material_rows):
            raise ValueError("Raw record block must have one row per training record.")
        projected = np.zeros((len(self._sqrt_counts), values.shape[1]), dtype=np.float64)
        np.add.at(projected, self._material_rows, values)
        projected /= self._sqrt_counts[:, None]
        return (
            self._orthogonal_scale * values
            + ((self._correction @ projected) / self._sqrt_counts[:, None])[self._material_rows]
        )

    def whiten_marker_records(self, marker_indices):
        """Whiten raw SNP columns expanded from hybrid to training records."""
        columns = _marker_indices(marker_indices, self._genotype.shape[1])
        x_material = _standardized_markers(self._genotype, self._genotype_rows, columns)
        return self.whiten_record_block(x_material[self._material_rows])

    def whiten_interaction_records(self, marker_indices):
        """Whiten raw SNP-by-environment columns in record space.

        The interaction is formed first as x_raw * E_raw for each environment
        dummy, then every resulting column is transformed by the same fitted
        record-space whitener. This is the standard design-matrix operation.
        """
        columns = _marker_indices(marker_indices, self._genotype.shape[1])
        x_material = _standardized_markers(self._genotype, self._genotype_rows, columns)
        x_records = x_material[self._material_rows]
        n, block, q = len(self._material_rows), len(columns), self._environment_dummies.shape[1]
        if q == 0:
            raise ValueError("The training partition needs at least two environments for G×E GWAS.")
        raw_interaction = (x_records[:, :, None] * self._environment_dummies[:, None, :]).reshape(n, block * q)
        whitened = self.whiten_record_block(raw_interaction)
        return whitened.reshape(n, block, q)


def fit_null(inputs, block_size, marker_indices):
    """Fit a full training-only null and preserve symmetric whitening for G×E."""
    start_time = time.perf_counter()
    if block_size < 1:
        raise ValueError("The null marker block size must be positive.")
    genotype = inputs.genotype
    genotype_rows = np.asarray(inputs.genotype_rows, dtype=np.intp)
    material_rows = np.asarray(inputs.material_rows, dtype=np.intp)
    y = np.asarray(inputs.y, dtype=np.float64)
    if genotype.ndim != 2 or genotype_rows.ndim != 1 or not len(genotype_rows):
        raise ValueError("Expected a dosage matrix and a nonempty training hybrid index.")
    if genotype_rows.min() < 0 or genotype_rows.max() >= genotype.shape[0]:
        raise ValueError("Training hybrid index lies outside the dosage matrix.")
    if len(np.unique(genotype_rows)) != len(genotype_rows):
        raise ValueError("Training hybrid genotype rows must be unique.")
    if y.ndim != 1 or material_rows.ndim != 1 or len(y) < 4 or len(y) != len(material_rows):
        raise ValueError("Phenotype and training record-to-hybrid indices must be aligned vectors.")
    if not np.isfinite(y).all() or float(y.std()) <= SCALE_TOLERANCE:
        raise ValueError("Training phenotypes must be finite and nonconstant.")
    if material_rows.min() < 0 or material_rows.max() >= len(genotype_rows):
        raise ValueError("Record-to-hybrid indices reference absent training hybrids.")
    if len(inputs.environments) != len(y):
        raise ValueError("Environment IDs must align with training phenotypes.")
    counts = np.bincount(material_rows, minlength=len(genotype_rows)).astype(float)
    if not (counts > 0).all():
        raise ValueError("An indexed training hybrid has no training records.")
    markers = _marker_indices(marker_indices, genotype.shape[1])
    if len(np.unique(markers)) != len(markers):
        raise ValueError("Kinship marker panel must not contain duplicate columns.")
    sqrt_counts = np.sqrt(counts)
    y = (y - y.mean()) / y.std()
    env_dummies, levels = _drop_first_environments(inputs.environments)
    pc_gram, weighted_kinship = _material_grams(genotype, genotype_rows, counts, block_size, markers)

    n_materials = len(genotype_rows)
    pc_values, pc_vectors = linalg.eigh(
        pc_gram, subset_by_index=[max(0, n_materials - N_PCS), n_materials - 1], check_finite=False,
    )
    order = np.arange(len(pc_values) - 1, -1, -1)
    pc_values = np.maximum(pc_values[order], 0)
    scores = pc_vectors[:, order] * np.sqrt(pc_values)[None, :]
    record_pcs = scores[material_rows]
    pc_sd = record_pcs.std(axis=0)
    usable = pc_sd > SCALE_TOLERANCE
    record_pcs = (record_pcs[:, usable] - record_pcs[:, usable].mean(axis=0)) / pc_sd[usable]
    del pc_gram

    covariates = np.column_stack([np.ones(len(y)), env_dummies, record_pcs])
    print(f"NULL eigendecomposition: {n_materials:,} train hybrids, {len(y):,} train records", flush=True)
    eigvals, eigvecs = linalg.eigh(weighted_kinship, check_finite=False, driver="evd")
    eigvals = np.maximum(eigvals, 0)
    del weighted_kinship
    delta, grid = _fit_delta(y, covariates, material_rows, sqrt_counts, eigvals, eigvecs)
    full_scale = 1.0 / np.sqrt(eigvals + RIDGE + delta)
    orthogonal_scale = 1.0 / np.sqrt(RIDGE + delta)
    whitener = (eigvecs * full_scale[None, :]) @ eigvecs.T
    correction = whitener.copy()
    correction.flat[:: n_materials + 1] -= orthogonal_scale

    design = np.column_stack([covariates, y])
    projected = _aggregate_orthonormal(design, material_rows, sqrt_counts)
    design_w = orthogonal_scale * design + ((correction @ projected) / sqrt_counts[:, None])[material_rows]
    cov_w = design_w[:, :-1]
    yw = design_w[:, -1]
    q, r, _ = linalg.qr(cov_w, mode="economic", pivoting=True, check_finite=False)
    rank_base = int(np.count_nonzero(np.abs(np.diag(r)) > RANK_TOLERANCE))
    if rank_base >= len(y) - 2:
        raise ValueError("Train-only full EMMAX null leaves too few residual degrees of freedom.")
    q_base = np.ascontiguousarray(q[:, :rank_base])
    y_res = yw - q_base @ (q_base.T @ yw)
    if not np.isfinite(y_res).all() or float(y_res @ y_res) <= SCALE_TOLERANCE:
        raise ValueError("Null residual variance is too small for a marker test.")
    env_w = np.ascontiguousarray(cov_w[:, 1 : len(levels)])
    audit = {
        "whitening": "symmetric record-space (K + delta I)^(-1/2) via exact hybrid incidence reduction",
        "null_fit": "profile maximum likelihood over fixed delta grid",
        "kinship_model": "training-record-standardized dosage using all markers in the selected kinship panel",
        "kinship_marker_count": len(markers),
        "kinship_ridge": RIDGE,
        "selected_delta": delta,
        "n_train_records": len(y),
        "n_train_materials": n_materials,
        "environment_levels": levels,
        "environment_terms": levels[1:],
        "n_pcs_requested": N_PCS,
        "n_pcs_used": int(usable.sum()),
        "pc_singular_values": np.sqrt(pc_values[usable]).tolist(),
        "base_design_columns": covariates.shape[1],
        "base_design_rank": rank_base,
        "base_rank_tolerance": RANK_TOLERANCE,
        "training_only": True,
        "null_elapsed_seconds": time.perf_counter() - start_time,
    }
    print(f"NULL selected delta={delta:.6g}, base rank={rank_base}, elapsed={audit['null_elapsed_seconds']:.1f} s", flush=True)
    return NullModel(
        delta, grid, q_base, y_res, env_w, audit, genotype, genotype_rows, sqrt_counts,
        whitener, material_rows, np.ascontiguousarray(env_dummies), orthogonal_scale, correction,
    )
