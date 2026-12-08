"""Full genomic kernels, with exact reduction over replicated hybrid–environment cells."""

import math

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, eigh

ANALYSIS_VERSION = "multiset_v1"
GBLUP_LAMBDAS = (0.1, 1.0, 10.0, 100.0)
REACTION_NORM_PAIRS = ((1.0, 0.25), (1.0, 1.0), (1.0, 4.0), (10.0, 1.0))


def genomic_kernels(dosage, train_ids, query_ids, block_size=4096):
    """Fit SNP means and scales on unique training materials and use every marker."""
    train_ids = list(train_ids)
    query_ids = list(query_ids)
    names = list(dict.fromkeys(train_ids + query_ids))
    missing = [name for name in names if name not in dosage.mapping]
    if missing:
        raise ValueError(f"Missing {len(missing)} genotype IDs. First IDs: {missing[:10]}")
    started_by_array = [[] for _ in dosage.arrays]
    for dest, name in enumerate(names):
        array_id, source = dosage.mapping[name]
        started_by_array[array_id].append((dest, source))

    n_train = len(train_ids)
    name_index = {name: i for i, name in enumerate(names)}
    query_index = [name_index[name] for name in query_ids]
    n_snps = dosage.arrays[0].shape[1]
    if n_snps == 0 or any(a.shape[1] != n_snps for a in dosage.arrays):
        raise ValueError("Dosage matrices require an identical, nonempty marker panel.")
    cross = np.zeros((len(names), n_train), dtype=np.float64)
    for lo in range(0, n_snps, block_size):
        hi = min(n_snps, lo + block_size)
        block = np.empty((len(names), hi - lo), dtype=np.float64)
        for array, row_pairs in zip(dosage.arrays, started_by_array):
            if row_pairs:
                dest, source = zip(*row_pairs)
                block[list(dest)] = array[list(source), lo:hi]
        train = block[:n_train]
        finite = np.isfinite(train)
        n = finite.sum(axis=0)
        means = np.divide(
            np.where(finite, train, 0.0).sum(axis=0),
            n, out=np.zeros(hi - lo), where=n > 0,
        )
        np.subtract(block, means, out=block)
        block[~np.isfinite(block)] = 0.0
        scales = np.sqrt(np.mean(train ** 2, axis=0))
        scales[scales < 1e-8] = 1.0
        block /= scales
        cross += block @ train.T
    cross /= n_snps
    return cross[:n_train], cross[query_index], n_snps


def fit_gblup_candidates(train, material, target, train_ids, kg):
    """Keep the existing GBLUP convention of one training mean per material."""
    y = train.groupby(train[material].astype(str))[target].mean().reindex(train_ids).to_numpy(float)
    mean = float(np.mean(y))
    eigenvalues, eigenvectors = eigh(kg, check_finite=False)
    proj = eigenvectors.T @ (y - mean)
    for index, penalty in enumerate(GBLUP_LAMBDAS, start=1):
        alpha = eigenvectors @ (proj / (np.maximum(eigenvalues, 0) + penalty))
        yield f"gblup_{index}", penalty, None, (mean, alpha)


def reaction_norm_design(train_env, train_mat, train_e, train_y):
    # X is constant within each material–environment cell. Its intercept and
    # environmental columns therefore lie in span(Z), the cell incidence space.
    pairs = np.column_stack([train_mat, train_env])
    cells, inverse, counts = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    first_positions = np.full(len(cells), len(train_env), dtype=int)
    np.minimum.at(first_positions, inverse, np.arange(len(train_env)))
    cell_e = train_e[first_positions]
    if not np.array_equal(train_e, cell_e[inverse]):
        raise ValueError("Environment design varies within a training material–environment cell.")
    sqrt_count = np.sqrt(counts)
    cell_x = np.column_stack([np.ones(len(cells)), cell_e])
    fixed = sqrt_count[:, None] * cell_x
    y = np.bincount(inverse, weights=train_y) / sqrt_count
    return cells, sqrt_count, fixed, y


def solve_reaction_norm(kg, e_vectors, design, penalty, rho):
    """Solve the full record kernel exactly in the orthonormal cell space.

    If D is the cell count diagonal, factor sqrt(D) K_cell sqrt(D) + λI.
    The orthogonal complement of this space is λI and has no contribution
    to the GLS fixed effects or to new-record predictions.
    """
    cells, sqrt_count, fixed, y = design
    material, environment = cells.T
    q = e_vectors.shape[1]
    ke = (e_vectors @ e_vectors.T) / q
    n = len(cells)
    covariance = np.empty((n, n), dtype=np.float64, order="F")
    # Generate columns in blocks to avoid holding several copies of the 40k² matrix.
    for lo in range(0, n, 256):
        hi = min(lo + 256, n)
        block = kg[np.ix_(material, material[lo:hi])]
        block *= 1.0 + rho * ke[np.ix_(environment, environment[lo:hi])]
        block *= sqrt_count[:, None]
        block *= sqrt_count[lo:hi][None, :]
        covariance[:, lo:hi] = block
    diagonal = np.arange(n)
    covariance[diagonal, diagonal] += penalty

    right = np.column_stack([y, fixed])
    cholesky = cho_factor(covariance, lower=True, overwrite_a=True, check_finite=False)
    inverse_y, inverse_x = np.split(cho_solve(cholesky, right, check_finite=False), [1], axis=1)
    beta = np.linalg.lstsq(fixed.T @ inverse_x, fixed.T @ inverse_y[:, 0], rcond=None)[0]
    alpha = inverse_y[:, 0] - inverse_x @ beta
    # Check the compressed normal equation without keeping the covariance.
    weights = np.zeros((kg.shape[0], len(e_vectors)), dtype=np.float64)
    weights[material, environment] = sqrt_count * alpha
    main = kg @ weights.sum(axis=1)
    interaction = (kg @ weights) @ ke.T
    lhs = sqrt_count * (main[material] + rho * interaction[material, environment]) + penalty * alpha
    resid = y - fixed @ beta
    relative_residual = float(np.linalg.norm(lhs - resid) / max(np.linalg.norm(resid), 1e-12))
    if not math.isfinite(relative_residual) or relative_residual > 1e-7:
        raise RuntimeError(
            f"Reaction norm residual check failed for lambda={penalty}, rho={rho}: {relative_residual:.3g}"
        )
    return beta, weights.sum(axis=1), weights @ e_vectors / q, relative_residual


def predict_reaction_norm(candidate, cross, query_positions, query_e, rho):
    beta, main_coefficients, interaction_coefficients, _ = candidate
    main = cross @ main_coefficients
    interactions = cross @ interaction_coefficients
    return (
        beta[0] + query_e @ beta[1:] + main[query_positions]
        + rho * np.einsum("ij,ij->i", interactions[query_positions], query_e)
    )


def select_on_validation(history):
    ranked = [
        row for row in history
        if math.isfinite(row["validation"]["macro_pcc"])
    ]
    # max returns the first candidate at an exact tie, i.e. the declared order.
    return max(ranked, key=lambda row: row["validation"]["macro_pcc"], default=None)
