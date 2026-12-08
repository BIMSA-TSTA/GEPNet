"""Tensor-product ridge regression and exact SNP–environment IH for panels A/B."""

from __future__ import annotations

import numpy as np

from selection import screen_observed, screen_permutations


class TensorRidge:
    """Fit a model with genotype, environment and linear/quadratic G×E terms.

    In a complete material-by-environment design, the predictor matrices are
    A = [1, G] and B = [1, E, standardized E²]. Fitting coefficients W minimizes
    ||Y - A W B.T||² + penalty ||W||². The dual solution uses the eigensystems of
    the two smaller Gram matrices and reuses them for every permuted phenotype.
    """

    def __init__(self, raw_genotype, environment, genotype_reference, ridge_lambda):
        if not np.isfinite(ridge_lambda) or ridge_lambda <= 0:
            raise ValueError("ridge_lambda must be finite and positive")
        genotype_mean = raw_genotype.mean(axis=0)
        genotype_scale = raw_genotype.std(axis=0)
        genotype_scale[genotype_scale <= 1e-12] = 1.0
        genotype = (raw_genotype - genotype_mean) / genotype_scale
        baseline = (genotype_reference - genotype_mean) / genotype_scale
        self.genotype_path_lengths = np.abs(genotype - baseline)

        square = environment**2
        self.square_scale = square.std(axis=0)
        self.square_scale[self.square_scale <= 1e-12] = 1.0
        standardized_square = (square - square.mean(axis=0)) / self.square_scale
        n_materials, n_snps = genotype.shape
        n_environments, n_features = environment.shape
        design_genotype = np.column_stack((np.ones(n_materials), genotype))
        design_environment = np.column_stack(
            (np.ones(n_environments), environment, standardized_square)
        )
        genotype_eigenvalues, self.genotype_eigenvectors = np.linalg.eigh(
            design_genotype @ design_genotype.T
        )
        environment_eigenvalues, self.environment_eigenvectors = np.linalg.eigh(
            design_environment @ design_environment.T
        )
        self.penalty = float(ridge_lambda * n_snps * (2 * n_features))
        self.denominator = (
            np.maximum(genotype_eigenvalues[:, None], 0.0)
            * np.maximum(environment_eigenvalues[None, :], 0.0)
            + self.penalty
        )
        self.genotype_projection = genotype.T @ self.genotype_eigenvectors
        self.linear_projection = self.environment_eigenvectors.T @ environment
        self.quadratic_projection = (
            self.environment_eigenvectors.T @ standardized_square
        ) / self.square_scale

    def spectral_fit(self, phenotype):
        rotated = self.genotype_eigenvectors.T @ phenotype @ self.environment_eigenvectors
        return rotated / self.denominator

    def interaction_coefficients(self, spectral_fit, pairs=None):
        """Return coefficients of G×E and G×E² in the original E coordinates."""
        if pairs is None:
            left = self.genotype_projection @ spectral_fit
            return left @ self.linear_projection, left @ self.quadratic_projection
        snps, features = pairs.T
        selected_left = self.genotype_projection[snps, :] @ spectral_fit
        linear = np.einsum("ke,ek->k", selected_left, self.linear_projection[:, features])
        quadratic = np.einsum(
            "ke,ek->k", selected_left, self.quadratic_projection[:, features]
        )
        return linear, quadratic


def environment_integrated_attribution(linear, quadratic, environment, reference):
    """Return IH divided by Δg for all environments and supplied coefficients.

    For f(g,e) = b*g*e + c*g*e², the mixed derivative is b+2*c*e.
    Along the IH path, e = e_ref+u*v*Δe. Integrals of u*v and (u*v)²
    over the unit square are 1/4 and 1/9. The remaining factor Δg is
    applied per material by the caller. Main effects contribute zero.
    """
    delta = environment - reference
    return delta * ((linear + 2 * quadratic * reference) / 4 + 2 * quadratic * delta / 9)


def run_ridge_hss(
    genotype,
    environment,
    phenotype,
    genotype_reference,
    environment_reference,
    *,
    bootstrap_seed,
    permutation_seed,
    bootstrap_replicates=100,
    permutation_replicates=100,
    ridge_lambda=1.0,
    top_fraction=0.01,
    stability_threshold=0.99,
    alpha=0.01,
):
    """Fit observed and globally permuted outcomes, then apply the HSS gates.

    Each material has one record per environment. Material scores average
    absolute record IH across its environments. The ridge multiplier is scaled
    by the number of G×linear and G×quadratic coefficients so that increasing
    the simulated SNP panel does not implicitly eliminate regularization.
    """
    genotype = np.asarray(genotype, dtype=np.float64)
    environment = np.asarray(environment, dtype=np.float64)
    phenotype = np.asarray(phenotype, dtype=np.float64)
    genotype_reference = np.asarray(genotype_reference, dtype=np.float64)
    environment_reference = np.asarray(environment_reference, dtype=np.float64)
    if genotype.ndim != 2 or environment.ndim != 2:
        raise ValueError("genotype and environment must be two-dimensional")
    n_materials, n_snps = genotype.shape
    n_environments, n_features = environment.shape
    if min(n_materials, n_snps, n_environments, n_features) == 0:
        raise ValueError("genotype and environment axes must be nonempty")
    if phenotype.shape != (n_materials, n_environments):
        raise ValueError("phenotype must have the complete material-by-environment shape")
    if genotype_reference.shape != (n_snps,) or environment_reference.shape != (n_features,):
        raise ValueError("reference vectors must match the corresponding predictor axes")
    if not all(
        np.isfinite(values).all()
        for values in (genotype, environment, phenotype, genotype_reference, environment_reference)
    ):
        raise ValueError("ridge IH requires finite predictors, phenotypes, and references")

    model = TensorRidge(genotype, environment, genotype_reference, ridge_lambda)
    fit = model.spectral_fit(phenotype)
    linear, quadratic = model.interaction_coefficients(fit)
    record_effect = environment_integrated_attribution(
        linear, quadratic, environment[:, None, :], environment_reference
    )
    environment_mean_abs = np.abs(record_effect).mean(axis=0)
    material_mean_abs = model.genotype_path_lengths[:, :, None] * environment_mean_abs
    observed, frequency, candidates = screen_observed(
        material_mean_abs, bootstrap_seed, bootstrap_replicates, top_fraction, stability_threshold
    )
    mean_genotype_path = model.genotype_path_lengths.mean(axis=0)
    labels = phenotype.ravel()

    def score_permutation(_index, rng, pairs):
        shuffled = labels[rng.permutation(len(labels))].reshape(phenotype.shape)
        null_fit = model.spectral_fit(shuffled)
        linear_terms, quadratic_terms = model.interaction_coefficients(null_fit, pairs)
        snps, features = pairs.T
        ih = environment_integrated_attribution(
            linear_terms, quadratic_terms, environment[:, features], environment_reference[features]
        )
        return np.abs(ih).mean(axis=0) * mean_genotype_path[snps]

    selected, p_values, permutations_run = screen_permutations(
        observed, candidates, score_permutation, permutation_seed, permutation_replicates, alpha
    )
    return {
        "mean_abs_ih": observed,
        "bootstrap_frequency": frequency,
        "high_stable_pairs": candidates,
        "selected_pairs": selected,
        "p_values": p_values,
        "permutations_run": permutations_run,
        "ridge_penalty": model.penalty,
    }
