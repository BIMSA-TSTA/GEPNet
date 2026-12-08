"""Second-stage environment assignment and within-environment permutation gate."""
from __future__ import annotations

import numpy as np


def standardize_genotype(raw):
    mean, std = raw.mean(axis=0), raw.std(axis=0)
    std[std <= 1e-12] = 1.0
    return (raw - mean) / std


def environment_bases(environment):
    square = environment**2
    scale = square.std(axis=0)
    scale[scale <= 1e-12] = 1.0
    return environment, (square - square.mean(axis=0)) / scale


def residualize_environment(phenotype, environment):
    design = np.column_stack((np.ones(environment.shape[0]), environment))
    beta = np.linalg.lstsq(design, phenotype.sum(axis=0), rcond=None)[0]
    return phenotype - (design @ beta)[None, :]


def normalized_scores(raw_genotype, environment, phenotype):
    """Maximum normalized linear/quadratic interaction score for every pair."""
    genotype = standardize_genotype(raw_genotype)
    residual = residualize_environment(phenotype, environment)
    group_sums = genotype.T @ residual
    group_squares = np.sum(genotype**2, axis=0)
    residual_ss = float(np.sum(residual**2))
    scores = []
    for basis in environment_bases(environment):
        numerator = group_sums @ basis
        denominator = np.sqrt(
            group_squares[:, None] * np.sum(basis**2, axis=0)[None, :] * residual_ss
        )
        denominator[denominator <= 1e-12] = 1.0
        scores.append(np.abs(numerator / denominator))
    return np.maximum(scores[0], scores[1])


def candidate_scores(genotype, phenotype, environment, candidates):
    """Normalized scores for selected pairs, using only required SNP columns."""
    residual = residualize_environment(phenotype, environment)
    snps, features = np.asarray(candidates, dtype=int).T
    group_sums = genotype[:, snps].T @ residual
    residual_ss = float(np.sum(residual**2))
    group_squares = np.sum(genotype[:, snps]**2, axis=0)
    scores = []
    for basis in environment_bases(environment):
        numerator = np.sum(group_sums * basis[:, features].T, axis=1)
        denominator = np.sqrt(
            group_squares * np.sum(basis**2, axis=0)[features] * residual_ss
        )
        denominator[denominator <= 1e-12] = 1.0
        scores.append(np.abs(numerator / denominator))
    return np.maximum(scores[0], scores[1])


def maximum_scores(genotype, phenotype, environment, snps):
    """Maximum linear/quadratic score over all environment features per SNP."""
    residual = residualize_environment(phenotype, environment)
    group_sums = genotype[:, snps].T @ residual
    residual_ss = float(np.sum(residual**2))
    group_squares = np.sum(genotype[:, snps]**2, axis=0)
    scores = []
    for basis in environment_bases(environment):
        numerator = group_sums @ basis
        denominator = np.sqrt(
            group_squares[:, None] * np.sum(basis**2, axis=0)[None, :] * residual_ss
        )
        denominator[denominator <= 1e-12] = 1.0
        scores.append(np.abs(numerator / denominator))
    return np.maximum(scores[0], scores[1]).max(axis=1)


def assign_and_gate(raw_genotype, environment, phenotype, joint_selected_pairs,
                    permutation_seed, permutation_replicates=999, alpha=0.002):
    """Assign environments and test against a selection-aware maximum null."""
    scores = normalized_scores(raw_genotype, environment, phenotype)
    remapped = np.asarray([
        (snp, int(np.argmax(scores[snp])))
        for snp in sorted({int(snp) for snp, _ in joint_selected_pairs})
    ], dtype=np.int64).reshape(-1, 2)
    if not len(remapped):
        empty = np.empty((0, 2), dtype=np.int64)
        return empty, empty, scores, np.array([])
    genotype = standardize_genotype(raw_genotype)
    snps = remapped[:, 0]
    observed = maximum_scores(genotype, phenotype, environment, snps)
    exceedances = np.zeros(len(remapped), dtype=np.int64)
    rng = np.random.default_rng(permutation_seed)
    for _ in range(permutation_replicates):
        shuffled = phenotype.copy()
        for environment_id in range(shuffled.shape[1]):
            shuffled[:, environment_id] = shuffled[
                rng.permutation(shuffled.shape[0]), environment_id
            ]
        # Repeat the feature maximization under every permutation. A fixed-pair
        # null would ignore the selection made by argmax and be anti-conservative.
        permuted = maximum_scores(genotype, shuffled, environment, snps)
        exceedances += permuted >= observed
    p_values = (1 + exceedances) / (permutation_replicates + 1)
    selected = remapped[p_values < alpha]
    return selected, remapped, scores, p_values
