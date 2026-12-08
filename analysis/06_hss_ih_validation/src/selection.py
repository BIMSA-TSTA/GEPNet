"""Common HSS ranking, material bootstrap and global-label permutation gate."""

import math

import numpy as np


def _top_indices(values, count):
    """Largest flat entries, breaking cutoff ties by increasing pair index."""
    cutoff = np.partition(values, values.size - count)[values.size - count]
    above = np.flatnonzero(values > cutoff)
    tied = np.flatnonzero(values == cutoff)
    return np.concatenate((above, tied[:count - above.size]))


def screen_observed(material_mean_abs, bootstrap_seed, bootstrap_replicates,
                    top_fraction, stability_threshold):
    """Return observed score matrix, bootstrap frequencies and locked pairs."""
    values = np.asarray(material_mean_abs, dtype=np.float64)
    if values.ndim != 3 or min(values.shape) < 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite material × SNP × environment-feature scores.")
    if (values < 0).any():
        raise ValueError("Expected material means of absolute record IH.")
    n_materials, n_snps, n_features = values.shape
    per_material = values.reshape(n_materials, n_snps * n_features)
    observed = per_material.mean(axis=0)
    n_high = max(1, math.ceil(top_fraction * observed.size))
    is_high = np.zeros(observed.size, dtype=bool)
    is_high[_top_indices(observed, n_high)] = True
    counts = np.zeros(observed.size, dtype=np.int64)
    rng = np.random.default_rng(bootstrap_seed)
    uniformly = np.full(n_materials, 1.0 / n_materials)
    for start in range(0, bootstrap_replicates, 16):
        batch = min(16, bootstrap_replicates - start)
        multiplicities = rng.multinomial(n_materials, uniformly, size=batch)
        for bootstrap in multiplicities @ per_material:
            counts[_top_indices(bootstrap, n_high)] += 1
    frequency = counts / bootstrap_replicates
    flat = np.flatnonzero(is_high & (frequency >= stability_threshold))
    pairs = np.column_stack(np.unravel_index(flat, (n_snps, n_features)))
    return observed.reshape(n_snps, n_features), frequency.reshape(n_snps, n_features), pairs


def screen_permutations(observed, pairs, score_permutation, permutation_seed,
                        permutation_replicates, alpha):
    """Run exact pass/fail tests. Early-rejected p-values are left undefined."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    observed_locked = observed[pairs[:, 0], pairs[:, 1]]
    exceedances = np.zeros(len(pairs), dtype=np.int64)
    evaluated = np.zeros(len(pairs), dtype=np.int64)
    active = np.arange(len(pairs))
    rng = np.random.default_rng(permutation_seed)
    permutations_run = 0
    for permutation_index in range(permutation_replicates):
        if not len(active):
            break
        scores = np.asarray(score_permutation(permutation_index, rng, pairs[active]))
        if scores.shape != (len(active),) or not np.isfinite(scores).all():
            raise ValueError("Permutation returned invalid locked-pair IH scores.")
        exceedances[active] += scores >= observed_locked[active]
        evaluated[active] += 1
        permutations_run += 1
        active = active[(1 + exceedances[active]) / (permutation_replicates + 1) < alpha]
    p_values = np.full(len(pairs), np.nan)
    complete = evaluated == permutation_replicates
    p_values[complete] = (1 + exceedances[complete]) / (permutation_replicates + 1)
    return pairs[np.isfinite(p_values) & (p_values < alpha)], p_values, permutations_run
