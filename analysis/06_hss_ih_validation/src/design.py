"""Deterministic data and manifest for the three HSS-IH panels."""

from itertools import product

import numpy as np


BASE_SEED = 3407
ENVIRONMENTS = (5, 10, 20)
HERITABILITIES = (0.30, 0.50, 0.70)
EFFECTS = (0.10, 0.30, 0.50)
MECHANISMS = ("linear", "quadratic", "omitted", "null")
MECHANISM_IDS = {name: index for index, name in enumerate(MECHANISMS)}
CENTER = (10, 0.50, 0.30)


def screening_settings(smoke=False):
    if smoke:
        return dict(bootstrap_replicates=4, permutation_replicates=3,
                    top_fraction=0.10, stability_threshold=0.75, alpha=0.30)
    return dict(bootstrap_replicates=100, permutation_replicates=100,
                top_fraction=0.01, stability_threshold=0.99, alpha=0.01)


def second_stage_settings(smoke=False):
    if smoke:
        return dict(permutation_replicates=3, alpha=0.30)
    return dict(permutation_replicates=999, alpha=0.002)


def iter_tasks(smoke=False):
    """Yield independent CPU cases and matching original-model GPU cases."""
    linear = list(product(ENVIRONMENTS, HERITABILITIES, EFFECTS))
    null = list(product(ENVIRONMENTS, HERITABILITIES, (0.0,)))
    if smoke:
        linear, null = [CENTER], [(CENTER[0], CENTER[1], 0.0)]
    cpu = [(a, "A", "linear", 1 if smoke else 20) for a in linear]
    cpu += [(a, "A", "null", 1 if smoke else 50) for a in null]
    cpu += [(CENTER, "B", m, 1 if smoke else 20) for m in ("quadratic", "omitted")]
    gpu = [
        ((CENTER[0], CENTER[1], 0.0 if m == "null" else CENTER[2]),
         "C", m, 1 if smoke else 10)
        for m in MECHANISMS
    ]
    for prefix, model, designs in (("ab", "ridge", cpu),):
        index = 0
        for (n_environments, h2, effect), panel, mechanism, repeats in designs:
            for replicate in range(repeats):
                yield {
                    "task_id": f"{prefix}_{index:04d}",
                    "panel": panel,
                    "model": model,
                    "mechanism": mechanism,
                    "n_environments": n_environments,
                    "h2": h2,
                    "effect": effect,
                    "replicate": replicate,
                    "pair_id": f"{mechanism}_E{n_environments}_h{h2:.2f}_b{effect:.2f}_r{replicate:03d}",
                }
                index += 1


def task_seed(task, stream):
    """Panel-independent seeds pair ridge and GEPNet on data and resampling."""
    entropy = [
        BASE_SEED, task["n_environments"], round(100 * task["h2"]),
        round(100 * task["effect"]), MECHANISM_IDS[task["mechanism"]],
        task["replicate"], stream,
    ]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def standardize(values, axis=0):
    scale = values.std(axis=axis, keepdims=True)
    return (values - values.mean(axis=axis, keepdims=True)) / np.where(scale > 1e-12, scale, 1.0)


def simulate(task, smoke=False):
    """Generate a balanced material-by-environment grid; truth is kept out of fitting."""
    rng = np.random.default_rng(task_seed(task, stream=0))
    n_materials, n_snps, n_features, n_planted, n_main = (
        (20, 24, 4, 3, 5) if smoke else (500, 1000, 15, 20, 20)
    )
    n_environments = task["n_environments"]
    maf = rng.uniform(0.15, 0.45, size=n_snps)
    raw_genotype = rng.binomial(2, maf, size=(n_materials, n_snps)).astype(np.float64)
    genotype = standardize(raw_genotype)
    environment = standardize(rng.normal(size=(n_environments, n_features)))

    usable = np.flatnonzero(raw_genotype.std(axis=0) > 0)
    causal = rng.choice(usable, size=n_main + n_planted, replace=False)
    main_snps, interaction_snps = causal[:n_main], causal[n_main:]
    # Match generated arrays on Slurm tasks with different BLAS thread counts.
    genetic_main = np.einsum("ij,j->i", genotype[:, main_snps], rng.normal(0, 0.15, size=n_main))
    environment_main = np.einsum("ij,j->i", environment, rng.normal(0, 0.30, size=n_features))
    genetic_signal = np.broadcast_to(genetic_main[:, None], (n_materials, n_environments)).copy()
    true_pairs = np.empty((0, 2), dtype=np.int64)
    proxy_pairs = np.empty((0, 2), dtype=np.int64)
    true_snps = np.empty(0, dtype=np.int64)
    latent_proxy_correlation = None

    mechanism = task["mechanism"]
    if mechanism != "null":
        signs = rng.choice((-1.0, 1.0), size=n_planted)
        if mechanism == "omitted":
            proxy_feature = 0
            proxy = environment[:, proxy_feature]
            independent = standardize(rng.normal(size=n_environments))
            projection = np.sum(proxy * independent) / np.sum(proxy**2)
            independent = standardize(independent - proxy * projection)
            rho = 0.70
            latent = rho * proxy + np.sqrt(1.0 - rho**2) * independent
            factors = np.broadcast_to(latent[:, None], (n_environments, n_planted))
            proxy_pairs = np.column_stack((interaction_snps, np.full(n_planted, proxy_feature)))
            latent_proxy_correlation = float(np.corrcoef(latent, proxy)[0, 1])
        else:
            feature_indices = rng.integers(n_features, size=n_planted)
            factors = environment[:, feature_indices]
            if mechanism == "quadratic":
                factors = standardize(factors**2)
            true_pairs = np.column_stack((interaction_snps, feature_indices))
        true_snps = interaction_snps
        genetic_signal += task["effect"] * np.einsum(
            "ij,kj->ik", genotype[:, interaction_snps] * signs, factors
        )

    # Target h² is the genetic (G + G×E) variance fraction after accounting for E.
    noise_sd = genetic_signal.std() * np.sqrt((1.0 - task["h2"]) / task["h2"])
    residual = rng.normal(0.0, noise_sd, size=genetic_signal.shape)
    phenotype = genetic_signal + environment_main[None, :] + residual
    empirical_h2 = np.var(genetic_signal) / (np.var(genetic_signal) + np.var(residual))
    return {
        "genotype": raw_genotype,
        "environment": environment,
        "phenotype": phenotype,
        "true_pairs": true_pairs,
        "true_snps": true_snps,
        "proxy_pairs": proxy_pairs,
        "empirical_h2": float(empirical_h2),
        "latent_proxy_correlation": latent_proxy_correlation,
    }
