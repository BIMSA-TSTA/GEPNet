#!/usr/bin/env python3
"""Paired correlated-environment simulation for the unified three-stage HSS-IH pipeline.

Preserves all original grid parameters (500 materials, 1000 SNPs, 15 environments,
20 planted GxE SNPs, 20 main-effect SNPs, E in {10,20}, h2 in {0.3,0.5,0.7},
effect in {0.1,0.3,0.5}, rho in {0.0,0.3,0.7,0.9}, 20 replicates/cell = 1,440 runs).

Fixes the baseline inconsistency of the single-factor correlated script: instead of
stacking all 20 planted SNPs onto a single environment E0 (which inflated marginal
false positives even at rho=0.0), the 15 observed environments contain 7 correlated
driver-decoy pairs (2k, 2k+1) with exact correlation rho, and the 20 planted GxE SNPs
are distributed across the 7 driver environments. Every planted SNP still has an
observed decoy environment correlated at rho.
"""
from __future__ import annotations

import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import collections
import concurrent.futures
import csv
import json
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from design import screening_settings, second_stage_settings, standardize  # noqa: E402
from ridge_ih import run_ridge_hss  # noqa: E402
from two_stage import assign_and_gate  # noqa: E402

BASE_SEED = 3407
ENVIRONMENTS = (10, 20)
HERITABILITIES = (0.30, 0.50, 0.70)
EFFECTS = (0.10, 0.30, 0.50)
RHOS = (0.0, 0.30, 0.70, 0.90)
CENTER = (20, 0.50, 0.30)


def seed_for(task: dict, stream: int) -> int:
    entropy = [
        BASE_SEED + 173,
        task["n_environments"],
        round(100 * task["h2"]),
        round(100 * task["effect"]),
        round(100 * task["rho"]),
        task["replicate"],
        stream,
    ]
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def iter_tasks(smoke: bool = False, repeats: int = 20) -> list[dict]:
    tasks = []
    grid = [CENTER] if smoke else list(product(ENVIRONMENTS, HERITABILITIES, EFFECTS))
    n_rep = 2 if smoke else repeats
    for n_environments, h2, effect in grid:
        for rho in RHOS:
            for replicate in range(n_rep):
                tasks.append({
                    "task_id": (
                        f"corrpair_E{n_environments}_h{round(100 * h2):02d}_b{round(100 * effect):02d}"
                        f"_rho{round(100 * rho):03d}_rep{replicate:03d}"
                    ),
                    "mechanism": "correlated_paired",
                    "n_environments": n_environments,
                    "h2": h2,
                    "effect": effect,
                    "rho": rho,
                    "replicate": replicate,
                })
    return tasks


def simulate(task: dict) -> dict:
    """Plant 20 GxE SNPs distributed across 7 driver environments, each paired with a rho-correlated decoy."""
    rng = np.random.default_rng(seed_for(task, 0))
    n_materials, n_snps, n_features, n_planted, n_main = 500, 1000, 15, 20, 20
    n_environments = int(task["n_environments"])
    rho = float(task["rho"])

    maf = rng.uniform(0.15, 0.45, size=n_snps)
    raw_genotype = rng.binomial(2, maf, size=(n_materials, n_snps)).astype(np.float64)
    genotype = standardize(raw_genotype)
    environment = standardize(rng.normal(size=(n_environments, n_features)))

    # Construct 7 correlated driver-decoy pairs: (0,1), (2,3), ..., (12,13)
    n_pairs = 7
    observed_corrs = []
    for k in range(n_pairs):
        drv, dec = 2 * k, 2 * k + 1
        e_drv = environment[:, drv]
        indep = standardize(rng.normal(size=n_environments))
        proj = np.sum(e_drv * indep) / np.sum(e_drv ** 2)
        indep = standardize(indep - e_drv * proj)
        e_dec = rho * e_drv + np.sqrt(max(0.0, 1.0 - rho ** 2)) * indep
        environment[:, dec] = e_dec
        observed_corrs.append(float(np.corrcoef(e_drv, e_dec)[0, 1]))

    driver_features = np.arange(0, 2 * n_pairs, 2, dtype=np.int64)
    usable = np.flatnonzero(raw_genotype.std(axis=0) > 0)
    causal = rng.choice(usable, size=n_main + n_planted, replace=False)
    main_snps, interaction_snps = causal[:n_main], causal[n_main:]

    genetic_main = np.einsum("ij,j->i", genotype[:, main_snps], rng.normal(0, 0.15, size=n_main))
    environment_main = np.einsum("ij,j->i", environment, rng.normal(0, 0.30, size=n_features))
    genetic_signal = np.broadcast_to(genetic_main[:, None], (n_materials, n_environments)).copy()

    signs = rng.choice((-1.0, 1.0), size=n_planted)
    # Distribute the 20 planted SNPs evenly across the 7 driver environments
    feature_indices = rng.choice(driver_features, size=n_planted, replace=True)
    factors = environment[:, feature_indices]
    genetic_signal += float(task["effect"]) * np.einsum(
        "ij,kj->ik", genotype[:, interaction_snps] * signs, factors
    )

    true_pairs = np.column_stack((interaction_snps, feature_indices))
    decoy_pairs = np.column_stack((interaction_snps, feature_indices + 1))

    noise_sd = genetic_signal.std() * np.sqrt((1.0 - task["h2"]) / task["h2"])
    residual = rng.normal(0.0, noise_sd, size=genetic_signal.shape)
    phenotype = genetic_signal + environment_main[None, :] + residual
    return {
        "genotype": raw_genotype,
        "environment": environment,
        "phenotype": phenotype,
        "true_pairs": true_pairs,
        "true_snps": interaction_snps,
        "decoy_pairs": decoy_pairs,
        "observed_correlation": float(np.mean(observed_corrs)),
    }


def pair_set(arr) -> set[tuple[int, int]]:
    return {tuple(int(v) for v in row) for row in arr}


def run_one(task: dict, root: Path) -> dict:
    out = root / task["task_id"]
    marker = out / "COMPLETE"
    if marker.is_file():
        return json.loads((out / "metrics.json").read_text())

    started = time.monotonic()
    data = simulate(task)
    genotype, environment, phenotype = data["genotype"], data["environment"], data["phenotype"]
    settings = screening_settings(False)
    settings.update(bootstrap_seed=seed_for(task, 1), permutation_seed=seed_for(task, 2))
    result = run_ridge_hss(
        genotype, environment, phenotype,
        np.zeros(genotype.shape[1]), environment.mean(axis=0), **settings,
    )
    gate_settings = second_stage_settings(False)
    selected_array, remapped_pairs, _, _ = assign_and_gate(
        genotype, environment, phenotype, result["selected_pairs"],
        settings["permutation_seed"], **gate_settings,
    )

    truth = pair_set(data["true_pairs"])
    decoys = pair_set(data["decoy_pairs"])
    true_snps = set(int(x) for x in data["true_snps"])

    def eval_stage(pairs_arr):
        sel = pair_set(pairs_arr)
        n_sel = len(sel)
        n_true = len(sel & truth)
        n_decoy = len(sel & decoys)
        n_true_snp = len({s for s, _ in sel} & true_snps)
        fdr = (n_sel - n_true) / n_sel if n_sel else 0.0
        return {
            "n_selected": n_sel,
            "pair_recovery": n_true / len(truth),
            "snp_power": n_true_snp / len(true_snps),
            "fdr": fdr,
            "decoy_rate": n_decoy / len(decoys),
        }

    s1 = eval_stage(result["selected_pairs"])
    s2 = eval_stage(remapped_pairs)
    s3 = eval_stage(selected_array)

    metrics = {
        **task,
        "observed_correlation": data["observed_correlation"],
        "s1_n_selected": s1["n_selected"], "s1_power": s1["pair_recovery"], "s1_fdr": s1["fdr"], "s1_decoy": s1["decoy_rate"],
        "s2_n_selected": s2["n_selected"], "s2_power": s2["pair_recovery"], "s2_fdr": s2["fdr"], "s2_decoy": s2["decoy_rate"],
        "s3_n_selected": s3["n_selected"], "s3_power": s3["pair_recovery"], "s3_snp_power": s3["snp_power"],
        "s3_fdr": s3["fdr"], "s3_decoy": s3["decoy_rate"],
        "seconds": time.monotonic() - started,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    marker.write_text("PASS\n")
    return metrics


def summarize(all_metrics: list[dict], out_dir: Path) -> None:
    by_rho = collections.defaultdict(list)
    for m in all_metrics:
        by_rho[m["rho"]].append(m)

    rows = []
    for label, group in [(f"{rho:.1f}", by_rho[rho]) for rho in sorted(by_rho)] + [("ALL", all_metrics)]:
        n = len(group)
        rows.append({
            "rho": label,
            "n_replicates": n,
            "s1_fdr": sum(x["s1_fdr"] for x in group) / n,
            "s2_fdr": sum(x["s2_fdr"] for x in group) / n,
            "s3_mean_selected": sum(x["s3_n_selected"] for x in group) / n,
            "s3_pair_recovery": sum(x["s3_power"] for x in group) / n,
            "s3_snp_power": sum(x["s3_snp_power"] for x in group) / n,
            "s3_macro_fdr": sum(x["s3_fdr"] for x in group) / n,
            "s3_decoy_rate": sum(x["s3_decoy"] for x in group) / n,
        })

    summary_csv = out_dir / "summary_by_rho.csv"
    with summary_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n=== Paired Correlated-Environment Three-Stage Summary ===")
    print(f"{'rho':>5} {'N':>5} | {'Stage1 FDR':>10} {'Stage2 FDR':>10} | {'Stage3 Sel':>10} {'Power':>8} {'FDR':>8} {'Decoy':>8}")
    for r in rows:
        print(
            f"{r['rho']:>5} {r['n_replicates']:>5} | "
            f"{100*r['s1_fdr']:>9.2f}% {100*r['s2_fdr']:>9.2f}% | "
            f"{r['s3_mean_selected']:>10.2f} {100*r['s3_pair_recovery']:>7.2f}% "
            f"{100*r['s3_macro_fdr']:>7.2f}% {100*r['s3_decoy_rate']:>7.3f}%"
        )
    print(f"\nSaved summary: {summary_csv}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="Quick 8-run test across all 4 rho levels (~5 seconds)")
    args = ap.parse_args()

    root = args.results.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks = iter_tasks(smoke=args.smoke, repeats=args.repeats)
    print(f"Running {len(tasks)} paired correlated-environment tasks with {args.workers} CPU workers...", flush=True)

    all_metrics = []
    if args.workers == 1:
        for i, task in enumerate(tasks, 1):
            all_metrics.append(run_one(task, root))
            if i % 20 == 0 or i == len(tasks):
                print(f"PROGRESS {i}/{len(tasks)}", flush=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, task, root) for task in tasks]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                all_metrics.append(fut.result())
                if i % 50 == 0 or i == len(tasks):
                    print(f"PROGRESS {i}/{len(tasks)}", flush=True)

    summarize(all_metrics, root)


if __name__ == "__main__":
    main()
