#!/usr/bin/env python3
"""Fit one or more independent simulations and save the pair-level HSS audit."""

import argparse
import fcntl
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from design import iter_tasks, screening_settings, second_stage_settings, simulate, task_seed


def pair_set(array):
    return {tuple(int(value) for value in row) for row in array}


def data_digest(data):
    digest = hashlib.sha256()
    for key in ("genotype", "environment", "phenotype", "true_pairs", "true_snps", "proxy_pairs"):
        array = np.asarray(data[key], dtype="<f8", order="C")
        digest.update(repr(array.shape).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def run(task, root, smoke, device):
    output = root / task["task_id"]
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (output / "COMPLETE").is_file():
            existing = json.loads((output / "metrics.json").read_text())
            if (
                all(existing.get(key) == val for key, val in task.items())
                and existing.get("smoke") == smoke
                and (output / "pair_audit.npz").is_file()
            ):
                print(f'{task["task_id"]} already complete', flush=True)
                return
            raise RuntimeError(f"Incompatible completed output in {output}. Use a new results directory.")
        started = time.monotonic()
        print(f'START {task["task_id"]} {task["pair_id"]} {task["model"]}', flush=True)
        data = simulate(task, smoke)
        genotype, environment, phenotype = (data[key] for key in ("genotype", "environment", "phenotype"))
        fingerprint = data_digest(data)
        settings = screening_settings(smoke)
        settings.update(
            bootstrap_seed=task_seed(task, stream=1),
            permutation_seed=task_seed(task, stream=2),
        )
        model_args = (genotype, environment, phenotype, np.zeros(genotype.shape[1]), environment.mean(axis=0))
        if task["model"] == "ridge":
            from ridge_ih import run_ridge_hss

            result = run_ridge_hss(*model_args, **settings)
        else:
            from formal_ih import run_formal_hss

            result = run_formal_hss(
                *model_args, **settings, model_seed=task_seed(task, stream=3),
                work_dir=output / "model", device=device, smoke=smoke,
            )

        from two_stage import assign_and_gate

        gate_settings = second_stage_settings(smoke)
        selected_array, remapped_pairs, assignment_scores, assignment_p_values = assign_and_gate(
            genotype, environment, phenotype, result["selected_pairs"],
            settings["permutation_seed"], **gate_settings,
        )
        joint_selected = pair_set(result["selected_pairs"])
        remapped = pair_set(remapped_pairs)
        selected = pair_set(selected_array)
        selected_snps = {snp for snp, _ in selected}
        truth = pair_set(data["true_pairs"])
        proxies = pair_set(data["proxy_pairs"])
        counts = {
            "n_candidate_pairs": genotype.shape[1] * environment.shape[1],
            "n_true_pairs": len(truth),
            "n_selected_pairs": len(selected),
            "n_true_selected_pairs": len(selected & truth),
            "n_true_snps": len(data["true_snps"]),
            "n_true_snps_selected": len(selected_snps.intersection(data["true_snps"])),
            "n_proxy_pairs": len(proxies),
            "n_proxy_selected_pairs": len(selected & proxies),
        }
        npz_tmp = output / "pair_audit.tmp.npz"
        np.savez_compressed(
            npz_tmp,
            mean_abs_ih=result["mean_abs_ih"],
            bootstrap_frequency=result["bootstrap_frequency"],
            high_stable_pairs=result["high_stable_pairs"],
            p_values=result["p_values"],
            joint_selected_pairs=result["selected_pairs"],
            remapped_pairs=remapped_pairs,
            selected_pairs=selected_array,
            assignment_scores=assignment_scores,
            assignment_p_values=assignment_p_values,
            true_pairs=data["true_pairs"],
            true_snps=data["true_snps"],
            proxy_pairs=data["proxy_pairs"],
        )
        npz_tmp.replace(output / "pair_audit.npz")
        metrics = {
            **task, **counts, "smoke": smoke, "data_sha256": fingerprint,
            "n_genotypes": int(genotype.shape[0]), "n_records": int(phenotype.size),
            "n_snps": int(genotype.shape[1]), "n_environment_features": int(environment.shape[1]),
            "empirical_h2": data["empirical_h2"],
            "latent_proxy_correlation": data["latent_proxy_correlation"],
            "screening": settings, "second_stage": gate_settings,
            "data_seed": task_seed(task, stream=0),
            "permutations_run": int(result["permutations_run"]),
            "n_high_stable": int(len(result["high_stable_pairs"])),
            "n_joint_selected_pairs": len(joint_selected),
            "n_remap_selected_pairs": len(remapped),
            "selection_method": "joint_ridge_ih_snp_screen__normalized_environment_assignment__selection_aware_maximum_null", 
            "ridge_penalty": result.get("ridge_penalty"),
            "seconds": time.monotonic() - started,
        }
        metrics_tmp = output / "metrics.tmp.json"
        metrics_tmp.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
        metrics_tmp.replace(output / "metrics.json")
        marker = output / "COMPLETE.tmp"
        marker.write_text("PASS\n")
        marker.replace(output / "COMPLETE")
        print(f'COMPLETED {task["task_id"]} selected={counts["n_selected_pairs"]} '
              f'permutations={metrics["permutations_run"]} seconds={metrics["seconds"]:.1f}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--model", choices=["ridge"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=1)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    root = args.results.expanduser().resolve()
    tasks = list(iter_tasks(args.smoke))
    if args.status:
        done = sum((root / task["task_id"] / "COMPLETE").is_file() for task in tasks)
        print(f"ridge: {done}/{len(tasks)} complete")
        return
    if args.model is None or args.shard < 0 or args.shard_size < 1:
        parser.error("Provide --model, a nonnegative --shard and a positive --shard-size.")
    matching = [task for task in tasks if task["model"] == args.model]
    start = args.shard * args.shard_size
    selected = matching[start:start + args.shard_size]
    if not selected:
        parser.error("Shard has no tasks in this manifest.")
    for task in selected:
        run(task, root, args.smoke, args.device)


if __name__ == "__main__":
    main()
