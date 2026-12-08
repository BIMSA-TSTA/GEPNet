#!/usr/bin/env python3
"""Unified FIP/G2F real-data three-stage HSS-IH calibration.

Original strict HSS-IH SNP -> strongest normalized linear/quadratic environment
-> selection-aware maximum-null calibration. Conditional F and BH are excluded.
The original model, observed IH, bootstrap and strict candidate table are inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import record_maximum_score as base

TASKS = ("fip_hgr", "g2f_ft")


def run(args: argparse.Namespace) -> None:
    root = args.fig5_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    candidate_path = base.require(args.candidates, f"original {args.task} strict HSS-IH candidates")
    original = base.load_candidates(candidate_path)
    snps = np.sort(original["snp_index"].unique().astype(np.int64))
    data = base.load_task_data(
        root, args.task, snps, strict_profile=not args.allow_smoke_input,
    )
    features = data["feature_names"]
    unknown = sorted(set(original["environment_factor"]) - set(features))
    if unknown:
        raise ValueError(f"Candidate environment factors absent from {args.task} contract: {unknown[:10]}")
    print(
        f"INPUT {args.task}: {len(original)} pairs / {len(snps)} SNPs / "
        f"{len(data['y'])} records / {len(features)} HSS features", flush=True,
    )

    scorer = base.RecordScore(data["genotype_records"], data["env_index"], data["y"], data["environment"])
    observed, maxnull_p, null_scores = scorer.calibrate(args.permutations, args.seed)
    sums = scorer._group_sums(scorer.residual)
    matrices = [
        np.abs((sums @ basis) / denominator)
        for basis, denominator in zip(scorer.bases, scorer.denominator)
    ]
    combined = np.maximum(matrices[0], matrices[1])
    assigned_feature = combined.argmax(axis=1)
    maxnull_pass = maxnull_p < args.maxnull_alpha

    assigned = base.metadata_by_snp(original).sort_values("snp_index").reset_index(drop=True)
    if not np.array_equal(assigned["snp_index"].to_numpy(dtype=np.int64), snps):
        raise RuntimeError("Assigned SNP order differs from genotype/score columns")
    assigned["environment_factor"] = [features[i] for i in assigned_feature]
    assigned["environment_factor_position"] = assigned_feature
    assigned["observed_max_normalized_score"] = observed
    assigned["maximum_null_p"] = maxnull_p
    assigned["maximum_null_exceedances"] = np.rint(maxnull_p * (args.permutations + 1) - 1).astype(int)
    assigned["maximum_null_pass"] = maxnull_pass
    original_pairs = set(zip(original["snp_index"].astype(int), original["environment_factor"].astype(str)))
    assigned["assigned_pair_was_original"] = [
        (int(s), features[int(f)]) in original_pairs for s, f in zip(snps, assigned_feature)
    ]
    assigned.to_csv(output / "stage1_environment_assignment.csv", index=False)
    np.savez_compressed(
        output / "maximum_null_scores.npz", observed=observed, null=null_scores,
        snp_index=snps, p_values=maxnull_p, seed=args.seed, replicates=args.permutations,
    )

    final = assigned.loc[maxnull_pass].copy().reset_index(drop=True)
    final["selection_pipeline"] = "original strict HSS-IH SNP + strongest-environment assignment + maximum-null p<0.002"
    final["conditional_F_BH_used"] = False
    final.to_csv(output / "MAXNULL_candidates.csv", index=False)

    shap_path = args.shap_path or root / "results" / args.task / "gradient_shap_genomewide_scores.csv"
    overlap = base.shap_overlap(shap_path, final["snp_index"].tolist(), len(snps))
    base.write_json(output / "shap_overlap.json", overlap)
    flow = []
    for stage, frame in (
        ("Original strict HSS-IH", original),
        ("One assigned environment per SNP", assigned),
        (f"Maximum-null p<{args.maxnull_alpha}", final),
    ):
        flow.append({
            "stage": stage, "pairs": int(len(frame)),
            "snps": int(frame["snp_index"].nunique()) if len(frame) else 0,
            "features": int(frame["environment_factor"].nunique()) if len(frame) else 0,
        })
    pd.DataFrame(flow).to_csv(output / "flow_counts.csv", index=False)
    if args.task == "fip_hgr" and not args.allow_smoke_input:
        expected = [(768, 70, 52), (70, 70, 13), (44, 44, 5)]
        observed_flow = [(r["pairs"], r["snps"], r["features"]) for r in flow]
        if observed_flow != expected:
            raise RuntimeError(f"FIP reproduction differs from the locked expected flow: {observed_flow} != {expected}")

    summary = {
        "status": "PASS", "task": args.task,
        "method": "original strict HSS-IH + strongest-environment assignment + maximum-null",
        "conditional_F_BH_used": False,
        "original_models_retrained": 0, "original_ih_recomputed": False,
        "original_bootstrap_recomputed": False,
        "record_level_irregular_design": True,
        "permutation_unit": "records within environment ID",
        "permutations": int(args.permutations),
        "maximum_null_alpha": float(args.maxnull_alpha), "seed": int(args.seed),
        "flow": flow,
        "final_candidate_pairs": int(len(final)),
        "final_candidate_snps": int(final["snp_index"].nunique()) if len(final) else 0,
        "final_environment_factors": int(final["environment_factor"].nunique()) if len(final) else 0,
        "shap_overlap": overlap,
        "inputs": {
            "candidates": str(candidate_path), "candidate_sha256": base.sha256(candidate_path),
            "samples": str(data["sample_path"]), "assembly": str(data["assembly_path"]),
            "environment": str(data["env_path"]), "genotype": data["genotype_source"],
        },
        "data_contract": {
            "records": int(len(data["y"])), "unique_genotype_rows": int(data["n_unique_genotype_rows"]),
            "environment_ids": int(len(data["env_ids"])), "hss_environment_features": int(len(features)),
            "target_column": data["target_column"],
        },
    }
    base.write_json(output / "summary.json", summary)
    (output / "CALIBRATION_COMPLETE").write_text("PASS\n", encoding="utf-8")
    print(pd.DataFrame(flow).to_string(index=False), flush=True)
    print(f"CALIBRATION COMPLETE: {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--fig5-root", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=999)
    parser.add_argument("--maxnull-alpha", type=float, default=0.002)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--shap-path", type=Path)
    parser.add_argument("--allow-smoke-input", action="store_true", help="Synthetic tests only")
    args = parser.parse_args()
    if args.permutations < 1:
        parser.error("--permutations must be positive")
    if not 0 < args.maxnull_alpha < 1:
        parser.error("--maxnull-alpha must be between zero and one")
    run(args)


if __name__ == "__main__":
    main()
