#!/usr/bin/env python3
"""Recompute empirical maximum-null p-values and BH q-values for both cohorts."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parent / "results"
P_CUTOFF = 0.001
Q_CUTOFF = 0.01


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values, kind="stable")
    ranked = p_values[order] * len(order) / np.arange(1, len(order) + 1)
    ordered_q_values = np.minimum.accumulate(ranked[::-1])[::-1].clip(0.0, 1.0)
    q_values = np.empty_like(p_values)
    q_values[order] = ordered_q_values
    return q_values


def calculate(task_dir: Path) -> tuple[list[dict], dict]:
    with (task_dir / "stage1_environment_assignment.csv").open(newline="", encoding="utf-8") as source:
        assignments = list(csv.DictReader(source))
    snp_indices = np.array([int(row["snp_index"]) for row in assignments])
    observed_table = np.array([float(row["observed_max_normalized_score"]) for row in assignments])
    p_table = np.array([float(row["maximum_null_p"]) for row in assignments])
    with np.load(task_dir / "maximum_null_scores.npz", allow_pickle=False) as archived:
        observed = archived["observed"]
        null = archived["null"]
        replicates = int(archived["replicates"].item())
        if not np.array_equal(archived["snp_index"], snp_indices) or len(np.unique(snp_indices)) != len(snp_indices):
            raise ValueError(f"Unmatched SNP indices in {task_dir.name}")
        if null.shape != (replicates, len(assignments)) or observed.shape != (len(assignments),):
            raise ValueError(f"Inconsistent permutation dimensions in {task_dir.name}")
        if not np.isfinite(null).all() or not np.isfinite(observed).all():
            raise ValueError(f"Non-finite maximum scores in {task_dir.name}")
        if not np.allclose(observed, observed_table, rtol=1e-10, atol=1e-15):
            raise ValueError(f"Observed scores differ in {task_dir.name}")
        exceedances = np.sum(null >= observed, axis=0)
        p_values = (1.0 + exceedances) / (replicates + 1)
        table_exceedances = np.array([int(row["maximum_null_exceedances"]) for row in assignments])
        if not np.array_equal(exceedances, table_exceedances):
            raise ValueError(f"Permutation exceedance counts differ in {task_dir.name}")
        if not np.array_equal(p_values, archived["p_values"]) or not np.allclose(p_values, p_table, rtol=1e-10, atol=1e-15):
            raise ValueError(f"Empirical p-values differ in {task_dir.name}")

    q_values = benjamini_hochberg(p_values)
    passes_bh = q_values < Q_CUTOFF
    passes_inclusive = (p_values <= P_CUTOFF) & passes_bh
    passes_strict = (p_values < P_CUTOFF) & passes_bh
    output = []
    for i, row in enumerate(assignments):
        biological = passes_inclusive[i] and not (task_dir.name == "fip_hgr" and row["environment_factor"] == "humidity_air_10cm__missing_rate")
        output.append({
            "snp_index": int(snp_indices[i]),
            "snp_alias": f"SNP{snp_indices[i] + 1:05d}",
            "environment_factor": row["environment_factor"],
            "observed_max_normalized_score": float(observed[i]),
            "maximum_null_exceedances": int(exceedances[i]),
            "maximum_null_p": float(p_values[i]),
            "maximum_null_bh_q": float(q_values[i]),
            "selected_inclusive_p_and_bh": int(passes_inclusive[i]),
            "selected_strict_p_and_bh": int(passes_strict[i]),
            "included_in_biological_summary": int(biological),
        })
    return output, {
        "tested_snps": len(assignments),
        "permutations": replicates,
        "minimum_attainable_p": 1.0 / (replicates + 1),
        "inclusive_p_cutoff": P_CUTOFF,
        "strict_bh_cutoff": Q_CUTOFF,
        "inclusive_p_and_bh_candidates": int(passes_inclusive.sum()),
        "strict_p_and_bh_candidates": int(passes_strict.sum()),
        "biological_summary_candidates": sum(row["included_in_biological_summary"] for row in output),
        "biological_summary_environment_factors": len({row["environment_factor"] for row in output if row["included_in_biological_summary"]}),
    }


def write_csv(path, records, columns):
    with path.open("w", encoding="utf-8", newline="") as dest:
        writer = csv.DictWriter(dest, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, default=SOURCE)
    args = parser.parse_args()
    summary = {}
    for task in ("fip_hgr", "g2f_ft"):
        records, summary[task] = calculate(args.input_dir / task)
        selected = [row for row in records if row["included_in_biological_summary"]]
        out = args.output_dir / task
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / "maximum_null_bh.csv", records, list(records[0]))
        write_csv(out / "biological_summary_candidates.csv", selected, list(records[0]))
    (args.output_dir / "maximum_null_bh_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
