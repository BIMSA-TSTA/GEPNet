#!/usr/bin/env python3
"""Material-balanced first-order SNP SHAP for the final all-data model.

The production interpreter is ``shap.GradientExplainer`` (Expected
Gradients), matching the first-order algorithm used by GP-WAITER.  Because the
Fig5 model has genotype and environment inputs, one conditional wrapper is
built per observed environment: the environment vector is fixed while SHAP
varies genotype relative to a material-balanced genotype background.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from attribution_common import (
    SEED, fig5_root, json_safe, load_g2f_memmap, load_model,
    load_samples_frame, representative_genotype_indices, results_dir,
    snp_info_path, write_json,
)


class ConditionalGenotypeModel(torch.nn.Module):
    """Expose genotype only while holding one observed environment fixed."""

    def __init__(self, model: torch.nn.Module, environment: torch.Tensor):
        super().__init__()
        self.model = model
        self.register_buffer("environment", environment.reshape(1, -1))

    def forward(self, genotype: torch.Tensor) -> torch.Tensor:
        env = self.environment.expand(genotype.shape[0], -1)
        prediction, _ = self.model(genotype, env)
        return prediction.reshape(-1, 1)


def _as_feature_matrix(values: Any, n_rows: int, n_features: int) -> np.ndarray:
    if isinstance(values, list):
        if len(values) != 1:
            raise ValueError(f"unexpected multi-output SHAP list of length {len(values)}")
        values = values[0]
    out = np.asarray(values)
    if out.ndim == 3 and out.shape[-1] == 1:
        out = out[..., 0]
    if out.shape != (n_rows, n_features):
        raise ValueError(f"GradientExplainer returned shape={out.shape}, expected={(n_rows, n_features)}")
    return out.astype(np.float64, copy=False)


def _input_cache(task: str, ctx: dict[str, Any]) -> dict[str, Any]:
    assembly = ctx["assembly"]
    if task == "g2f_ft":
        return {
            "matrix": load_g2f_memmap(assembly),
            "median": np.load(assembly["snp_median_npy"]).astype(np.float32),
            "row_col": "snp_row_index",
        }
    return {
        "matrix": np.load(assembly["dosage_standardized_npz"], allow_pickle=False)["dosage"],
        "missing": np.load(assembly["dosage_missing_mask_npz"], allow_pickle=False)["missing_mask"],
        "row_col": "material_row",
    }


def _load_genotype_rows(
    task: str, frame: pd.DataFrame, indices: np.ndarray,
    ctx: dict[str, Any], cache: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray | None]:
    rows = frame.iloc[np.asarray(indices, dtype=np.int64)][cache["row_col"]].to_numpy(dtype=np.int64)
    if task == "g2f_ft":
        raw = np.asarray(cache["matrix"][rows, :], dtype=np.float32)
        missing = ~np.isfinite(raw)
        filled = np.where(missing, cache["median"][None, :], raw)
        x = (filled - ctx["snp_mean"][None, :]) / ctx["snp_std"][None, :]
        x[~np.isfinite(x)] = 0.0
        return x.astype(np.float32, copy=False), missing
    x = np.asarray(cache["matrix"][rows, :], dtype=np.float32)
    missing = np.asarray(cache["missing"][rows, :], dtype=bool)
    return x, missing


def run(
    task: str, root: Path, res: Path, background_n: int,
    nsamples: int, batch_size: int, seed: int,
) -> dict[str, Any]:
    try:
        import shap
    except ImportError as exc:
        raise RuntimeError(
            "SHAP is mandatory for Fig5 v13. Install it in ge_dl: "
            "python -m pip install 'shap>=0.46,<0.50'"
        ) from exc

    ctx = load_model(task, root, res, smooth_dominance=True)
    frame = load_samples_frame(task, root, res).reset_index(drop=True)
    cache = _input_cache(task, ctx)
    if not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("first-order SHAP requires the locked all-data samples frame")
    representatives, _ = representative_genotype_indices(frame)
    rng = np.random.default_rng(int(seed))
    background_idx = np.sort(
        rng.choice(representatives, size=min(int(background_n), len(representatives)), replace=False)
    )
    background, _ = _load_genotype_rows(
        task, frame, background_idx, ctx, cache,
    )
    background_t = torch.as_tensor(background, device=ctx["device"])
    n_snps = int(ctx["assembly"]["n_snps"])
    if background.shape[1] != n_snps:
        raise ValueError("SHAP background SNP dimension differs from checkpoint")

    cluster_series = frame["cluster_id"].astype(str)
    cluster_counts = cluster_series.value_counts(sort=False).to_dict()
    n_clusters = int(cluster_series.nunique())
    row_weight = np.asarray(
        [1.0 / (n_clusters * int(cluster_counts[value])) for value in cluster_series],
        dtype=np.float64,
    )
    if not np.isclose(row_weight.sum(), 1.0, atol=1e-10):
        raise RuntimeError("material-balanced SHAP row weights do not sum to one")

    sum_abs = np.zeros(n_snps, dtype=np.float64)
    sum_signed = np.zeros(n_snps, dtype=np.float64)
    explained = 0
    missing_zeroed = 0
    for env_index, env_name in enumerate(ctx["env_ids"]):
        indices = np.flatnonzero(frame["env_index"].to_numpy(dtype=np.int64) == env_index)
        wrapper = ConditionalGenotypeModel(
            ctx["model"], torch.as_tensor(ctx["env_vecs"][env_index], device=ctx["device"]),
        ).eval()
        explainer = shap.GradientExplainer(wrapper, background_t, batch_size=int(batch_size))
        for start in range(0, len(indices), int(batch_size)):
            chosen = indices[start:start + int(batch_size)]
            x, missing = _load_genotype_rows(
                task, frame, chosen, ctx, cache,
            )
            x_t = torch.as_tensor(x, device=ctx["device"])
            np.random.seed(int(seed) + env_index * 1_000_003 + start)
            torch.manual_seed(int(seed) + env_index * 1_000_003 + start)
            try:
                values = explainer.shap_values(
                    x_t, nsamples=int(nsamples),
                    rseed=int(seed) + env_index * 1_000_003 + start,
                )
            except TypeError:
                values = explainer.shap_values(x_t, nsamples=int(nsamples))
            matrix = _as_feature_matrix(values, len(chosen), n_snps)
            if missing is not None:
                missing_zeroed += int(missing.sum())
                matrix[missing] = 0.0
            weights = row_weight[chosen, None]
            sum_abs += (np.abs(matrix) * weights).sum(axis=0)
            sum_signed += (matrix * weights).sum(axis=0)
            explained += len(chosen)
            print(f"GradientSHAP {task} {env_name}: {start + len(chosen)}/{len(indices)}", flush=True)

    if explained != len(frame):
        raise RuntimeError(f"SHAP explained {explained}/{len(frame)} records")
    order = np.argsort(-sum_abs, kind="stable")
    top100 = order[:100]
    np.savez_compressed(
        res / "gradient_shap_genomewide_scores.npz",
        mean_abs_shap=sum_abs.astype(np.float32),
        mean_shap=sum_signed.astype(np.float32),
        top100_indices=top100.astype(np.int64),
        row_weight_sum=float(row_weight.sum()),
    )
    snp_info = pd.read_csv(snp_info_path(ctx["assembly"]), low_memory=False).reset_index(drop=True)
    if len(snp_info) != n_snps:
        raise ValueError("SNP information row count differs from model SNP count")
    all_scores = snp_info.copy()
    if "snp_index" in all_scores.columns:
        all_scores["snp_index"] = np.arange(n_snps, dtype=np.int64)
        columns = ["snp_index"] + [c for c in all_scores.columns if c != "snp_index"]
        all_scores = all_scores[columns]
    else:
        all_scores.insert(0, "snp_index", np.arange(n_snps, dtype=np.int64))
    all_scores["mean_abs_shap"] = sum_abs
    all_scores["mean_shap"] = sum_signed
    all_scores.to_csv(res / "gradient_shap_genomewide_scores.csv", index=False)
    top = all_scores.iloc[top100].copy()
    top.insert(0, "shap_rank", np.arange(1, len(top) + 1, dtype=np.int64))
    top.to_csv(res / "top100_GradientSHAP.csv", index=False)
    payload = {
        "task": task,
        "method": "SHAP GradientExplainer (Expected Gradients)",
        "conditional_definition": "genotype attribution with the observed environment vector held fixed",
        "aggregation": "within-material record mean, then equal weight across materials",
        "n_records": int(len(frame)),
        "n_materials": n_clusters,
        "n_environment_ids": int(len(ctx["env_ids"])),
        "model_environment_features": list(ctx["env_feature_names"]),
        "background_unique_genotypes": int(len(background_idx)),
        "nsamples": int(nsamples),
        "top_k": 100,
        "missing_SNP_attributions_forced_zero": int(missing_zeroed),
        "seed": int(seed),
        "outputs": {
            "scores": str((res / "gradient_shap_genomewide_scores.csv").resolve()),
            "top100": str((res / "top100_GradientSHAP.csv").resolve()),
        },
    }
    write_json(res / "gradient_shap_audit.json", payload)
    print(json.dumps(json_safe(payload), indent=2, ensure_ascii=False))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--task", choices=("g2f_ft", "fip_hgr"), required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--background-n", type=int, default=128)
    parser.add_argument("--nsamples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    root = (args.root or fig5_root()).resolve()
    res = (args.results_dir or results_dir(args.task, root)).resolve()
    run(args.task, root, res, args.background_n, args.nsamples, args.batch_size, args.seed)


if __name__ == "__main__":
    main()
