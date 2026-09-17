#!/usr/bin/env python3
"""Material-balanced first-order environment attribution for Fig. 5B.

The SNP first-order panel already uses Expected Gradients through
``shap.GradientExplainer`` while holding environment fixed.  This companion
analysis reverses the conditioning: genotype is held fixed for every observed
record and the numeric environment vector is varied relative to the empirical
set of seven FIP environments.

For every record, Expected Gradients are estimated as

    E_{e0, alpha}[(e-e0) * grad_e f(g, e0 + alpha * (e-e0))],

where the background environment ``e0`` is drawn uniformly from the seven
observed environment vectors and ``alpha`` is uniform on [0, 1].  Record-level
attributions are summarized by first averaging records within material and
then assigning equal weight to each of the 308 materials, exactly matching the
aggregation used by the SNP GradientSHAP and Integrated-Hessian analyses.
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
    SEED,
    fig5_root,
    iter_sample_batches,
    json_safe,
    load_model,
    load_samples_frame,
    results_dir,
    write_json,
)


REVISION = "2026-09-01-fip-teacher-abcd-figure-v17"
TASK = "fip_hgr"
EXPECTED_RECORDS = 1048
EXPECTED_MATERIALS = 308
EXPECTED_ENVIRONMENTS = 7
EXPECTED_MODEL_FACTORS = 54
EXPECTED_PRIMARY_FACTORS = 53


def _row_weights(frame: pd.DataFrame) -> np.ndarray:
    clusters = frame["cluster_id"].astype(str)
    counts = clusters.value_counts(sort=False).to_dict()
    n_clusters = int(clusters.nunique())
    weights = np.asarray(
        [1.0 / (n_clusters * int(counts[value])) for value in clusters],
        dtype=np.float64,
    )
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-12):
        raise RuntimeError("material-balanced environment-SHAP weights do not sum to one")
    return weights


def expected_gradients_batch(
    model: torch.nn.Module,
    genotype: torch.Tensor,
    observed_environment: torch.Tensor,
    environment_background: torch.Tensor,
    *,
    nsamples: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    """Return one Expected-Gradients vector per record.

    The Monte-Carlo dimension is streamed to keep the effective model batch
    identical to ``genotype.shape[0]``.  This is deliberately conservative for
    the 16,815-SNP FIP model and avoids changing any trained-model setting.
    """

    if genotype.ndim != 2 or observed_environment.ndim != 2:
        raise ValueError("genotype and environment inputs must be matrices")
    if genotype.shape[0] != observed_environment.shape[0]:
        raise ValueError("genotype/environment batch sizes differ")
    if environment_background.ndim != 2:
        raise ValueError("environment background must be a matrix")
    if observed_environment.shape[1] != environment_background.shape[1]:
        raise ValueError("observed/background environment dimensions differ")
    if int(nsamples) <= 0:
        raise ValueError("nsamples must be positive")

    n_rows, n_features = observed_environment.shape
    total = torch.zeros(
        (n_rows, n_features), dtype=observed_environment.dtype,
        device=observed_environment.device,
    )
    n_background = int(environment_background.shape[0])
    for _ in range(int(nsamples)):
        background_index = torch.as_tensor(
            rng.integers(0, n_background, size=n_rows, dtype=np.int64),
            dtype=torch.long, device=observed_environment.device,
        )
        baseline = environment_background.index_select(0, background_index)
        alpha = torch.as_tensor(
            rng.random((n_rows, 1), dtype=np.float32),
            dtype=observed_environment.dtype, device=observed_environment.device,
        )
        path_environment = (
            baseline + alpha * (observed_environment - baseline)
        ).detach().requires_grad_(True)
        prediction, _ = model(genotype, path_environment)
        gradient = torch.autograd.grad(
            prediction.sum(), path_environment,
            create_graph=False, retain_graph=False, only_inputs=True,
        )[0]
        total += (observed_environment - baseline) * gradient
    return total / float(nsamples)


@torch.no_grad()
def _conditional_completeness_target(
    model: torch.nn.Module,
    genotype: torch.Tensor,
    observed_environment: torch.Tensor,
    environment_background: torch.Tensor,
) -> torch.Tensor:
    observed_prediction, _ = model(genotype, observed_environment)
    background_predictions: list[torch.Tensor] = []
    for background in environment_background:
        repeated = background.reshape(1, -1).expand(observed_environment.shape[0], -1)
        prediction, _ = model(genotype, repeated)
        background_predictions.append(prediction.reshape(-1))
    expected_background = torch.stack(background_predictions, dim=0).mean(dim=0)
    return observed_prediction.reshape(-1) - expected_background


def run(
    root: Path,
    *,
    nsamples: int = 200,
    batch_size: int = 32,
    seed: int = SEED,
) -> dict[str, Any]:
    root = root.resolve()
    res = results_dir(TASK, root).resolve()
    # Genotypes are fixed in this analysis.  Reconstruct the exact trained hard
    # dominance model rather than the triangular continuation needed for SNP
    # path derivatives.
    ctx = load_model(TASK, root, res, smooth_dominance=False)
    frame = load_samples_frame(TASK, root, res).reset_index(drop=True)
    if not frame["partition"].astype(str).eq("full_train").all():
        raise ValueError("environment GradientSHAP requires the locked full-data frame")
    if len(frame) != EXPECTED_RECORDS:
        raise ValueError(f"FIP record count={len(frame)}, expected={EXPECTED_RECORDS}")
    if frame["cluster_id"].astype(str).nunique() != EXPECTED_MATERIALS:
        raise ValueError("FIP material count changed")
    if len(ctx["env_ids"]) != EXPECTED_ENVIRONMENTS:
        raise ValueError("FIP environment-ID count changed")
    if len(ctx["env_feature_names"]) != EXPECTED_MODEL_FACTORS:
        raise ValueError("FIP model environment-factor count changed")

    primary_indices = np.asarray(ctx["hss_env_feature_indices"], dtype=np.int64)
    if len(primary_indices) != EXPECTED_PRIMARY_FACTORS:
        raise ValueError("FIP primary HSSI environment-factor count changed")
    if len(np.unique(primary_indices)) != len(primary_indices):
        raise ValueError("primary environment-factor indices are not unique")

    weights = _row_weights(frame)
    environment_background = torch.as_tensor(
        np.asarray(ctx["env_vecs"], dtype=np.float32), device=ctx["device"],
    )
    rng = np.random.default_rng(int(seed))
    sum_abs = np.zeros(EXPECTED_MODEL_FACTORS, dtype=np.float64)
    sum_signed = np.zeros(EXPECTED_MODEL_FACTORS, dtype=np.float64)
    completeness_abs = 0.0
    completeness_signed = 0.0
    explained = 0

    for batch in iter_sample_batches(
        TASK, root, batch_size=int(batch_size), res_dir=res, ctx=ctx,
    ):
        attribution = expected_gradients_batch(
            ctx["model"], batch["x_std"], batch["env"], environment_background,
            nsamples=int(nsamples), rng=rng,
        )
        target = _conditional_completeness_target(
            ctx["model"], batch["x_std"], batch["env"], environment_background,
        )
        residual = attribution.sum(dim=1) - target
        values = attribution.detach().cpu().numpy().astype(np.float64, copy=False)
        sample_indices = np.asarray(batch["sample_idx"], dtype=np.int64)
        batch_weights = weights[sample_indices]
        sum_abs += (np.abs(values) * batch_weights[:, None]).sum(axis=0)
        sum_signed += (values * batch_weights[:, None]).sum(axis=0)
        residual_np = residual.detach().cpu().numpy().astype(np.float64, copy=False)
        completeness_abs += float((np.abs(residual_np) * batch_weights).sum())
        completeness_signed += float((residual_np * batch_weights).sum())
        explained += len(sample_indices)
        print(f"environment GradientSHAP {TASK}: {explained}/{len(frame)}", flush=True)

    if explained != len(frame):
        raise RuntimeError(f"environment GradientSHAP explained {explained}/{len(frame)} records")

    primary_set = set(primary_indices.tolist())
    table = pd.DataFrame({
        "environment_factor_index": np.arange(EXPECTED_MODEL_FACTORS, dtype=np.int64),
        "environment_factor": list(ctx["env_feature_names"]),
        "primary_hssi_factor": [i in primary_set for i in range(EXPECTED_MODEL_FACTORS)],
        "material_mean_abs_shap": sum_abs,
        "material_mean_signed_shap": sum_signed,
    })
    table["rank_all"] = (
        table["material_mean_abs_shap"].rank(method="first", ascending=False).astype(int)
    )
    table["rank_primary"] = pd.Series(pd.NA, index=table.index, dtype="Int64")
    primary_rows = table["primary_hssi_factor"].to_numpy(bool)
    table.loc[primary_rows, "rank_primary"] = (
        table.loc[primary_rows, "material_mean_abs_shap"]
        .rank(method="first", ascending=False).astype(int).to_numpy()
    )
    table = table.sort_values("rank_all", kind="stable").reset_index(drop=True)
    output_csv = res / "environment_gradient_shap_scores_v17.csv"
    table.to_csv(output_csv, index=False)

    payload = {
        "revision": REVISION,
        "status": "PASS",
        "task": TASK,
        "method": "environment-only Expected Gradients (GradientSHAP estimator)",
        "conditional_definition": "environment attribution with each record's genotype held fixed",
        "environment_background": "uniform over the seven observed standardized environment vectors",
        "aggregation": "within-material record mean, then equal weight across 308 materials",
        "n_records": int(len(frame)),
        "n_materials": int(frame["cluster_id"].astype(str).nunique()),
        "n_environment_ids": int(len(ctx["env_ids"])),
        "n_model_environment_factors": EXPECTED_MODEL_FACTORS,
        "n_primary_hssi_factors": int(len(primary_indices)),
        "excluded_from_primary_panel": [
            str(ctx["env_feature_names"][i])
            for i in range(EXPECTED_MODEL_FACTORS) if i not in primary_set
        ],
        "nsamples_per_record": int(nsamples),
        "batch_size": int(batch_size),
        "seed": int(seed),
        "material_weight_sum": float(weights.sum()),
        "weighted_completeness_mae": float(completeness_abs),
        "weighted_completeness_signed_error": float(completeness_signed),
        "output": str(output_csv.resolve()),
    }
    write_json(res / "environment_gradient_shap_audit_v17.json", payload)
    print(json.dumps(json_safe(payload), indent=2, ensure_ascii=False))
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--nsamples", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    run(
        (args.root or fig5_root()).resolve(), nsamples=args.nsamples,
        batch_size=args.batch_size, seed=args.seed,
    )


if __name__ == "__main__":
    main()
