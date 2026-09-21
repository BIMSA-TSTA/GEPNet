#!/usr/bin/env python3
"""FIP HGR all-data refit entry point for Fig5 interpretation.

Locked design
-------------
* model architecture: V15-Dosage-ConcatLinearFusion-ThenFusedCA with Dominance
  ENABLED (vendored component_model.configure now sets disable_dominance=False)
  and Heterozygosity enabled.
* loss: paired PCC/MSE loss selected by validation MacroPCC
  (passed to the vendored run_epoch_v15_teacher_ordergate; within-env / rank /
   gate-l2 are diagnostics only).
* checkpoint: the fixed final epoch, chosen before this refit from the existing
  Figure-4 CV runs.  No train/validation/test split is used here.
* data: all 1,048 phenotype records; preprocessing and priors fit on all data.

``run_fip_training`` is importable so ``hss_factor.py`` can refit after
within-environment phenotype permutation for cellwise significance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for candidate in (str(HERE), str(ROOT), str(ROOT / "vendor")):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from attribution_common import SEED, fig5_root, write_json
import fip_common as common
import fip_training_common as training_common

TRAIT = "height_max_growth_rate"
SPLIT_TASK_ID = "height_max_growth_rate_full_seed3407"


def make_namespace(
    *,
    seed: int = SEED,
    device: str = "cuda",
    amp: bool = True,
    epochs: int = 60,
    patience: int = 7,
    batch_size: int = 32,
    num_workers: int = 8,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    block_size: int = 2048,
    d_model: int = 64,
    n_heads: int = 4,
    n_layers: int = 2,
    dropout: float = 0.15,
    pcc_loss_weight: float = 1.5,
    rmse_weight: float = 0.5,
    within_env_weight: float = 0.0,
    rank_weight: float = 0.0,
    gate_l2_weight: float = 0.01,
    min_group_size: int = 3,
    data_dir: Path | None = None,
) -> Namespace:
    data_dir = data_dir or fig5_root() / "data/fip_hgr_full"
    wheat_prep = fig5_root() / "external_inputs/wheat_preparation"
    return Namespace(
        seed=int(seed),
        device=device,
        amp=bool(amp),
        epochs=int(epochs),
        patience=int(patience),
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        learning_rate=float(learning_rate),
        weight_decay=float(weight_decay),
        block_size=int(block_size),
        d_model=int(d_model),
        n_heads=int(n_heads),
        n_layers=int(n_layers),
        dropout=float(dropout),
        pcc_loss_weight=float(pcc_loss_weight),
        rmse_weight=float(rmse_weight),
        within_env_weight=float(within_env_weight),
        rank_weight=float(rank_weight),
        gate_l2_weight=float(gate_l2_weight),
        min_group_size=int(min_group_size),
        category_embedding_dim=4,
        category_residual_init=0.02,
        category_residual_max=0.20,
        dosage_npz=wheat_prep / "server_ready/genotype_mapped_only/genotype_allele2_count.npz",
        strict_category_npz=wheat_prep / "server_ready/genotype_mapped_only/genotype_category_id_strict.npz",
        snp_index_csv=Path(data_dir) / "snp_index.csv",
        environment_csv=wheat_prep / "server_ready/environment_features_raw.csv",
        environment_schema_json=wheat_prep / "server_ready/environment_feature_schema.json",
        g_weight_npy=Path(data_dir) / "weights/g_weight.npy",
        gxe_weight_npy=Path(data_dir) / "weights/gxe_weight.npy",
        component_ablation="baseline",
        task_id=None,
        task_manifest=None,
        trait=TRAIT,
        scenario="FULL",
        target_environment=None,
        fold=0,
        split_dir=None,
        validate_only=False,
        output_dir=None,
    )


def load_dosage(data_dir: Path) -> common.DosageMatrix:
    dosage_path = data_dir / "dosage_standardized.npz"
    if not dosage_path.is_file():
        raise FileNotFoundError(f"run prepare_fip_full.py first: {dosage_path}")
    npz = np.load(dosage_path, allow_pickle=False)
    standardized = np.asarray(npz["dosage"], dtype=np.float32)
    prepare_audit_path = Path(data_dir) / "prepare_audit.json"
    material_path = Path("__missing_raw_dosage__")
    if prepare_audit_path.is_file():
        prepare_audit = json.loads(prepare_audit_path.read_text(encoding="utf-8"))
        material_path = Path(prepare_audit.get("dosage", {}).get("path", material_path))
    if not material_path.is_file():
        material_path = Path(data_dir) / "material_ids.npy"
        material_ids = [str(x) for x in np.load(material_path, allow_pickle=True).tolist()]
        dosage = None
    else:
        with np.load(material_path, allow_pickle=True) as archive:
            dosage = np.asarray(archive["allele2_dosage"], dtype=np.float32)
            material_ids = [str(x) for x in archive["material_ids"].tolist()]
        if dosage.shape != standardized.shape:
            raise ValueError("dosage npz and standardized npz shapes differ")
    material_to_row = {value: i for i, value in enumerate(material_ids)}
    summary = {
        "path": str(material_path.resolve()),
        "shape": list(standardized.shape),
        "dtype": str(standardized.dtype),
        "standardized_source": str(dosage_path.resolve()),
    }
    return common.DosageMatrix(
        dosage=standardized if dosage is None else dosage,
        material_ids=np.asarray(material_ids, dtype=object),
        marker_ids=np.asarray([str(i) for i in range(standardized.shape[1])], dtype=object),
        material_to_row=material_to_row,
        summary=summary,
    )


def build_prepared(
    data_dir: Path,
    args: Namespace,
    phenotype_permutation_seed: int | None = None,
    phenotype_permutation_mode: str = "within_environment",
    full_data_refit: bool = True,
) -> common.PreparedModelData:
    """Assemble the locked all-data PreparedModelData.

    The source split pieces are joined without changing their row set. Every
    joined record enters the loss. The duplicate ``validation`` view is
    diagnostic-only and never selects a checkpoint.
    """
    data_dir = data_dir.resolve()
    split_dir = data_dir / "split"
    frames: dict[str, pd.DataFrame] = {}
    for name in ("train", "validation", "test"):
        path = split_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path, low_memory=False)
        missing = sorted(set(common.REQUIRED_SPLIT_COLUMNS) - set(df.columns))
        if missing:
            raise ValueError(f"{name} split lacks columns: {missing}")
        frames[name] = df.reset_index(drop=True)

    if not full_data_refit:
        raise ValueError("Fig5 v13 only supports the locked all-data refit")

    full = pd.concat([frames["train"], frames["validation"]], ignore_index=True)
    if full["sample_id"].astype(str).duplicated().any():
        raise ValueError("FIP full-data source contains duplicate sample_id")
    if len(full) != 1048 or full["material_id"].astype(str).nunique() != 308:
        raise ValueError("FIP all-data refit requires exactly 1,048 records and 308 materials")
    full = full.reset_index(drop=True)
    frames = {
        "train": full.copy(),
        # A duplicate full-data loader is diagnostics-only; it never selects a
        # checkpoint and never withholds a record from the training loss.
        "validation": full.copy(),
        "test": full.iloc[0:0].copy(),
    }

    if phenotype_permutation_mode not in ("within_environment", "global"):
        raise ValueError(
            "phenotype_permutation_mode must be 'within_environment' or 'global'"
        )

    if phenotype_permutation_seed is not None:
        rng = np.random.default_rng(int(phenotype_permutation_seed))
        permuted = frames["train"]["phenotype"].to_numpy(dtype=np.float32).copy()
        if phenotype_permutation_mode == "global":
            permuted = rng.permutation(permuted)
        else:
            for _, indices in frames["train"].groupby(
                "environment_id", sort=True,
            ).groups.items():
                idx = np.asarray(list(indices), dtype=np.int64)
                permuted[idx] = rng.permutation(permuted[idx])
        frames["train"]["phenotype"] = permuted
        frames["validation"]["phenotype"] = permuted.copy()

    dosage = load_dosage(data_dir)
    if not set(frames["train"]["material_id"].astype(str)).issubset(
        set(dosage.material_ids.tolist())
    ):
        raise ValueError("train materials are not covered by the dosage matrix")

    material_rows: dict[str, np.ndarray] = {}
    for name, frame in frames.items():
        absent = sorted(set(frame["material_id"].astype(str)) - set(dosage.material_to_row))
        if absent:
            raise ValueError(f"{name} materials lack SNP rows: {absent[:10]}")
        labels = frame["material_id"].astype(str)
        material_rows[name] = np.asarray(
            [dosage.material_to_row[v] for v in labels], dtype=np.int64,
        )

    env_ids = json.loads((data_dir / "env_ids.json").read_text(encoding="utf-8"))
    env_data = np.load(data_dir / "env_features.npz")
    env_vecs = np.asarray(env_data["vectors"], dtype=np.float32)
    env_lookup = {name: i for i, name in enumerate(env_ids)}
    environment_x: dict[str, np.ndarray] = {}
    environment_group_ids: dict[str, np.ndarray] = {}
    for name, frame in frames.items():
        env_idx = frame["environment_id"].astype(str).map(env_lookup).to_numpy(dtype=np.int64)
        if (env_idx < 0).any():
            raise ValueError(f"{name} contains environments missing from env_features.npz")
        environment_x[name] = env_vecs[env_idx].astype(np.float32)
        environment_group_ids[name] = env_idx

    phenotype = {
        name: frame["phenotype"].to_numpy(dtype=np.float32) for name, frame in frames.items()
    }
    phenotype_mean = float(phenotype["train"].mean())
    phenotype_std = float(phenotype["train"].std(ddof=0))
    if not math.isfinite(phenotype_std) or phenotype_std <= 0:
        raise ValueError("train phenotype std is invalid")
    phenotype_standardized = {
        name: ((values - phenotype_mean) / phenotype_std).astype(np.float32)
        for name, values in phenotype.items()
    }

    mean = np.load(data_dir / "dosage_mean.npy").astype(np.float32)
    std = np.load(data_dir / "dosage_std.npy").astype(np.float32)
    standardized = np.asarray(np.load(data_dir / "dosage_standardized.npz")["dosage"], dtype=np.float32)

    prepare_audit = json.loads((data_dir / "prepare_audit.json").read_text(encoding="utf-8"))
    task = common.SplitTask(
        task_id=9001,
        trait=TRAIT,
        scenario="FULL",
        target_environment=None,
        fold=0,
        split_dir=split_dir.resolve(),
        output_key="height_max_growth_rate/full/seed3407",
        split_task_id=SPLIT_TASK_ID,
        available=True,
        low_sample_test=False,
        stability_flag="standard",
        manifest_path=None,
        manifest_record={},
    )
    preprocessing_summary = {
        "task": common.task_identity(task),
        "input_mode": "dosage",
        "input_contract": "fixed-direction 0/1/2 declared-allele_2 dosage only",
        "record_counts": {name: int(len(frame)) for name, frame in frames.items()},
        "scenario_leakage": {
            "passed": True,
            "rule": "not applicable: fixed-epoch all-data explanatory refit",
            "strict_partition_audit_skipped": False,
            **prepare_audit.get("split", {}),
        },
        "dosage_preprocessor": {
            "fit_partition": "all data",
            "fit_scope": "all 308 unique materials",
            "validation_used": False,
            "test_used": False,
        },
        "environment_preprocessor": {
            "fit_partition": "all data",
            "fit_scope": prepare_audit.get("env", {}).get("fit_scope"),
            "train_environment_ids": prepare_audit.get("env", {}).get("train_environment_ids"),
            "retained_features": prepare_audit.get("env", {}).get("retained_features"),
        },
        "phenotype_standardization": {
            "fit_partition": "all data",
            "fit_scope": "all 1,048 records",
            "mean": phenotype_mean,
            "std_ddof_0": phenotype_std,
        },
        "training_phenotype_fingerprint_float32": hashlib.sha256(
            np.asarray(phenotype["train"], dtype=np.float32).tobytes()
        ).hexdigest(),
        "validation_used_for_preprocessing": False,
        "test_used_for_preprocessing": False,
        "phenotype_permutation_seed": phenotype_permutation_seed,
        "phenotype_permutation_mode": (
            phenotype_permutation_mode
            if phenotype_permutation_seed is not None else None
        ),
        "randomization_unit": (
            (
                "phenotypes globally permuted across all 1,048 records; "
                "material/genotype/environment inputs remain fixed"
                if phenotype_permutation_mode == "global"
                else
                "phenotypes permuted among materials within each environment; "
                "environment vectors and group sizes unchanged"
            )
            if phenotype_permutation_seed is not None
            else None
        ),
    }
    return common.PreparedModelData(
        task=task,
        frames=frames,
        dosage=dosage,
        dosage_standardized=standardized,
        dosage_mean=mean,
        dosage_std=std,
        category=None,
        material_rows=material_rows,
        environment_x=environment_x,
        environment_group_ids=environment_group_ids,
        phenotype=phenotype,
        phenotype_standardized=phenotype_standardized,
        phenotype_mean=phenotype_mean,
        phenotype_std=phenotype_std,
        preprocessing_summary=preprocessing_summary,
        input_mode="dosage",
        data_source="real",
    )


def macro_pcc_from_partition(prepared: common.PreparedModelData, partition: str,
                             observed: np.ndarray, predicted: np.ndarray) -> float:
    if len(prepared.frames[partition]) == 0:
        return float("nan")
    group = common.group_metrics_by_environment(prepared.frames[partition], predicted)
    values = pd.to_numeric(group["pearson"], errors="coerce").dropna()
    return float(values.mean()) if len(values) else float("nan")


def validate_methods_loss(root: Path, pcc_loss_weight: float, mse_loss_weight: float) -> float:
    """Return lambda after enforcing the Methods grid and coefficient mapping."""
    loss_lambda = float(pcc_loss_weight) / 2.0
    if not math.isclose(
        float(mse_loss_weight), 2.0 * (1.0 - loss_lambda),
        rel_tol=0.0, abs_tol=1.0e-12,
    ):
        raise ValueError("loss weights must equal 2*lambda and 2*(1-lambda)")
    grid_path = root / "config/grid_search.json"
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    allowed = [float(value) for value in grid["parameters"]["loss_lambda"]]
    if loss_lambda not in allowed:
        raise ValueError(f"loss lambda {loss_lambda} is outside the Methods grid {allowed}")
    return loss_lambda


def run_fip_training(
    *,
    root: Path,
    data_dir: Path,
    output_dir: Path,
    epochs: int,
    patience: int,
    batch_size: int,
    num_workers: int,
    seed: int,
    phenotype_permutation_seed: int | None = None,
    phenotype_permutation_mode: str = "within_environment",
    g_weight_override: Path | None = None,
    gxe_weight_override: Path | None = None,
    pcc_loss_weight: float = 1.5,
    rmse_weight: float = 0.5,
) -> dict[str, Any]:
    """Fixed-epoch FIP HGR refit with every record in the training loss."""
    loss_lambda = validate_methods_loss(root, pcc_loss_weight, rmse_weight)
    data_dir = data_dir.resolve()
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        superseded = output_dir.with_name(output_dir.name + f".superseded_{stamp}")
        output_dir.rename(superseded)
        print(f"Nonempty output dir moved to {superseded}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    args = make_namespace(
        seed=seed, epochs=epochs, patience=patience, batch_size=batch_size,
        num_workers=num_workers, pcc_loss_weight=pcc_loss_weight,
        rmse_weight=rmse_weight, data_dir=data_dir,
    )
    if g_weight_override is not None:
        args.g_weight_npy = Path(g_weight_override).resolve()
    if gxe_weight_override is not None:
        args.gxe_weight_npy = Path(gxe_weight_override).resolve()
    common.seed_everything(args.seed)
    prepared = build_prepared(
        data_dir, args, phenotype_permutation_seed=phenotype_permutation_seed,
        phenotype_permutation_mode=phenotype_permutation_mode,
        full_data_refit=True,
    )
    device = training_common.choose_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    loaders = training_common.make_loaders(
        prepared, args.batch_size, args.num_workers, args.seed, shuffle_train=True
    )
    model, block_summary, fusion = training_common.build_model(args, prepared, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = training_common.make_scaler(amp_enabled)

    started = time.perf_counter()
    history: list[dict[str, Any]] = []
    checkpoint_path = output_dir / "model_full_data_final.pt"

    for epoch in range(1, args.epochs + 1):
        train_stats, _, _ = training_common.run_epoch(
            model, loaders["train"], optimizer, scaler, device, True, prepared, args, amp_enabled
        )
        if epoch == args.epochs:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "checkpoint_selection": "fixed final epoch; no validation selection",
                    "y_mean": prepared.phenotype_mean,
                    "y_std": prepared.phenotype_std,
                    "args": vars(args),
                },
                checkpoint_path,
            )
        history.append(
            {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_stats.items()},
            }
        )
        print(
            f"FIP full-data epoch {epoch:03d}/{args.epochs:03d} | "
            f"train_loss={train_stats['loss']:.4f}",
            flush=True,
        )

    if not checkpoint_path.is_file():
        raise RuntimeError("FIP full-data refit did not save the fixed final epoch")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    eval_loaders = training_common.make_loaders(
        prepared, args.batch_size, args.num_workers, args.seed, shuffle_train=False
    )
    metrics_by_partition: dict[str, dict[str, Any]] = {}
    predictions: dict[str, np.ndarray] = {}
    for partition in ("train",):
        if len(prepared.frames[partition]) == 0:
            continue
        _, observed, predicted = training_common.run_epoch(
            model, eval_loaders[partition], optimizer, scaler, device, False,
            prepared, args, amp_enabled,
        )
        predictions[partition] = predicted
        metrics_by_partition[partition] = common.regression_metrics(observed, predicted)
        common.prediction_frame(
            prepared.frames[partition], predicted, partition,
            task=prepared.task, model_name="V15-Fig5-FIP-HGR",
        ).to_csv(output_dir / f"predictions_{partition}.csv", index=False)
        macro = macro_pcc_from_partition(prepared, partition, observed, predicted)
        metrics_by_partition[partition]["macro_pcc"] = macro

    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    payload = common.metrics_payload(
        model_name="V15-Fig5-FIP-HGR",
        task=prepared.task,
        seed=args.seed,
        validation_metrics={},
        test_metrics=metrics_by_partition.get("test", {}),
        train_metrics=metrics_by_partition.get("train", {}),
        best_epoch=args.epochs,
        best_validation_macro_pcc=None,
        early_stopping_metric="none; fixed epoch from prior Figure-4 CV",
        formal_training=True,
        y_shuffle_seed=phenotype_permutation_seed,
        genotype_permutation_seed=None,
        fig5_effective_loss=(
            f"{float(args.pcc_loss_weight):g} * (1 - MacroPCC) + "
            f"{float(args.rmse_weight):g} * standardized MSE "
            "(within-env/rank/gate-l2 diagnostics only)"
        ),
    )
    common.write_json(output_dir / "metrics.json", payload)
    common.write_json(output_dir / "preprocessing_summary.json", prepared.preprocessing_summary)
    common.write_json(
        output_dir / "model_summary.json",
        {
            "model_name": "V15-Fig5-FIP-HGR",
            "input_mode": prepared.input_mode,
            "component_ablation": "baseline",
            "dominance_enabled": True,
            "heterozygosity_enabled": True,
            "block_summary": block_summary,
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "configuration": vars(args),
        },
    )
    write_json(
        output_dir / "run_audit.json",
        {
            "status": "PASS",
            "task": "fip_hgr",
            "dataset": "FIP HGR (full)",
            "checkpoint": str(checkpoint_path.resolve()),
            "fixed_epoch": int(args.epochs),
            "pcc_loss_weight": float(args.pcc_loss_weight),
            "mse_loss_weight": float(args.rmse_weight),
            "loss_lambda": loss_lambda,
            "phenotype_permutation_seed": phenotype_permutation_seed,
            "phenotype_permutation_mode": (
                phenotype_permutation_mode
                if phenotype_permutation_seed is not None else None
            ),
            "randomization": (
                (
                    "global phenotype permutation across all 1,048 records"
                    if phenotype_permutation_mode == "global"
                    else "within-environment phenotype permutation"
                )
                if phenotype_permutation_seed is not None
                else None
            ),
            "design": "all 1,048 records in loss; no held-out validation/test; fixed final epoch",
        },
    )
    write_assembly(root, data_dir, output_dir, args, prepared)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def write_assembly(root: Path, data_dir: Path, output_dir: Path,
                   args: Namespace, prepared: common.PreparedModelData) -> None:
    data_dir = data_dir.resolve()
    output_dir = output_dir.resolve()
    env_ids = json.loads((data_dir / "env_ids.json").read_text(encoding="utf-8"))
    env_ref = np.load(data_dir / "env_ref.npy").astype(np.float64)
    assembly = {
        "task": "fip_hgr",
        "checkpoint": str(output_dir / "model_full_data_final.pt"),
        "n_snps": int(prepared.dosage_standardized.shape[1]),
        "block_size": int(args.block_size),
        "d_model": int(args.d_model),
        "n_heads": int(args.n_heads),
        "n_layers": int(args.n_layers),
        "dropout": float(args.dropout),
        "snp_index_csv": str((data_dir / "snp_index.csv").resolve()),
        "dosage_standardized_npz": str((data_dir / "dosage_standardized.npz").resolve()),
        "dosage_missing_mask_npz": str((data_dir / "dosage_missing_mask.npz").resolve()),
        "snp_mean_npy": str((data_dir / "dosage_mean.npy").resolve()),
        "snp_std_npy": str((data_dir / "dosage_std.npy").resolve()),
        "g_weight_npy": str(Path(args.g_weight_npy).resolve()),
        "gxe_weight_npy": str(Path(args.gxe_weight_npy).resolve()),
        "env_features_npz": str((data_dir / "env_features.npz").resolve()),
        "env_ids": env_ids,
        "env_ref": env_ref.tolist(),
        "samples_csv": str((output_dir / "samples.csv").resolve()),
        "y_mean": float(prepared.phenotype_mean),
        "y_std": float(prepared.phenotype_std),
        "seed": int(args.seed),
        "args": vars(args),
    }
    write_json(output_dir / "assembly.json", assembly)
    import shutil

    shutil.copy2(data_dir / "samples.csv", output_dir / "samples.csv")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=0, help="ignored: full-data refit uses fixed epochs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--pcc-loss-weight", type=float, default=1.5)
    parser.add_argument("--rmse-weight", type=float, default=0.5)
    parser.add_argument("--phenotype-permutation-seed", type=int, default=None,
                        help="internal: shuffle phenotype within each environment")
    parser.add_argument(
        "--phenotype-permutation-mode",
        choices=("within_environment", "global"),
        default="within_environment",
        help="internal: restricted within-environment or global random-label null",
    )
    args = parser.parse_args()

    root = (args.root or fig5_root()).resolve()
    data_dir = (args.data_dir or root / "data/fip_hgr_full").resolve()
    output_dir = (args.output_dir or root / "results/fip_hgr").resolve()
    run_fip_training(
        root=root, data_dir=data_dir, output_dir=output_dir,
        epochs=args.epochs, patience=args.patience, batch_size=args.batch_size,
        num_workers=args.num_workers, seed=args.seed,
        phenotype_permutation_seed=args.phenotype_permutation_seed,
        phenotype_permutation_mode=args.phenotype_permutation_mode,
        pcc_loss_weight=args.pcc_loss_weight, rmse_weight=args.rmse_weight,
    )


if __name__ == "__main__":
    main()
