"""Shared formal runner for V15-Dosage and V15-Nucleotide."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
PREPARATION_DIR = HERE.parent
for candidate in (HERE, PREPARATION_DIR):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import wheat_nucleotide_baseline_common as common
import train_predict_v15_wheat_adapted as dosage_adapter
import train_predict_v15_wheat_nucleotide_embedding as nucleotide_core


class V15RecordDataset(Dataset):
    def __init__(
        self,
        prepared: common.PreparedModelData,
        partition: str,
    ) -> None:
        self.dosage = prepared.dosage_standardized
        self.category = (
            None if prepared.category is None else prepared.category.category_id
        )
        self.material_rows = prepared.material_rows[partition]
        self.environment = prepared.environment_x[partition]
        self.phenotype = prepared.phenotype[partition]
        self.environment_group_ids = prepared.environment_group_ids[partition]
        self.input_mode = prepared.input_mode
        if not (
            len(self.material_rows)
            == len(self.environment)
            == len(self.phenotype)
            == len(self.environment_group_ids)
        ):
            raise ValueError("V15 record arrays have inconsistent lengths")

    def __len__(self) -> int:
        return len(self.phenotype)

    def __getitem__(self, index: int):
        material_row = int(self.material_rows[index])
        dosage = torch.from_numpy(self.dosage[material_row])
        if self.input_mode == "nucleotide":
            assert self.category is not None
            category = torch.from_numpy(
                self.category[material_row].astype(np.float32)
            )
            snp_x = torch.stack((dosage, category), dim=-1)
        else:
            snp_x = dosage
        return (
            snp_x,
            torch.from_numpy(self.environment[index]),
            torch.tensor(self.phenotype[index], dtype=torch.float32),
            torch.tensor(self.environment_group_ids[index], dtype=torch.long),
        )


def parser_for(model_name: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Train or validate {model_name} on one canonical FIP task",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    common.add_task_arguments(parser)
    parser.add_argument("--dosage-npz", type=Path, default=common.DEFAULT_DOSAGE_NPZ)
    parser.add_argument(
        "--strict-category-npz", type=Path, default=common.DEFAULT_CATEGORY_NPZ
    )
    parser.add_argument("--snp-index-csv", type=Path, default=common.DEFAULT_SNP_INDEX)
    parser.add_argument(
        "--environment-csv", type=Path, default=common.DEFAULT_ENVIRONMENT_CSV
    )
    parser.add_argument(
        "--environment-schema-json",
        type=Path,
        default=common.DEFAULT_ENVIRONMENT_SCHEMA,
    )
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--pcc-loss-weight", type=float, default=0.05)
    parser.add_argument("--within-env-weight", type=float, default=0.0)
    parser.add_argument("--rank-weight", type=float, default=0.0)
    parser.add_argument("--gate-l2-weight", type=float, default=0.01)
    parser.add_argument("--min-group-size", type=int, default=3)
    parser.add_argument("--category-embedding-dim", type=int, default=4)
    parser.add_argument("--category-residual-init", type=float, default=0.02)
    parser.add_argument("--category-residual-max", type=float, default=0.20)
    parser.add_argument(
        "--g-weight-npy",
        type=Path,
        help="Optional train-only SNP main-effect prior weights, shape [n_snps].",
    )
    parser.add_argument(
        "--gxe-weight-npy",
        type=Path,
        help="Optional train-only SNP-by-environment prior weights, shape [n_snps].",
    )
    parser.add_argument(
        "--architecture-mode",
        choices=("full", "m1_no_gxe_gate", "m2_no_g"),
        default="full",
        help=(
            "Task-aware V15 ablation. "
            "full: original model; "
            "m1_no_gxe_gate: remove GxE SNP signal and turn off GxE gate; "
            "m2_no_g: remove G-main SNP signal."
        ),
    )
    return parser


def choose_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def load_data(
    args: argparse.Namespace, task: common.SplitTask, input_mode: str
) -> common.PreparedModelData:
    return common.prepare_model_data(
        task,
        input_mode=input_mode,
        dosage_npz=args.dosage_npz,
        category_npz=args.strict_category_npz,
        snp_index_csv=args.snp_index_csv,
        environment_csv=args.environment_csv,
        environment_schema_json=args.environment_schema_json,
    )


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(
    prepared: common.PreparedModelData,
    batch_size: int,
    num_workers: int,
    seed: int,
    *,
    shuffle_train: bool,
) -> dict[str, DataLoader]:
    generator = torch.Generator().manual_seed(seed)
    result: dict[str, DataLoader] = {}
    for partition in common.PARTITIONS:
        shuffle = partition == "train" and shuffle_train
        result[partition] = DataLoader(
            V15RecordDataset(prepared, partition),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if shuffle else None,
            worker_init_fn=seed_worker if num_workers else None,
            persistent_workers=bool(num_workers),
        )
    return result


def block_arrays(
    args: argparse.Namespace, prepared: common.PreparedModelData
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    snp_index = pd.read_csv(args.snp_index_csv, low_memory=False)
    return dosage_adapter.build_chromosome_blocks(
        snp_index, prepared.dosage_standardized.shape[1], args.block_size
    )


def load_snp_prior_weights(
    args: argparse.Namespace, n_snps: int
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    g_path = getattr(args, "g_weight_npy", None)
    gxe_path = getattr(args, "gxe_weight_npy", None)
    if g_path is None and gxe_path is None:
        weights = np.ones(n_snps, dtype=np.float32)
        return weights, weights.copy(), {
            "mode": "neutral_all_one",
            "g_weight_path": None,
            "gxe_weight_path": None,
            "neutral_g_and_gxe_weights_all_one": True,
            "train_only_gwas_weights": False,
        }
    if g_path is None or gxe_path is None:
        raise ValueError("--g-weight-npy and --gxe-weight-npy must be provided together")
    g_path, gxe_path = Path(g_path), Path(gxe_path)
    if not g_path.is_file():
        raise FileNotFoundError(f"Missing --g-weight-npy: {g_path}")
    if not gxe_path.is_file():
        raise FileNotFoundError(f"Missing --gxe-weight-npy: {gxe_path}")
    g_weight = np.load(g_path).astype(np.float32, copy=False)
    gxe_weight = np.load(gxe_path).astype(np.float32, copy=False)
    for label, values in (("g_weight", g_weight), ("gxe_weight", gxe_weight)):
        if values.shape != (n_snps,):
            raise ValueError(f"{label} shape mismatch: {values.shape} != {(n_snps,)}")
        if not np.isfinite(values).all():
            raise ValueError(f"{label} contains NaN/Inf")
        if np.any(values < 0):
            raise ValueError(f"{label} contains negative weights")
    return g_weight, gxe_weight, {
        "mode": "train_only_emmax_style",
        "g_weight_path": str(g_path),
        "gxe_weight_path": str(gxe_path),
        "neutral_g_and_gxe_weights_all_one": False,
        "train_only_gwas_weights": True,
        "g_weight_min": float(g_weight.min()),
        "g_weight_max": float(g_weight.max()),
        "g_weight_mean": float(g_weight.mean()),
        "gxe_weight_min": float(gxe_weight.min()),
        "gxe_weight_max": float(gxe_weight.max()),
        "gxe_weight_mean": float(gxe_weight.mean()),
    }


def build_model(
    args: argparse.Namespace,
    prepared: common.PreparedModelData,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    starts, ends, chromosome_ids, block_summary = block_arrays(args, prepared)
    namespace = dosage_adapter.model_namespace(
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
    )
    architecture_mode = getattr(args, "architecture_mode", "full")
    if architecture_mode == "m1_no_gxe_gate":
        # M1 ablation: remove environment-conditioned GxE contribution.
        namespace.base_gxe_scale = 1e-6
        namespace.gate_delta = 0.0
    n_snps = prepared.dosage_standardized.shape[1]
    g_weight, gxe_weight, weight_summary = load_snp_prior_weights(args, n_snps)
    if architecture_mode == "m1_no_gxe_gate":
        gxe_weight = np.zeros_like(gxe_weight, dtype=np.float32)
        weight_summary["architecture_mode"] = architecture_mode
        weight_summary["architecture_ablation"] = (
            "GxE SNP prior weights set to zero; base_gxe_scale=0; gate_delta=0."
        )
    elif architecture_mode == "m2_no_g":
        g_weight = np.zeros_like(g_weight, dtype=np.float32)
        weight_summary["architecture_mode"] = architecture_mode
        weight_summary["architecture_ablation"] = (
            "G-main SNP prior weights set to zero; GxE and environment path retained."
        )
    else:
        weight_summary["architecture_mode"] = architecture_mode
        weight_summary["architecture_ablation"] = "none"
    shared = {
        "n_snps": n_snps,
        "env_dim": prepared.environment_x["train"].shape[1],
        "block_starts": starts,
        "block_ends": ends,
        "n_chromosomes": block_summary["n_chromosomes"],
        "snp_mean": prepared.dosage_mean,
        "snp_std": prepared.dosage_std,
        "device": device,
    }
    if prepared.input_mode == "dosage":
        model = dosage_adapter.instantiate_wheat_v15(
            namespace,
            block_chromosome_ids=chromosome_ids,
            g_weight=g_weight,
            gxe_weight=gxe_weight,
            **shared,
        )
    else:
        model = nucleotide_core.instantiate_model_v15_wheat_nucleotide(
            namespace,
            g_weight=g_weight,
            gxe_weight=gxe_weight,
            block_chrom_ids=chromosome_ids,
            category_embedding_dim=args.category_embedding_dim,
            category_residual_init=args.category_residual_init,
            category_residual_max=args.category_residual_max,
            **shared,
        )
    if getattr(model, "v15_variant", None) != "A":
        raise RuntimeError("V15 model is not protected variant A")
    if tuple(model.BRANCH_NAMES) != (
        "G_main",
        "GxE",
        "Dominance",
        "Heterozygosity",
    ):
        raise RuntimeError("Protected V15 four-branch contract changed")
    block_summary["snp_prior_weights"] = weight_summary
    block_summary["architecture_mode"] = getattr(args, "architecture_mode", "full")
    return model, block_summary


def gradient_summary(module: torch.nn.Module) -> dict[str, Any]:
    gradients = [
        parameter.grad
        for parameter in module.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    finite = bool(gradients) and all(
        torch.isfinite(value).all().item() for value in gradients
    )
    norm = math.sqrt(
        sum(float(value.detach().square().sum().item()) for value in gradients)
    )
    return {
        "has_gradient": bool(gradients),
        "finite": finite,
        "nonzero": norm > 0,
        "norm": norm,
    }


def protected_core_audits(input_mode: str) -> list[dict[str, Any]]:
    paths = [
        "train_predict_v13_b123_pseudom3_refit.py",
        "train_predict_v15_cross_attention_pseudom3_refit.py",
        "wheat_v15_preparation/train_predict_v15_wheat_adapted.py",
    ]
    if input_mode == "nucleotide":
        paths.append(
            "wheat_v15_preparation/train_predict_v15_wheat_nucleotide_embedding.py"
        )
    return [
        common.resolve_protected_file(path, return_audit=True)[1] for path in paths
    ]


def validate_only(
    args: argparse.Namespace,
    prepared: common.PreparedModelData,
    model_name: str,
) -> dict[str, Any]:
    device = choose_device(args.device)
    loaders = make_loaders(
        prepared, min(args.batch_size, 2), 0, args.seed, shuffle_train=False
    )
    model, block_summary = build_model(args, prepared, device)
    snp_x, environment_x, phenotype, _ = next(iter(loaders["train"]))
    snp_x, environment_x, phenotype = (
        snp_x.to(device),
        environment_x.to(device),
        phenotype.to(device),
    )
    model.zero_grad(set_to_none=True)
    prediction_standardized, aux = model(snp_x, environment_x)
    target_standardized = (
        phenotype - prepared.phenotype_mean
    ) / prepared.phenotype_std
    loss = torch.mean((prediction_standardized - target_standardized) ** 2)
    if not torch.isfinite(prediction_standardized).all() or not torch.isfinite(loss):
        raise FloatingPointError("V15 validate-only produced NaN/Inf")
    loss.backward()
    gradient_module = (
        model.genotype_category_embedding
        if prepared.input_mode == "nucleotide"
        else model.block_mlp
    )
    gradients = gradient_summary(gradient_module)
    if not all(gradients[key] for key in ("has_gradient", "finite", "nonzero")):
        raise RuntimeError(f"V15 gradient check failed: {gradients}")
    summary = {
        **common.compact_validation_summary(prepared),
        "model_name": model_name,
        "model_class": model.__class__.__name__,
        "input_shape": list(snp_x.shape),
        "prediction_shape": list(prediction_standardized.shape),
        "prediction_finite": True,
        "loss": float(loss.detach().item()),
        "loss_finite": True,
        "gradient_check": gradients,
        "block_summary": block_summary,
        "protected_core_audits": protected_core_audits(prepared.input_mode),
        "protected_sources_unchanged": True,
        "formal_hyperparameters": {
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
        },
        "formal_training_performed": False,
        "validate_only_not_performance_result": True,
        "device": str(device),
    }
    print(json.dumps(common.json_safe(summary), indent=2, ensure_ascii=False))
    return summary


def make_scaler(amp_enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=amp_enabled)


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    device: torch.device,
    train_mode: bool,
    prepared: common.PreparedModelData,
    args: argparse.Namespace,
    amp_enabled: bool,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    statistics, observed, predicted = nucleotide_core.original_v15.run_epoch_v15(
        model=model,
        loader=loader,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
        train=train_mode,
        y_mean=prepared.phenotype_mean,
        y_std=prepared.phenotype_std,
        use_amp=amp_enabled,
        pcc_loss_weight=args.pcc_loss_weight,
        within_env_weight=args.within_env_weight,
        rank_weight=args.rank_weight,
        gate_l2_weight=args.gate_l2_weight,
        min_group_size=args.min_group_size,
    )
    if not all(math.isfinite(value) for value in statistics.values()):
        raise FloatingPointError("V15 epoch statistics contain NaN/Inf")
    if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
        raise FloatingPointError("V15 epoch outputs contain NaN/Inf")
    return statistics, observed, predicted


def train(
    args: argparse.Namespace,
    prepared: common.PreparedModelData,
    model_name: str,
    model_slug: str,
) -> None:
    task = prepared.task
    output_dir = args.output_dir or common.default_formal_output_dir(
        model_slug, task, args.seed
    )
    common.ensure_new_output(output_dir)
    common.write_slurm_identity(output_dir)
    device = choose_device(args.device)
    amp_enabled = bool(args.amp and device.type == "cuda")
    loaders = make_loaders(
        prepared, args.batch_size, args.num_workers, args.seed, shuffle_train=True
    )
    model, block_summary = build_model(args, prepared, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = make_scaler(amp_enabled)
    started = time.perf_counter()
    history: list[dict[str, Any]] = []
    best_rmse, best_epoch, bad_epochs = math.inf, 0, 0
    for epoch in range(1, args.epochs + 1):
        train_stats, _, _ = run_epoch(
            model, loaders["train"], optimizer, scaler, device, True, prepared, args, amp_enabled
        )
        validation_stats, validation_observed, validation_predicted = run_epoch(
            model,
            loaders["validation"],
            optimizer,
            scaler,
            device,
            False,
            prepared,
            args,
            amp_enabled,
        )
        validation_metrics = common.regression_metrics(
            validation_observed, validation_predicted
        )
        improved = validation_metrics["rmse"] < best_rmse
        if improved:
            best_rmse = float(validation_metrics["rmse"])
            best_epoch, bad_epochs = epoch, 0
            torch.save(
                {"model_state_dict": model.state_dict(), "epoch": epoch},
                output_dir / "best_validation_rmse.pt",
            )
        else:
            bad_epochs += 1
        history.append(
            {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_stats.items()},
                **{
                    f"validation_loss_{key}": value
                    for key, value in validation_stats.items()
                },
                **{
                    f"validation_metric_{key}": value
                    for key, value in validation_metrics.items()
                },
                "validation_improved": improved,
            }
        )
        if bad_epochs >= args.patience:
            break
    checkpoint = torch.load(
        output_dir / "best_validation_rmse.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    evaluation_loaders = make_loaders(
        prepared, args.batch_size, args.num_workers, args.seed, shuffle_train=False
    )
    metrics_by_partition: dict[str, dict[str, Any]] = {}
    predictions: dict[str, np.ndarray] = {}
    for partition in common.PARTITIONS:
        _, observed, predicted = run_epoch(
            model,
            evaluation_loaders[partition],
            optimizer,
            scaler,
            device,
            False,
            prepared,
            args,
            amp_enabled,
        )
        predictions[partition] = predicted
        metrics_by_partition[partition] = common.regression_metrics(observed, predicted)
        common.prediction_frame(
            prepared.frames[partition],
            predicted,
            partition,
            task=task,
            model_name=model_name,
        ).to_csv(output_dir / f"predictions_{partition}.csv", index=False)
    common.group_metrics_by_environment(
        prepared.frames["test"], predictions["test"]
    ).to_csv(output_dir / "test_group_metrics.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    payload = common.metrics_payload(
        model_name=model_name,
        task=task,
        seed=args.seed,
        validation_metrics=metrics_by_partition["validation"],
        test_metrics=metrics_by_partition["test"],
        train_metrics=metrics_by_partition["train"],
        best_epoch=best_epoch,
        best_validation_rmse=best_rmse,
        early_stopping_metric="validation RMSE",
        formal_training=True,
    )
    common.write_json(output_dir / "metrics.json", payload)
    common.write_json(output_dir / "preprocessing_summary.json", prepared.preprocessing_summary)
    common.write_json(
        output_dir / "model_summary.json",
        {
            "model_name": model_name,
            "input_mode": prepared.input_mode,
            "protected_core_audits": protected_core_audits(prepared.input_mode),
            "protected_sources_unchanged": True,
            "block_summary": block_summary,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "configuration": vars(args),
        },
    )
    common.write_json(
        output_dir / "resource_usage.json",
        {
            "elapsed_seconds": time.perf_counter() - started,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "amp_enabled": amp_enabled,
            "dependencies": common.dependency_versions(),
        },
    )
    print(json.dumps(common.json_safe(payload), indent=2, ensure_ascii=False))


def run_cli(input_mode: str, model_name: str, model_slug: str) -> None:
    parser = parser_for(model_name)
    args = parser.parse_args()
    if any(
        value <= 0
        for value in (
            args.epochs,
            args.patience,
            args.batch_size,
            args.block_size,
            args.d_model,
            args.n_heads,
            args.n_layers,
        )
    ):
        parser.error("epoch/model/batch settings must be positive")
    common.seed_everything(args.seed)
    task = common.resolve_task_from_args(args)
    if not task.available:
        print(
            json.dumps(
                common.unavailable_task_payload(task, model_name),
                indent=2,
                ensure_ascii=False,
            )
        )
        return
    prepared = load_data(args, task, input_mode)
    if args.validate_only:
        validate_only(args, prepared, model_name)
        return
    train(args, prepared, model_name, model_slug)
