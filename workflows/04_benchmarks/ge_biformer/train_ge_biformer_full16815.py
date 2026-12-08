#!/usr/bin/env python3
"""Train the official GE-BiFormer architecture on one full-SNP FIP task."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
OFFICIAL_ALGO = ROOT / "vendor" / "ge_biformer_official" / "algorithm"
if str(OFFICIAL_ALGO) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_ALGO))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from config import config  # noqa: E402
from model import GeneEnvAttentionModelWithMoE  # noqa: E402
from fip_adapter import (  # noqa: E402
    FIP_BASE,
    TARGET_SCALE_CHOICES,
    common,
    make_loaders,
    prepare_model_data,
    values_to_original_scale,
)


MODEL_NAME = "GE-BiFormer-FIP-Full16815-NewProtocol"
DEFAULT_MANIFEST = common.DEFAULT_TASK_MANIFEST


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def corr(observed, predicted) -> float:
    observed = np.asarray(observed, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    if valid.sum() < 3:
        return float("nan")
    y, p = observed[valid], predicted[valid]
    if np.std(y) == 0 or np.std(p) == 0:
        return float("nan")
    return float(np.corrcoef(y, p)[0, 1])


def regression_metrics(observed, predicted) -> dict[str, float | int]:
    observed = np.asarray(observed, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    valid = np.isfinite(observed) & np.isfinite(predicted)
    y, p = observed[valid], predicted[valid]
    if not len(y):
        return {
            "n": 0,
            "pearson": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
        }
    mse = float(np.mean((y - p) ** 2))
    denominator = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": int(len(y)),
        "pearson": corr(y, p),
        "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(y - p))),
        "r2": (
            float(1.0 - np.sum((y - p) ** 2) / denominator)
            if denominator > 0
            else float("nan")
        ),
    }


def make_prediction_frame(frame, observed, predicted, split: str) -> pd.DataFrame:
    output = frame.copy().reset_index(drop=True)
    output["partition"] = split
    output["observed"] = np.asarray(observed).reshape(-1)
    output["predicted"] = np.asarray(predicted).reshape(-1)
    return output


def _group_codes(environment_groups, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(environment_groups):
        raw = environment_groups.detach().cpu().numpy().reshape(-1)
    else:
        raw = np.asarray(environment_groups).reshape(-1)
    codes, _ = pd.factorize(raw, sort=False)
    return torch.as_tensor(codes, dtype=torch.long, device=device)


def differentiable_macro_pcc_loss(
    observed: torch.Tensor,
    predicted: torch.Tensor,
    environment_groups,
    min_group_size: int,
) -> tuple[torch.Tensor, int]:
    observed = observed.float()
    predicted = predicted.float()
    codes = _group_codes(environment_groups, predicted.device)
    correlations = []
    for code in torch.unique(codes):
        mask = codes == code
        if int(mask.sum().item()) < int(min_group_size):
            continue
        y = observed[mask] - observed[mask].mean()
        p = predicted[mask] - predicted[mask].mean()
        denominator = torch.sqrt(torch.sum(y * y) * torch.sum(p * p) + 1.0e-8)
        correlations.append(torch.sum(y * p) / denominator)

    if not correlations and observed.numel() >= int(min_group_size):
        y = observed - observed.mean()
        p = predicted - predicted.mean()
        denominator = torch.sqrt(torch.sum(y * y) * torch.sum(p * p) + 1.0e-8)
        correlations.append(torch.sum(y * p) / denominator)

    if not correlations:
        return predicted.sum() * 0.0 + 1.0, 0
    macro = torch.stack(correlations).mean().clamp(-1.0, 1.0)
    return 1.0 - macro, len(correlations)


def macro_pcc_numpy(observed, predicted, groups, min_group_size: int) -> float:
    observed = np.asarray(observed, dtype=float).reshape(-1)
    predicted = np.asarray(predicted, dtype=float).reshape(-1)
    groups = np.asarray(groups).reshape(-1)
    codes, _ = pd.factorize(groups, sort=False)
    values = []
    for code in np.unique(codes):
        mask = codes == code
        if int(mask.sum()) < int(min_group_size):
            continue
        value = corr(observed[mask], predicted[mask])
        if np.isfinite(value):
            values.append(value)
    if values:
        return float(np.mean(values))
    return corr(observed, predicted)


def run_epoch(
    model,
    loader,
    device,
    prepared,
    *,
    target_scale: str,
    optimizer=None,
    train: bool = False,
    amp_enabled: bool = False,
    min_group_size: int = 3,
):
    model.train(train)
    total_main = 0.0
    total_objective = 0.0
    total_mse = 0.0
    total_pcc_loss = 0.0
    total_aux = 0.0
    total_entropy = 0.0
    n_total = 0
    observed_all, predicted_all, groups_all = [], [], []

    for snp, environment, observed, environment_groups in loader:
        snp = snp.to(device, non_blocking=True).float()
        environment = environment.to(device, non_blocking=True).float()
        observed = observed.to(device, non_blocking=True).float().reshape(-1)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
            enabled=bool(amp_enabled),
        ):
            predicted, auxiliary_loss = model(
                snp, environment, hard_clustering=False
            )
            predicted = predicted.reshape(-1)
            mse_loss = F.mse_loss(predicted, observed)
            pcc_loss, _ = differentiable_macro_pcc_loss(
                observed,
                predicted,
                environment_groups,
                min_group_size=min_group_size,
            )
            main_loss = 1.5 * pcc_loss + 0.5 * mse_loss

            if train:
                clustering_info = model.get_clustering_info()
                clustering_loss = predicted.new_zeros(())
                entropy_value = predicted.new_zeros(())
                if clustering_info is not None:
                    entropy_value = clustering_info.get(
                        "entropy", predicted.new_zeros(())
                    )
                    diversity = clustering_info.get(
                        "diversity", predicted.new_zeros(())
                    )
                    clustering_loss = (
                        float(config.get("clustering_entropy_weight", 0.05))
                        * entropy_value
                        + float(config.get("clustering_diversity_weight", 0.01))
                        * diversity
                    )
                objective = (
                    main_loss
                    + float(config["aux_loss_coef"]) * auxiliary_loss
                    + clustering_loss
                )
            else:
                entropy_value = predicted.new_zeros(())
                objective = main_loss

        if train:
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        batch_size = int(observed.numel())
        total_main += float(main_loss.detach().cpu()) * batch_size
        total_objective += float(objective.detach().cpu()) * batch_size
        total_mse += float(mse_loss.detach().cpu()) * batch_size
        total_pcc_loss += float(pcc_loss.detach().cpu()) * batch_size
        total_aux += float(auxiliary_loss.detach().cpu()) * batch_size
        total_entropy += float(entropy_value.detach().cpu()) * batch_size
        n_total += batch_size
        observed_all.append(observed.detach().cpu().numpy())
        predicted_all.append(predicted.detach().cpu().numpy())
        if torch.is_tensor(environment_groups):
            groups_all.append(environment_groups.detach().cpu().numpy().reshape(-1))
        else:
            groups_all.append(np.asarray(environment_groups).reshape(-1))

    observed_model_scale = np.concatenate(observed_all)
    predicted_model_scale = np.concatenate(predicted_all)
    groups = np.concatenate(groups_all)
    observed_raw = values_to_original_scale(
        observed_model_scale, prepared, target_scale
    )
    predicted_raw = values_to_original_scale(
        predicted_model_scale, prepared, target_scale
    )
    exact_macro_pcc = macro_pcc_numpy(
        observed_raw, predicted_raw, groups, min_group_size=min_group_size
    )
    statistics = {
        "main_composite": total_main / max(n_total, 1),
        "macro_pcc_loss_batch_mean": total_pcc_loss / max(n_total, 1),
        "mse_model_scale": total_mse / max(n_total, 1),
        "objective": total_objective / max(n_total, 1),
        "aux_loss": total_aux / max(n_total, 1),
        "clustering_entropy": total_entropy / max(n_total, 1),
        "macro_pcc": exact_macro_pcc,
        **regression_metrics(observed_raw, predicted_raw),
    }
    return statistics, observed_raw, predicted_raw


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train GE-BiFormer on one canonical full-16,815-SNP FIP task"
    )
    common.add_task_arguments(parser)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cuda")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=int(config["epochs"]))
    parser.add_argument("--early-patience", type=int, default=5)
    parser.add_argument("--min-group-size", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-epochs", type=int, default=2)
    parser.add_argument(
        "--target-scale", choices=TARGET_SCALE_CHOICES, default="standardized"
    )
    parser.add_argument("--expected-snps", type=int, default=16815)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--checkpoint-policy",
        choices=("keep", "delete_after_eval"),
        default="delete_after_eval",
    )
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
    return parser


def choose_device(name: str) -> torch.device:
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train(args: argparse.Namespace) -> Path:
    if args.task_manifest is None:
        args.task_manifest = DEFAULT_MANIFEST
    seed_all(int(args.seed))
    task = common.resolve_task_from_args(args)
    if not task.available:
        raise RuntimeError(f"Task {task.task_id} is unavailable")

    output_root = args.output_root or (
        ROOT / "outputs_local" / ("smoke" if args.smoke else "formal")
        / args.target_scale
    )
    output_dir = output_root / str(task.output_key) / f"seed{int(args.seed)}"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    context = {
        "status": "RUNNING",
        "model": MODEL_NAME,
        "task_id": int(task.task_id),
        "trait": str(task.trait),
        "scenario": str(task.scenario),
        "target_environment": task.target_environment,
        "fold": task.fold,
        "seed": int(args.seed),
        "target_scale": args.target_scale,
        "batch_size": int(args.batch_size),
        "smoke": bool(args.smoke),
        "output_dir": str(output_dir),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
    }
    atomic_json(output_dir / "RUN_CONTEXT.json", context)

    try:
        prepared = prepare_model_data(args, task)
        input_n_snps = int(prepared.dosage_standardized.shape[1])
        if input_n_snps != int(args.expected_snps):
            raise RuntimeError(
                f"Full-SNP contract failed: {input_n_snps} != {args.expected_snps}"
            )
        n_snps = input_n_snps
        environment_dim = int(prepared.environment_x["train"].shape[1])
        device = choose_device(args.device)
        amp_enabled = bool(args.amp and device.type == "cuda")
        epochs = int(args.smoke_epochs if args.smoke else args.max_epochs)
        patience = epochs if args.smoke else int(args.early_patience)

        loaders = make_loaders(
            prepared,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            seed=int(args.seed),
            shuffle_train=True,
            target_scale=args.target_scale,
        )

        setup = {
            **context,
            "n_snps": n_snps,
            "snp_policy": "all 16,815 canonical FIP dosage SNPs; no pruning",
            "environment_dim": environment_dim,
            "epochs": epochs,
            "early_patience": patience,
            "architecture_modified": False,
            "official_tokens": [config["num_snp_tokens"], config["num_env_tokens"]],
            "official_moe": [config["num_experts"], config["top_k"]],
            "data_preprocessing": prepared.preprocessing_summary,
        }
        print(json.dumps(json_safe(setup), indent=2), flush=True)
        atomic_json(output_dir / "RUN_CONTEXT.json", setup)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        model = GeneEnvAttentionModelWithMoE(
            num_snps=n_snps,
            num_env_vars=environment_dim,
            num_traits=1,
        ).to(device)
        parameter_count = int(sum(parameter.numel() for parameter in model.parameters()))
        trainable_count = int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        )
        print(
            f"PARAMETERS total={parameter_count:,} trainable={trainable_count:,}",
            flush=True,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
            betas=(0.9, 0.999),
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=float(config["lr_reduce_factor"]),
            patience=int(config["lr_reduce_patience"]),
            min_lr=float(config["min_lr"]),
        )

        checkpoint = output_dir / "best_validation_macro_pcc.pt"
        best_validation = -math.inf
        best_epoch = 0
        no_improvement = 0
        history = []
        started = time.perf_counter()

        for epoch in range(1, epochs + 1):
            train_statistics, _, _ = run_epoch(
                model,
                loaders["train"],
                device,
                prepared,
                target_scale=args.target_scale,
                optimizer=optimizer,
                train=True,
                amp_enabled=amp_enabled,
                min_group_size=int(args.min_group_size),
            )
            with torch.no_grad():
                validation_statistics, _, _ = run_epoch(
                    model,
                    loaders["validation"],
                    device,
                    prepared,
                    target_scale=args.target_scale,
                    train=False,
                    amp_enabled=amp_enabled,
                    min_group_size=int(args.min_group_size),
                )

            validation_score = float(validation_statistics["macro_pcc"])
            score_defined = math.isfinite(validation_score)
            if score_defined:
                scheduler.step(validation_score)
            improved = (
                score_defined
                and validation_score
                > best_validation + float(config["early_min_delta"])
            )
            if improved:
                best_validation = validation_score
                best_epoch = epoch
                no_improvement = 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "validation_macro_pcc": validation_score,
                        "n_snps": n_snps,
                        "target_scale": args.target_scale,
                    },
                    checkpoint,
                )
            else:
                no_improvement += 1

            row = {
                "epoch": epoch,
                **{f"train_{key}": value for key, value in train_statistics.items()},
                **{
                    f"validation_{key}": value
                    for key, value in validation_statistics.items()
                },
                "lr": optimizer.param_groups[0]["lr"],
                "improved": improved,
                "cuda_peak_allocated_gb": (
                    float(torch.cuda.max_memory_allocated(device) / 1024**3)
                    if device.type == "cuda"
                    else None
                ),
            }
            history.append(row)
            print(json.dumps(json_safe(row)), flush=True)
            if no_improvement >= patience:
                print(f"EARLY_STOP epoch={epoch}", flush=True)
                break

        if not checkpoint.is_file():
            raise RuntimeError("No finite validation MacroPCC checkpoint was saved")

        payload = torch.load(checkpoint, map_location=device, weights_only=True)
        model.load_state_dict(payload["model_state_dict"])
        evaluation_loaders = make_loaders(
            prepared,
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            seed=int(args.seed),
            shuffle_train=False,
            target_scale=args.target_scale,
        )

        split_metrics = {}
        for split in ("train", "validation", "test"):
            with torch.no_grad():
                statistics, observed_raw, predicted_raw = run_epoch(
                    model,
                    evaluation_loaders[split],
                    device,
                    prepared,
                    target_scale=args.target_scale,
                    train=False,
                    amp_enabled=amp_enabled,
                    min_group_size=int(args.min_group_size),
                )
            split_metrics[split] = statistics
            make_prediction_frame(
                prepared.frames[split], observed_raw, predicted_raw, split
            ).to_csv(output_dir / f"predictions_{split}.csv", index=False)

        pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        checkpoint_size = checkpoint.stat().st_size
        checkpoint_retained = args.checkpoint_policy == "keep"
        if not checkpoint_retained:
            checkpoint.unlink()

        result = {
            "status": "COMPLETE",
            "model": MODEL_NAME,
            "architecture_modified": False,
            "training_protocol_modified": True,
            "upstream": "Zhoushuchang-lab/GE-Biformer main",
            "official_model_class": "GeneEnvAttentionModelWithMoE",
            "task_id": int(task.task_id),
            "trait": str(task.trait),
            "scenario": str(task.scenario),
            "target_environment": task.target_environment,
            "fold": task.fold,
            "output_key": str(task.output_key),
            "seed": int(args.seed),
            "input_n_snps": input_n_snps,
            "n_snps": n_snps,
            "snp_policy": "all 16,815 canonical FIP dosage SNPs; no pruning",
            "environment_dim": environment_dim,
            "parameter_count": parameter_count,
            "trainable_parameter_count": trainable_count,
            "batch_size": int(args.batch_size),
            "best_epoch": best_epoch,
            "best_validation_macro_pcc": best_validation,
            "checkpoint_selection": "validation MacroPCC maximum",
            "checkpoint_retained_local": checkpoint_retained,
            "checkpoint_size_bytes": checkpoint_size,
            "early_patience": patience,
            "target_scale": args.target_scale,
            "target_scale_contract": (
                "corrected: Dataset returns fold-local standardized phenotype"
                if args.target_scale == "standardized"
                else "exact QC2400 rev3 compatibility: raw phenotype was treated as standardized"
            ),
            "training_objective": (
                "1.5*(1-MacroPCC) + 0.5*MSE_on_model_target_scale + "
                "0.01*MoE_aux + official clustering regularization"
            ),
            "loss_contract": {
                "macro_pcc_loss_weight": 1.5,
                "mse_weight": 0.5,
                "moe_aux_coefficient": float(config["aux_loss_coef"]),
                "clustering_entropy_weight": float(
                    config["clustering_entropy_weight"]
                ),
                "clustering_diversity_weight": float(
                    config["clustering_diversity_weight"]
                ),
            },
            "fip_priors_used": False,
            "D_H_branches_used": False,
            "official_config": config,
            "split_metrics": split_metrics,
            "elapsed_seconds": time.perf_counter() - started,
            "cuda_peak_allocated_gb": (
                float(torch.cuda.max_memory_allocated(device) / 1024**3)
                if device.type == "cuda"
                else None
            ),
            "cuda_peak_reserved_gb": (
                float(torch.cuda.max_memory_reserved(device) / 1024**3)
                if device.type == "cuda"
                else None
            ),
            "smoke": bool(args.smoke),
        }
        atomic_json(output_dir / "run_metrics.json", result)
        (output_dir / "COMPLETE").write_text("COMPLETE\n", encoding="utf-8")
        print(json.dumps(json_safe(result), indent=2), flush=True)
        return output_dir
    except Exception as error:
        atomic_json(
            output_dir / "FAILED.json",
            {
                **context,
                "status": "FAILED",
                "exception_type": type(error).__name__,
                "exception": str(error),
                "traceback": traceback.format_exc(),
            },
        )
        raise


def main() -> None:
    args = build_parser().parse_args()
    output = train(args)
    print(f"RUN_COMPLETE={output}", flush=True)


if __name__ == "__main__":
    main()

