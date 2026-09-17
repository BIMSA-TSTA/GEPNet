#!/usr/bin/env python3
"""Shared, leakage-audited attribution utilities for G2F FT and FIP HGR.

The production second-order quantity is the off-diagonal Integrated Hessian
of Janizek et al. (2021).  For a SNP ``i`` and an environment direction
``d_e = v_e-v_ref`` it is evaluated on the joint genotype/environment path as

    dx_i * integral_0^1 q(-log(q)) *
        d/dx_i <grad_v f(x0+q*dx, v_ref+q*d_e), d_e> dq.

The one-dimensional form is exactly the paper's double ``alpha*beta``
integral after the change of variable ``q=alpha*beta``.  It is not the
unweighted single path integral used by the first draft of this package.

The trained model may use the non-differentiable hard dominance code.  For
attribution only, the same checkpoint is reconstructed with the triangular
dominance continuation.  Hard and triangular encodings agree at observed
0/1/2 dosage endpoints; a mandatory prediction-fidelity check verifies that
the reconstructed attribution model agrees with the trained model there.
Mean-imputed missing SNP cells are tracked explicitly: their per-sample
baseline equals their model input, so their IG/IH contribution is zero, and
their D/H code remains the trained hard code throughout the path.
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

from environment_contract import feature_contract, validate_environment_contract

SEED = 3407
SANITY_SEED = 3408
DEFAULT_FIG5_ROOT = Path("/home/dcyang/g+e/fig5_interpretability_seed3407_revised")


def fig5_root() -> Path:
    return Path(os.environ.get("FIG5_ROOT", str(DEFAULT_FIG5_ROOT))).resolve()


def results_dir(task: str, root: Path | None = None) -> Path:
    if task not in ("g2f_ft", "fip_hgr"):
        raise ValueError(f"unknown task {task!r}")
    return (root or fig5_root()) / "results" / task


def data_dir(task: str, root: Path | None = None) -> Path:
    if task not in ("g2f_ft", "fip_hgr"):
        raise ValueError(f"unknown task {task!r}")
    leaf = "g2f_ft_full" if task == "g2f_ft" else "fip_hgr_full"
    return (root or fig5_root()) / "data" / leaf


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
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def set_seed(seed: int = SEED) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def choose_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("production attribution requires a CUDA GPU")
    return torch.device("cuda")


def _load_vendor_module(root: Path, name: str, rel_path: str) -> Any:
    path = root / rel_path
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _namespace_from_dict(data: dict[str, Any]) -> Namespace:
    return Namespace(**{
        key: value for key, value in data.items()
        if not isinstance(value, (dict, list))
    })


def _clean_std(std: np.ndarray) -> np.ndarray:
    std = np.asarray(std, dtype=np.float32).copy()
    std[~np.isfinite(std)] = 1.0
    std[std <= 0] = 1.0
    return std


def snp_info_path(assembly: dict[str, Any]) -> Path:
    value = assembly.get("snp_info_csv") or assembly.get("snp_index_csv")
    if not value:
        raise KeyError("assembly lacks snp_info_csv/snp_index_csv")
    return Path(value)


def _checkpoint_path(assembly: dict[str, Any], res: Path) -> Path:
    path = Path(assembly.get("checkpoint", res / "model_best_macro_pcc.pt"))
    if not path.is_file():
        fallback = res / "model_best_macro_pcc.pt"
        if fallback.is_file():
            path = fallback
    return path


def load_g2f_model(
    root: Path | None = None,
    res_dir: Path | None = None,
    *,
    smooth_dominance: bool = True,
) -> dict[str, Any]:
    root = (root or fig5_root()).resolve()
    res = (res_dir or results_dir("g2f_ft", root)).resolve()
    assembly = read_json(res / "assembly.json")
    device = choose_device()
    trainer = _load_vendor_module(
        root, "fig5_g2f_trainer", "vendor/g2f_trainer/train_v15_latest_external_weights.py"
    )
    args = _namespace_from_dict(assembly["args"])
    for name, default in (
        ("no_snp_standardize", False), ("use_film", False),
        ("film_gamma_scale", 0.10), ("film_beta_scale", 0.10),
        ("disable_dominance", False), ("disable_heterozygosity", False),
        ("resolved_dominance_mode", "hard"),
    ):
        if not hasattr(args, name):
            setattr(args, name, default)
    trained_mode = str(getattr(args, "resolved_dominance_mode", "hard"))
    if smooth_dominance and trained_mode == "hard":
        args.resolved_dominance_mode = "triangular"

    base = trainer.load_patched_v15_base(args)
    n_snps = int(assembly["n_snps"])
    starts, ends, chrom_ids, block_info = base.build_chromosome_blocks(
        snp_info_path(assembly), n_snps, int(assembly["block_size"])
    )
    g_weight = np.load(assembly["g_weight_npy"]).astype(np.float32)
    gxe_weight = np.load(assembly["gxe_weight_npy"]).astype(np.float32)
    snp_mean = np.load(assembly["snp_mean_npy"]).astype(np.float32)
    snp_std = _clean_std(np.load(assembly["snp_std_npy"]))
    env_data = np.load(assembly["env_features_npz"], allow_pickle=False)
    env_vecs = np.asarray(env_data["vectors"], dtype=np.float32)
    env_ids = [str(x) for x in env_data["env_ids"].tolist()]
    feature_names = [str(x) for x in env_data["feature_names"].tolist()]
    env_contract = validate_environment_contract(
        "g2f_ft", env_vecs, env_ids, feature_names,
    )
    model = base.instantiate_model(
        args, n_snps=n_snps, env_dim=int(env_vecs.shape[1]),
        g_weight=g_weight, gxe_weight=gxe_weight,
        block_starts=starts, block_ends=ends, block_chrom_ids=chrom_ids,
        n_chromosomes=int(block_info["n_chromosomes"]),
        snp_mean=snp_mean, snp_std=snp_std, device=device,
    )
    checkpoint = torch.load(_checkpoint_path(assembly, res), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    return {
        "task": "g2f_ft", "model": model, "assembly": assembly,
        "snp_mean": snp_mean, "snp_std": snp_std,
        "env_vecs": env_vecs, "env_ids": env_ids,
        "env_feature_names": feature_names, "env_contract": env_contract,
        "hss_env_feature_indices": np.asarray(feature_contract("g2f_ft")["hss_feature_indices"], dtype=np.int64),
        "device": device,
        "trained_dominance_mode": trained_mode,
        "attribution_dominance_mode": str(args.resolved_dominance_mode),
        "smooth_dominance": bool(smooth_dominance),
    }


def load_fip_model(
    root: Path | None = None,
    res_dir: Path | None = None,
    *,
    smooth_dominance: bool = True,
) -> dict[str, Any]:
    root = (root or fig5_root()).resolve()
    res = (res_dir or results_dir("fip_hgr", root)).resolve()
    assembly = read_json(res / "assembly.json")
    device = choose_device()
    vendor_dir = root / "vendor"
    if str(vendor_dir) not in sys.path:
        sys.path.insert(0, str(vendor_dir))
    import fip_component_adapter as adapter

    n_snps = int(assembly["n_snps"])
    snp_index = pd_read_csv(snp_info_path(assembly))
    starts, ends, chrom_ids, block_info = adapter.build_chromosome_blocks(
        snp_index, n_snps, int(assembly["block_size"])
    )
    namespace = adapter.model_namespace(
        block_size=int(assembly["block_size"]),
        d_model=int(assembly.get("d_model", 64)),
        n_heads=int(assembly.get("n_heads", 4)),
        n_layers=int(assembly.get("n_layers", 2)),
        dropout=float(assembly.get("dropout", 0.15)),
    )
    trained_mode = str(getattr(namespace, "resolved_dominance_mode", "hard"))
    if smooth_dominance and trained_mode == "hard":
        namespace.resolved_dominance_mode = "triangular"
    snp_mean = np.load(assembly["snp_mean_npy"]).astype(np.float32)
    snp_std = _clean_std(np.load(assembly["snp_std_npy"]))
    env_data = np.load(assembly["env_features_npz"], allow_pickle=False)
    env_vecs = np.asarray(env_data["vectors"], dtype=np.float32)
    env_ids = [str(x) for x in env_data["env_ids"].tolist()]
    feature_names = [str(x) for x in env_data["feature_names"].tolist()]
    env_contract = validate_environment_contract(
        "fip_hgr", env_vecs, env_ids, feature_names,
    )
    model, _ = adapter.instantiate_wheat_component(
        namespace, n_snps, int(env_vecs.shape[1]), starts, ends, chrom_ids,
        int(block_info["n_chromosomes"]), snp_mean, snp_std, device,
        np.load(assembly["g_weight_npy"]).astype(np.float32),
        np.load(assembly["gxe_weight_npy"]).astype(np.float32), "baseline",
    )
    checkpoint = torch.load(_checkpoint_path(assembly, res), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    return {
        "task": "fip_hgr", "model": model, "assembly": assembly,
        "snp_mean": snp_mean, "snp_std": snp_std,
        "env_vecs": env_vecs, "env_ids": env_ids,
        "env_feature_names": feature_names, "env_contract": env_contract,
        "hss_env_feature_indices": np.asarray(feature_contract("fip_hgr")["hss_feature_indices"], dtype=np.int64),
        "device": device,
        "trained_dominance_mode": trained_mode,
        "attribution_dominance_mode": str(namespace.resolved_dominance_mode),
        "smooth_dominance": bool(smooth_dominance),
    }


def load_model(
    task: str, root: Path | None = None, res_dir: Path | None = None,
    *, smooth_dominance: bool = True,
) -> dict[str, Any]:
    if task == "g2f_ft":
        return load_g2f_model(root, res_dir, smooth_dominance=smooth_dominance)
    if task == "fip_hgr":
        return load_fip_model(root, res_dir, smooth_dominance=smooth_dominance)
    raise ValueError(f"unknown task {task!r}")


def pd_read_csv(path: Path) -> Any:
    import pandas as pd
    return pd.read_csv(path, low_memory=False)


def load_samples_frame(
    task: str, root: Path | None = None, res_dir: Path | None = None,
) -> Any:
    root = root or fig5_root()
    path = (res_dir or results_dir(task, root)) / "samples.csv"
    if not path.is_file():
        path = data_dir(task, root) / "samples.csv"
    frame = pd_read_csv(path)
    required = {"cluster_id", "env_index"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{path} lacks required columns: {sorted(missing)}")
    return frame


def load_g2f_memmap(assembly: dict[str, Any]) -> np.memmap:
    return np.memmap(
        assembly["full_memmap"], dtype=np.float32, mode="r",
        shape=tuple(assembly["memmap_shape"]),
    )


def _standardize_row(
    raw: np.ndarray, mean: np.ndarray, std: np.ndarray, median: np.ndarray | None,
) -> np.ndarray:
    x = np.asarray(raw, dtype=np.float32).copy()
    bad = ~np.isfinite(x)
    if bad.any():
        x[bad] = median[bad] if median is not None else 0.0
    x = (x - mean) / std
    x[~np.isfinite(x)] = 0.0
    return x.astype(np.float32)


def iter_sample_batches(
    task: str, root: Path | None = None,
    sample_indices: np.ndarray | None = None, batch_size: int = 8,
    res_dir: Path | None = None, ctx: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield standardized SNP/environment batches using integer env_index.

    ``env_index`` is deliberately never mapped through environment names.  The
    original package wrote numeric indices but later treated them as labels,
    causing every IG/IH run to fail at this point.
    """
    root = (root or fig5_root()).resolve()
    ctx = ctx or load_model(task, root, res_dir)
    frame = load_samples_frame(task, root, res_dir)
    if sample_indices is None:
        sample_indices = np.arange(len(frame), dtype=np.int64)
    sample_indices = np.asarray(sample_indices, dtype=np.int64)
    if np.any(sample_indices < 0) or np.any(sample_indices >= len(frame)):
        raise IndexError("sample index outside samples.csv")
    env_vecs = torch.as_tensor(ctx["env_vecs"], device=ctx["device"])
    assembly = ctx["assembly"]
    if task == "g2f_ft":
        matrix = load_g2f_memmap(assembly)
        median = np.load(assembly["snp_median_npy"]).astype(np.float32)
        missing_matrix = None
        row_col = "snp_row_index"
    else:
        matrix = np.load(assembly["dosage_standardized_npz"])["dosage"]
        missing_path = assembly.get("dosage_missing_mask_npz")
        if not missing_path or not Path(missing_path).is_file():
            raise FileNotFoundError(
                "FIP assembly lacks dosage_missing_mask_npz; rerun prepare and train "
                "with the missing-aware revision"
            )
        missing_matrix = np.load(missing_path, allow_pickle=False)["missing_mask"]
        if missing_matrix.shape != matrix.shape:
            raise ValueError("FIP missing mask shape does not match standardized dosage")
        median = None
        row_col = "material_row"

    for start in range(0, len(sample_indices), int(batch_size)):
        idx = sample_indices[start:start + int(batch_size)]
        rows = frame.iloc[idx]
        row_indices = rows[row_col].to_numpy(dtype=np.int64)
        if task == "g2f_ft":
            raw_batch = np.asarray(matrix[row_indices, :], dtype=np.float32)
            missing_batch = ~np.isfinite(raw_batch)
            x_batch = np.stack([
                _standardize_row(raw_batch[i, :], ctx["snp_mean"], ctx["snp_std"], median)
                for i in range(len(raw_batch))
            ])
        else:
            x_batch = np.asarray(matrix[row_indices], dtype=np.float32)
            missing_batch = np.asarray(missing_matrix[row_indices], dtype=np.bool_)
        env_idx = rows["env_index"].to_numpy(dtype=np.int64)
        if np.any(env_idx < 0) or np.any(env_idx >= len(ctx["env_ids"])):
            raise ValueError("samples.csv contains invalid env_index")
        yield {
            "x_std": torch.as_tensor(x_batch, device=ctx["device"]),
            "env": env_vecs[env_idx], "env_indices": env_idx,
            "sample_idx": idx, "cluster_ids": rows["cluster_id"].astype(str).to_numpy(),
            "missing_mask": (
                None if missing_batch is None
                else torch.as_tensor(missing_batch, dtype=torch.bool, device=ctx["device"])
            ),
        }


def representative_genotype_indices(frame: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return one deterministic record per unique genotype cluster."""
    row_col = "snp_row_index" if "snp_row_index" in frame.columns else "material_row"
    row_counts = frame.groupby("cluster_id", sort=False)[row_col].nunique(dropna=False)
    bad = row_counts[row_counts != 1]
    if len(bad):
        raise ValueError(f"{len(bad)} cluster_id values map to multiple genotype rows")
    representatives = frame.reset_index().groupby("cluster_id", sort=False)["index"].first()
    return representatives.to_numpy(dtype=np.int64), representatives.index.astype(str).to_numpy()


def disjoint_genotype_split(
    frame: Any, task: str, primary_n: int = 2000,
    seed: int = SEED,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select non-overlapping unique-genotype main and replication samples."""
    rep_idx, cluster_ids = representative_genotype_indices(frame)
    rng = np.random.default_rng(int(seed))
    order = rng.permutation(len(rep_idx))
    if task == "g2f_ft":
        n_main = min(int(primary_n), max(len(rep_idx) - 1, 1))
    else:
        n_main = min(max(int(round(0.80 * len(rep_idx))), 1), max(len(rep_idx) - 1, 1))
    main_order, repl_order = order[:n_main], order[n_main:]
    if not len(repl_order):
        raise ValueError("at least two unique genotype clusters are required")
    return (
        np.sort(rep_idx[main_order]), np.sort(rep_idx[repl_order]),
        cluster_ids[main_order], cluster_ids[repl_order],
    )


def env_reference_vector(
    task: str, root: Path | None = None, res_dir: Path | None = None,
) -> np.ndarray:
    root = root or fig5_root()
    assembly = read_json((res_dir or results_dir(task, root)) / "assembly.json")
    return np.asarray(assembly["env_ref"], dtype=np.float32)


def baseline_standardized(
    snp_mean: np.ndarray, snp_std: np.ndarray, baseline_raw: float = 0.0,
) -> np.ndarray:
    std = np.maximum(np.asarray(snp_std, dtype=np.float64), 1e-6)
    return ((float(baseline_raw) - np.asarray(snp_mean, dtype=np.float64)) / std).astype(np.float32)


def gauss_legendre(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(int(n_points))
    return ((nodes + 1.0) / 2.0).astype(np.float32), (weights / 2.0).astype(np.float32)


def higher_order_sdpa_context() -> Any:
    """Force math SDPA only while a higher-order derivative graph is active.

    CUDA's flash and memory-efficient SDPA kernels accelerate training and IG,
    but the PyTorch 2.5 memory-efficient backward has no double backward. IH
    differentiates an environment gradient with respect to a SNP, so it must
    use the math implementation. The context restores normal backend dispatch
    immediately afterwards.
    """
    if not torch.cuda.is_available():
        return nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except (ImportError, AttributeError):
        # Compatibility with older PyTorch releases that predate
        # torch.nn.attention.sdpa_kernel.
        return torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=True,
            enable_mem_efficient=False,
        )
    return sdpa_kernel(SDPBackend.MATH)


def _missing_aware_baseline(
    x_std: torch.Tensor, snp_mean: np.ndarray, snp_std: np.ndarray,
    baseline_raw: float, missing_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Build a batch baseline without attributing mean imputation.

    Observed SNPs use the locked raw-dosage-zero baseline. Missing SNP cells
    use their own imputed model input as baseline, making their path length and
    therefore their first- and second-order attribution exactly zero.
    """
    global_baseline = torch.as_tensor(
        baseline_standardized(snp_mean, snp_std, baseline_raw),
        device=x_std.device,
    ).expand(x_std.shape[0], -1)
    if missing_mask is None:
        return global_baseline
    if missing_mask.shape != x_std.shape:
        raise ValueError("missing mask shape does not match standardized genotype batch")
    return torch.where(missing_mask, x_std.detach(), global_baseline)


def _set_attribution_missing_mask(
    model: torch.nn.Module, missing_mask: torch.Tensor | None,
) -> None:
    setter = getattr(model, "set_attribution_missing_mask", None)
    if setter is None:
        if missing_mask is not None and bool(torch.any(missing_mask).item()):
            raise TypeError("model does not implement missing-aware D/H attribution")
        return
    setter(missing_mask)


def _clear_attribution_missing_mask(model: torch.nn.Module) -> None:
    clearer = getattr(model, "clear_attribution_missing_mask", None)
    if clearer is not None:
        clearer()


def ig_attribution_scores(
    model: torch.nn.Module, x_std: torch.Tensor, env_x: torch.Tensor,
    snp_mean: np.ndarray, snp_std: np.ndarray,
    select_idx: np.ndarray | None = None, steps: int = 50,
    baseline_raw: float = 0.0, missing_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sample Integrated Gradients along the full genotype path."""
    model.eval()
    batch, n_snps = x_std.shape
    base = _missing_aware_baseline(
        x_std, snp_mean, snp_std, baseline_raw, missing_mask
    )
    delta = x_std.detach() - base
    ones = torch.ones(batch, device=x_std.device)
    _set_attribution_missing_mask(model, missing_mask)
    try:
        if select_idx is None:
            acc = torch.zeros(batch, n_snps, device=x_std.device)
            for step in range(int(steps)):
                q = (step + 0.5) / float(steps)
                x_q = (base + q * delta).detach().requires_grad_(True)
                pred, _ = model(x_q, env_x)
                acc += torch.autograd.grad(pred, x_q, grad_outputs=ones)[0]
            return delta * acc / float(steps)

        sel_np = np.asarray(select_idx, dtype=np.int64)
        sel = torch.as_tensor(sel_np, device=x_std.device)
        acc = torch.zeros(batch, len(sel_np), device=x_std.device)
        for step in range(int(steps)):
            q = (step + 0.5) / float(steps)
            full_path = (base + q * delta).detach()
            selected = full_path[:, sel].clone().requires_grad_(True)
            x_q = full_path.clone()
            x_q[:, sel] = selected
            pred, _ = model(x_q, env_x)
            acc += torch.autograd.grad(pred, selected, grad_outputs=ones)[0]
        return delta[:, sel] * acc / float(steps)
    finally:
        _clear_attribution_missing_mask(model)


def integrated_hessians_snp_environment(
    model: torch.nn.Module, x_std: torch.Tensor, select_idx: np.ndarray,
    env_vec_e: np.ndarray, env_ref: np.ndarray,
    snp_mean: np.ndarray, snp_std: np.ndarray,
    n_quad: int = 25, baseline_raw: float = 0.0,
    missing_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """True off-diagonal Integrated Hessian for SNP x environment.

    For a bilinear ``f=x'Qv`` this returns ``dx_i*(Q d_e)_i/4``, matching
    the paper's ``alpha*beta`` double integral exactly.
    """
    model.eval()
    batch = x_std.shape[0]
    sel_np = np.asarray(select_idx, dtype=np.int64)
    sel = torch.as_tensor(sel_np, device=x_std.device)
    base = _missing_aware_baseline(
        x_std, snp_mean, snp_std, baseline_raw, missing_mask
    )
    delta_x = x_std.detach() - base
    ref = torch.as_tensor(np.asarray(env_ref, dtype=np.float32), device=x_std.device)
    delta_env = torch.as_tensor(
        np.asarray(env_vec_e, dtype=np.float32) - np.asarray(env_ref, dtype=np.float32),
        device=x_std.device,
    )
    nodes, weights = gauss_legendre(n_quad)
    ones = torch.ones(batch, device=x_std.device)
    acc = torch.zeros(batch, len(sel_np), device=x_std.device)
    _set_attribution_missing_mask(model, missing_mask)
    try:
        # Only this second-order block uses math SDPA. Training, prediction and
        # first-order IG retain PyTorch's normal optimized CUDA dispatch.
        with higher_order_sdpa_context():
            for q_value, gl_weight in zip(nodes, weights):
                q = float(q_value)
                # Product of two Uniform(0,1) variables has density -log(q).
                ih_weight = float(gl_weight) * q * (-np.log(q))
                full_path = (base + q * delta_x).detach()
                selected = full_path[:, sel].clone().requires_grad_(True)
                x_q = full_path.clone()
                x_q[:, sel] = selected
                env_q = (ref + q * delta_env).expand(batch, -1).clone().requires_grad_(True)
                pred, _ = model(x_q, env_q)
                grad_env = torch.autograd.grad(
                    pred, env_q, grad_outputs=ones, create_graph=True
                )[0]
                directional = (grad_env * delta_env.unsqueeze(0)).sum(dim=1)
                mixed = torch.autograd.grad(
                    directional, selected, grad_outputs=ones
                )[0]
                acc += ih_weight * mixed
            return delta_x[:, sel] * acc
    finally:
        _clear_attribution_missing_mask(model)


# Backward-compatible name, now implementing the correct formula.
ih_path_integral = integrated_hessians_snp_environment


def compute_ih_matrix(
    task: str, select_idx: np.ndarray,
    sample_indices: np.ndarray | None = None, output_label: str = "main",
    subset_n: int | None = None, subset_seed: int = SEED,
    n_quad: int = 25, method: str = "integrated_hessians",
    batch_size: int = 32, root: Path | None = None,
    env_subset: list[int] | None = None, res_dir: Path | None = None,
    save_samples: bool = True,
) -> dict[str, Any]:
    """Compute signed/absolute IH for explicit unique-genotype samples."""
    if method not in ("integrated_hessians", "path_integral"):
        raise ValueError("only the paper-defined integrated_hessians method is supported")
    root = (root or fig5_root()).resolve()
    out = (res_dir or results_dir(task, root)).resolve()
    ctx = load_model(task, root, out, smooth_dominance=True)
    frame = load_samples_frame(task, root, out)
    if sample_indices is None:
        reps, _ = representative_genotype_indices(frame)
        rng = np.random.default_rng(int(subset_seed))
        size = len(reps) if not subset_n else min(int(subset_n), len(reps))
        sample_indices = np.sort(rng.choice(reps, size=size, replace=False))
    chosen = np.asarray(sample_indices, dtype=np.int64)
    if chosen.ndim != 1 or not len(chosen):
        raise ValueError("IH sample_indices must be a non-empty one-dimensional array")
    if np.any(np.diff(chosen) <= 0):
        raise ValueError("IH sample_indices must be unique and strictly increasing")
    chosen_clusters = frame.iloc[chosen]["cluster_id"].astype(str).to_numpy()
    if len(set(chosen_clusters.tolist())) != len(chosen_clusters):
        raise ValueError("IH sample_indices must contain one record per genotype cluster")
    env_range = list(range(len(ctx["env_ids"]))) if env_subset is None else list(env_subset)
    ih_signed = np.zeros((len(chosen), len(select_idx), len(env_range)), dtype=np.float32)
    missing_cells_seen = 0
    env_ref = env_reference_vector(task, root, out)
    for batch in iter_sample_batches(
        task, root, chosen, batch_size=batch_size, res_dir=out, ctx=ctx
    ):
        positions = np.searchsorted(chosen, batch["sample_idx"])
        if batch["missing_mask"] is not None:
            missing_cells_seen += int(batch["missing_mask"].sum().item())
        for env_position, env_index in enumerate(env_range):
            values = integrated_hessians_snp_environment(
                ctx["model"], batch["x_std"], select_idx,
                ctx["env_vecs"][env_index], env_ref,
                ctx["snp_mean"], ctx["snp_std"], n_quad=n_quad,
                missing_mask=batch["missing_mask"],
            )
            ih_signed[positions, :, env_position] = values.detach().cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    ih_abs = np.abs(ih_signed)
    output_path: Path | None = None
    if save_samples:
        output_path = out / f"ih_samples_{output_label}.npz"
        np.savez(
            output_path, ih_signed=ih_signed, ih_abs=ih_abs,
            select_idx=np.asarray(select_idx, dtype=np.int64),
            env_indices=np.asarray(env_range, dtype=np.int64),
            sample_indices=chosen, cluster_ids=chosen_clusters.astype("U"),
            subset_seed=int(subset_seed), formula="q*(-log(q))",
            n_missing_genotype_cells=int(missing_cells_seen),
        )
    return {
        "ih_signed": ih_signed, "ih_abs": ih_abs,
        "ih_mean_signed": ih_signed.mean(axis=0),
        "ih_mean_abs": ih_abs.mean(axis=0),
        "env_indices": env_range, "samples": chosen,
        "cluster_ids": chosen_clusters, "path": output_path,
        "n_missing_genotype_cells": int(missing_cells_seen),
    }


def verify_attribution_surrogate_fidelity(
    task: str, root: Path | None = None, res_dir: Path | None = None,
    sample_indices: np.ndarray | None = None, n_samples: int = 128,
    tolerance: float = 1e-5,
) -> dict[str, Any]:
    """Require hard-model and smooth-path-model endpoint predictions to agree."""
    root = (root or fig5_root()).resolve()
    out = (res_dir or results_dir(task, root)).resolve()
    smooth = load_model(task, root, out, smooth_dominance=True)
    hard = load_model(task, root, out, smooth_dominance=False)
    frame = load_samples_frame(task, root, out)
    if sample_indices is None:
        reps, _ = representative_genotype_indices(frame)
        rng = np.random.default_rng(SEED)
        sample_indices = np.sort(rng.choice(reps, size=min(int(n_samples), len(reps)), replace=False))
    max_abs = 0.0
    sum_sq = 0.0
    count = 0
    missing_cells = 0
    with torch.no_grad():
        for batch in iter_sample_batches(
            task, root, np.asarray(sample_indices), batch_size=32, res_dir=out, ctx=smooth
        ):
            _set_attribution_missing_mask(smooth["model"], batch["missing_mask"])
            _set_attribution_missing_mask(hard["model"], batch["missing_mask"])
            if batch["missing_mask"] is not None:
                missing_cells += int(batch["missing_mask"].sum().item())
            try:
                pred_smooth, _ = smooth["model"](batch["x_std"], batch["env"])
                pred_hard, _ = hard["model"](batch["x_std"], batch["env"])
            finally:
                _clear_attribution_missing_mask(smooth["model"])
                _clear_attribution_missing_mask(hard["model"])
            delta = (pred_smooth - pred_hard).detach().cpu().numpy().astype(float)
            max_abs = max(max_abs, float(np.max(np.abs(delta))))
            sum_sq += float(np.sum(delta ** 2))
            count += int(delta.size)
    audit = {
        "task": task, "n_endpoint_predictions": count,
        "n_missing_genotype_cells": int(missing_cells),
        "trained_dominance_mode": hard["trained_dominance_mode"],
        "attribution_dominance_mode": smooth["attribution_dominance_mode"],
        "max_abs_prediction_difference": max_abs,
        "rmse_prediction_difference": float(np.sqrt(sum_sq / max(count, 1))),
        "tolerance": float(tolerance), "pass": bool(max_abs <= tolerance),
        "triangular_endpoint_snap_tolerance_raw_dosage": 1.0e-4,
        "endpoint_snap_gradient": "straight-through; interior path values unchanged",
        "missing_genotype_policy": "input-equals-baseline and trained hard D/H code",
        "interpretation": "triangular continuation is used only between observed dosage endpoints; imputed cells are fixed",
    }
    write_json(out / "attribution_surrogate_fidelity.json", audit)
    if max_abs > tolerance:
        raise RuntimeError(
            f"attribution surrogate endpoint mismatch {max_abs:.3g} > {tolerance:.3g}"
        )
    return audit


def top100_to_csv(
    task: str, mean_abs_ig: np.ndarray, mean_ig: np.ndarray,
    sd_ig: np.ndarray, root: Path | None = None,
    res_dir: Path | None = None,
) -> Any:
    import pandas as pd
    root = (root or fig5_root()).resolve()
    ctx = load_model(task, root, res_dir)
    n_snps = int(ctx["assembly"]["n_snps"])
    if len(mean_abs_ig) != n_snps:
        raise ValueError(f"IG score length {len(mean_abs_ig)} != n_snps {n_snps}")
    info = pd_read_csv(snp_info_path(ctx["assembly"]))
    if len(info) != n_snps:
        raise ValueError("SNP metadata row count does not equal n_snps")
    id_col = next((c for c in ("snp_id", "SNP_ID", "marker_id", "variant_id", "ID") if c in info), None)
    chr_col = next((c for c in ("chrom", "chr", "chromosome", "CHR") if c in info), None)
    pos_col = next((c for c in ("pos", "position", "bp", "POS") if c in info), None)
    rows = []
    for rank, snp_index in enumerate(np.argsort(-mean_abs_ig, kind="stable")[:100], 1):
        item = info.iloc[int(snp_index)]
        rows.append({
            "snp_index": int(snp_index),
            "snp_id": str(item[id_col]) if id_col else f"snp_{snp_index}",
            "chrom": str(item[chr_col]) if chr_col else "",
            "pos": int(item[pos_col]) if pos_col else -1,
            "mean_abs_ig": float(mean_abs_ig[snp_index]),
            "mean_ig": float(mean_ig[snp_index]),
            "sd": float(sd_ig[snp_index]), "rank": rank,
        })
    table = pd.DataFrame(rows)
    table.to_csv((res_dir or results_dir(task, root)) / "top100_IG.csv", index=False)
    return table
