#!/usr/bin/env python3
"""Run GBLUP, Jarquín reaction-norm, and EnvGen genotype-mean baselines on GABI wheat.

Uses the exact kernel implementations and validation-selection protocol from
reviewer11_multiset/kernel_models.py:
  - GBLUP:         lambda in {0.1, 1.0, 10.0, 100.0}
  - Reaction norm: (lambda, rho) in {(1, 0.25), (1, 1), (1, 4), (10, 1)}
  - Genotype mean: train-material mean (EnvGen / ENV tasks only)

Reads frozen splits and environment covariates directly from
~/g+e/fig2_fig3_gabi_v21_temporal_seed3407 (covering both gabi_temporal_tasks.csv
and gabi_fig23_tasks.csv across T, S, and ST under EnvGen and G&EGen).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kernel_models import (
    GBLUP_LAMBDAS,
    REACTION_NORM_PAIRS,
    fit_gblup_candidates,
    genomic_kernels,
    predict_reaction_norm,
    reaction_norm_design,
    select_on_validation,
    solve_reaction_norm,
)


ENV_METHODS = ("genotype_mean", "GBLUP", "reaction_norm")
G_AND_E_METHODS = ("GBLUP", "reaction_norm")


class GabiDosageSource:
    """Adapter compatible with kernel_models.genomic_kernels."""

    def __init__(self, matrix: np.ndarray, ids: list[str], source_desc: str):
        self.arrays = [np.asarray(matrix, dtype=np.float32)]
        self.mapping = {str(mid): (0, idx) for idx, mid in enumerate(ids)}
        self.description = source_desc


def _load_runtime_common(gabi_root: Path):
    mod_path = SCRIPT_DIR / "src" / "gabi_runtime_common.py"
    if not mod_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("gabi_runtime_common", mod_path)
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["gabi_runtime_common"] = mod
    spec.loader.exec_module(mod)
    return mod


def _first_present(cols: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {c.lower(): c for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def _resolve_file(rel_or_abs: str, *roots: Path) -> Path:
    p = Path(str(rel_or_abs)).expanduser()
    if p.is_file():
        return p.resolve()
    for r in roots:
        cand = r / p
        if cand.is_file():
            return cand.resolve()
        cand_base = r / p.name
        if cand_base.is_file():
            return cand_base.resolve()
    raise FileNotFoundError(f"Could not resolve path {rel_or_abs!r} under {[str(r) for r in roots]}")


def _load_gabi_dosage(
    genotype_path: Path,
    sample_frames: list[pd.DataFrame],
    mat_col: str,
) -> tuple[GabiDosageSource, dict[str, str]]:
    """Load gabi dosage matrix (.npy or .npz) and resolve material ID -> row index."""
    if genotype_path.suffix.lower() == ".npz":
        with np.load(genotype_path, allow_pickle=False) as arc:
            dkey = next((k for k in ("allele2_dosage", "dosage", "G") if k in arc), None)
            ikey = next((k for k in ("material_ids", "ids", "genotype_ids") if k in arc), None)
            if dkey and ikey:
                mat = np.asarray(arc[dkey], dtype=np.float32)
                ids = [str(x) for x in arc[ikey]]
                return GabiDosageSource(mat, ids, str(genotype_path)), {s: s for s in ids}

    mat = np.load(genotype_path, allow_pickle=False)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D dosage matrix at {genotype_path}, got shape {mat.shape}")
    n_rows = mat.shape[0]

    # Case 1: Explicit row index column inside split CSVs
    row_col_candidates = (
        "genotype_row", "material_row", "dosage_row", "geno_row",
        "genotype_index", "material_index", "dosage_index", "geno_idx", "row_in_dosage",
    )
    row_col = _first_present(list(sample_frames[0].columns), row_col_candidates)
    if row_col is not None:
        all_rows = pd.concat([df[[mat_col, row_col]] for df in sample_frames], ignore_index=True).drop_duplicates()
        id_to_idx: dict[str, int] = {}
        for _, r in all_rows.iterrows():
            id_to_idx[str(r[mat_col])] = int(r[row_col])
        ordered_ids = [f"__row_{i}" for i in range(n_rows)]
        for mid, idx in id_to_idx.items():
            if 0 <= idx < n_rows:
                ordered_ids[idx] = mid
        id_map = {mid: ordered_ids[idx] for mid, idx in id_to_idx.items()}
        return GabiDosageSource(mat, ordered_ids, f"{genotype_path} (via {row_col})"), id_map

    # Case 2: Sibling ID files in genotype_path.parent
    all_sample_ids = {str(x) for df in sample_frames for x in df[mat_col].astype(str).unique()}
    gdir = genotype_path.parent
    candidates = sorted(
        list(gdir.glob("*.csv")) + list(gdir.glob("*.tsv")) + list(gdir.glob("*.txt"))
        + list(gdir.glob("*.npy")) + list(gdir.glob("*.json"))
    )
    for cand in candidates:
        if cand.resolve() == genotype_path.resolve():
            continue
        ids_found: list[str] | None = None
        if cand.suffix.lower() in {".csv", ".tsv"}:
            sep = "\t" if cand.suffix.lower() == ".tsv" else ","
            df = pd.read_csv(cand, sep=sep, low_memory=False)
            if len(df) == n_rows:
                for col in df.columns:
                    vals = df[col].astype(str).tolist()
                    if len(set(vals) & all_sample_ids) >= min(10, len(all_sample_ids)):
                        ids_found = vals
                        break
        elif cand.suffix.lower() == ".npy":
            arr = np.load(cand, allow_pickle=False)
            if arr.ndim == 1 and len(arr) == n_rows:
                vals = [str(x) for x in arr]
                if len(set(vals) & all_sample_ids) >= min(10, len(all_sample_ids)):
                    ids_found = vals
        elif cand.suffix.lower() == ".txt":
            lines = [ln.strip().split()[0] for ln in cand.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if len(lines) == n_rows and len(set(lines) & all_sample_ids) >= min(10, len(all_sample_ids)):
                ids_found = lines
        elif cand.suffix.lower() == ".json":
            obj = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(obj, list) and len(obj) == n_rows:
                vals = [str(x) for x in obj]
                if len(set(vals) & all_sample_ids) >= min(10, len(all_sample_ids)):
                    ids_found = vals
            elif isinstance(obj, dict):
                for v in obj.values():
                    if isinstance(v, list) and len(v) == n_rows:
                        vals = [str(x) for x in v]
                        if len(set(vals) & all_sample_ids) >= min(10, len(all_sample_ids)):
                            ids_found = vals
                            break
        if ids_found is not None:
            print(f"[INFO] Loaded {len(ids_found)} genotype IDs from {cand}", flush=True)
            return GabiDosageSource(mat, ids_found, f"{genotype_path} + {cand.name}"), {s: s for s in ids_found}

    raise RuntimeError(
        f"Could not map sample IDs in column {mat_col!r} to rows of {genotype_path} (shape={mat.shape}). "
        f"Files in {gdir}: {[p.name for p in gdir.iterdir()]}"
    )


def _environment_matrix(frame: pd.DataFrame, env_col: str, env_table: pd.DataFrame, env_id_col: str, feat_cols: list[str], means=None, scales=None):
    lookup = env_table.set_index(env_table[env_id_col].astype(str))[feat_cols].apply(pd.to_numeric, errors="coerce")
    env_ids = frame[env_col].astype(str).tolist()
    missing_envs = sorted(set(env_ids) - set(lookup.index))
    if missing_envs:
        raise KeyError(f"Missing environments in environment table: {missing_envs}")
    raw = lookup.loc[env_ids].to_numpy(dtype=np.float64)
    if means is None:
        means = np.nanmean(raw, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    filled = np.where(np.isfinite(raw), raw, means[None, :])
    if scales is None:
        scales = np.std(filled, axis=0)
    scales = np.where(np.isfinite(scales) & (scales >= 1e-8), scales, 1.0)
    return (filled - means[None, :]) / scales[None, :], means, scales


def _finite_pcc(y: np.ndarray, pred: np.ndarray, minimum: int = 3) -> float:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    keep = np.isfinite(y) & np.isfinite(pred)
    y = y[keep]
    pred = pred[keep]
    if len(y) < minimum or np.std(y) <= 0 or np.std(pred) <= 0:
        return float("nan")
    return float(np.corrcoef(y, pred)[0, 1])


def _eval_metrics(frame: pd.DataFrame, env_col: str, target_col: str, pred: np.ndarray) -> dict[str, Any]:
    tmp = pd.DataFrame({
        "env": frame[env_col].astype(str).to_numpy(),
        "y": pd.to_numeric(frame[target_col], errors="coerce").to_numpy(float),
        "p": np.asarray(pred, dtype=float),
    })
    per_env = {}
    for env_id, grp in tmp.groupby("env", sort=True):
        val = _finite_pcc(grp["y"].to_numpy(), grp["p"].to_numpy(), minimum=3)
        if math.isfinite(val):
            per_env[env_id] = val
    macro = float(np.mean(list(per_env.values()))) if per_env else float("nan")
    pooled = _finite_pcc(tmp["y"].to_numpy(), tmp["p"].to_numpy(), minimum=2)
    return {
        "macro_pcc": macro,
        "pooled_pcc": pooled,
        "selection_score": macro if math.isfinite(macro) else pooled,
        "n_test_environments": len(per_env),
        "n_records": len(tmp),
    }


def _collect_tasks(gabi_root: Path, manifest_names: list[str]) -> pd.DataFrame:
    frames = []
    for name in manifest_names:
        mp = _resolve_file(name, gabi_root, gabi_root / "manifests")
        df = pd.read_csv(mp, low_memory=False)
        df["__source_manifest"] = mp.name
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    if "available" in all_df.columns:
        avail = all_df["available"].astype(str).str.lower().isin({"true", "1", "yes"})
        all_df = all_df.loc[avail].copy()
    dedup_key = "split_dir" if "split_dir" in all_df.columns else "model_task_key"
    all_df = all_df.drop_duplicates(subset=[dedup_key], keep="first").reset_index(drop=True)
    return all_df


def run_task(
    row: pd.Series,
    gabi_root: Path,
    runtime_common,
    out_dir: Path,
    dosage_cache: dict[Path, tuple[GabiDosageSource, dict[str, str]]],
) -> list[dict[str, Any]]:
    search_roots = (
        gabi_root,
        gabi_root.parent / "fig2_fig3_gabi_v15_temporal_seed3407",
        gabi_root.parent / "fig2_fig3_abc_exgepstylebase_7models_seed3407",
        SCRIPT_DIR,
    )
    train_p = _resolve_file(str(row["train_csv"]), *search_roots)
    val_p = _resolve_file(str(row["validation_csv"]), *search_roots)
    test_p = _resolve_file(str(row["test_csv"]), *search_roots)
    env_p = _resolve_file(str(row["environment_feature_file"]), *search_roots)
    geno_p = _resolve_file(str(row["genotype_matrix"]), *search_roots)

    train_df = pd.read_csv(train_p, low_memory=False)
    val_df = pd.read_csv(val_p, low_memory=False)
    test_df = pd.read_csv(test_p, low_memory=False)
    env_df = pd.read_csv(env_p, low_memory=False)

    mat_col = _first_present(list(train_df.columns), ("material_id", "material", "genotype_id", "cultivar_id", "cultivar", "line", "variety", "hybrid", "GENOTYPE", "genotype"))
    env_col = _first_present(list(train_df.columns), ("environment_id", "environment", "env_id", "env", "ENV", "yearsite_uid", "location_year"))
    env_id_col = _first_present(list(env_df.columns), ("environment_id", "env_id", "env"))
    req_target = str(row.get("target_column", "target_raw"))
    target_col = req_target if req_target in train_df.columns else _first_present(
        list(train_df.columns), ("target_raw", "phenotype", "target", "y")
    )
    if not all([mat_col, env_col, env_id_col, target_col]):
        raise KeyError(f"Could not identify required columns in {train_p}: {list(train_df.columns)}")

    if runtime_common is not None and hasattr(runtime_common, "choose_environment_features"):
        feat_cols = list(runtime_common.choose_environment_features(env_df))
    else:
        exclude = {env_id_col, "site", "location", "country", "harvest_year", "year", "latitude", "longitude", "season_days"}
        feat_cols = [c for c in env_df.columns if c not in exclude and pd.api.types.is_numeric_dtype(env_df[c])]

    if geno_p not in dosage_cache:
        dosage_cache[geno_p] = _load_gabi_dosage(geno_p, [train_df, val_df, test_df], mat_col)
    dosage, id_map = dosage_cache[geno_p]

    for df in (train_df, val_df, test_df):
        df["__geno_key"] = df[mat_col].astype(str).map(id_map)
        df[target_col] = pd.to_numeric(df[target_col], errors="raise")

    # Build joint kernel across train materials and query (val + test) materials once per task
    train_ids = train_df["__geno_key"].drop_duplicates().tolist()
    query_ids = list(dict.fromkeys(
        train_ids + val_df["__geno_key"].drop_duplicates().tolist() + test_df["__geno_key"].drop_duplicates().tolist()
    ))
    kg, cross_all, _ = genomic_kernels(dosage, train_ids, query_ids)
    qpos = {name: i for i, name in enumerate(query_ids)}
    val_qidx = val_df["__geno_key"].map(qpos).to_numpy(dtype=int)
    test_qidx = test_df["__geno_key"].map(qpos).to_numpy(dtype=int)

    scenario = str(row.get("scenario", "")).upper()
    methods = ENV_METHODS if scenario == "ENV" else G_AND_E_METHODS
    records: list[dict[str, Any]] = []

    task_key = str(row.get("model_task_key") or row.get("split_task_id") or row["task_id"])
    trait = str(row["trait"])
    sc_family = str(row.get("scenario_family", scenario))
    figure = str(row.get("figure", ""))
    panel = str(row.get("panel", ""))

    # 1. Genotype mean (ENV / EnvGen only)
    if "genotype_mean" in methods:
        means = train_df.groupby(train_df[mat_col].astype(str))[target_col].mean()
        global_mean = float(train_df[target_col].mean())
        pred_gm = test_df[mat_col].astype(str).map(means).fillna(global_mean).to_numpy(float)
        m_gm = _eval_metrics(test_df, env_col, target_col, pred_gm)
        records.append({
            "task_key": task_key, "figure": figure, "panel": panel, "scenario": scenario,
            "scenario_family": sc_family, "trait": trait, "method": "genotype_mean",
            "selected_lambda": np.nan, "selected_rho": np.nan,
            "val_macro_pcc": np.nan, "test_macro_pcc": m_gm["macro_pcc"],
            "test_pooled_pcc": m_gm["pooled_pcc"], "n_test_environments": m_gm["n_test_environments"],
            "test_records": m_gm["n_records"], "n_env_features": len(feat_cols),
        })

    # 2. GBLUP (lambda in {0.1, 1.0, 10.0, 100.0})
    if "GBLUP" in methods:
        g_hist = []
        for cid, lam, _, (mean, alpha) in fit_gblup_candidates(train_df, "__geno_key", target_col, train_ids, kg):
            val_pred = mean + cross_all[val_qidx] @ alpha
            vm = _eval_metrics(val_df, env_col, target_col, val_pred)
            g_hist.append({"cid": cid, "lambda": lam, "validation": vm, "params": (mean, alpha)})
        best_g = max(
            [h for h in g_hist if math.isfinite(h["validation"]["selection_score"])],
            key=lambda h: h["validation"]["selection_score"],
            default=g_hist[0],
        )
        mean_g, alpha_g = best_g["params"]
        pred_g = mean_g + cross_all[test_qidx] @ alpha_g
        m_g = _eval_metrics(test_df, env_col, target_col, pred_g)
        records.append({
            "task_key": task_key, "figure": figure, "panel": panel, "scenario": scenario,
            "scenario_family": sc_family, "trait": trait, "method": "GBLUP",
            "selected_lambda": best_g["lambda"], "selected_rho": np.nan,
            "val_macro_pcc": best_g["validation"]["macro_pcc"], "test_macro_pcc": m_g["macro_pcc"],
            "test_pooled_pcc": m_g["pooled_pcc"], "n_test_environments": m_g["n_test_environments"],
            "test_records": m_g["n_records"], "n_env_features": len(feat_cols),
        })

    # 3. Jarquin Reaction Norm ((lambda, rho) in {(1, 0.25), (1, 1), (1, 4), (10, 1)})
    if "reaction_norm" in methods:
        train_e, e_means, e_scales = _environment_matrix(train_df, env_col, env_df, env_id_col, feat_cols)
        val_e, _, _ = _environment_matrix(val_df, env_col, env_df, env_id_col, feat_cols, e_means, e_scales)
        test_e, _, _ = _environment_matrix(test_df, env_col, env_df, env_id_col, feat_cols, e_means, e_scales)

        train_m_pos = {name: i for i, name in enumerate(train_ids)}
        train_env_labels = train_df[env_col].astype(str).drop_duplicates().tolist()
        train_e_pos = {name: i for i, name in enumerate(train_env_labels)}
        env_vectors = np.vstack([
            train_e[np.flatnonzero(train_df[env_col].astype(str).to_numpy() == lbl)[0]]
            for lbl in train_env_labels
        ])
        tr_mat_idx = train_df["__geno_key"].map(train_m_pos).to_numpy(dtype=int)
        tr_env_idx = train_df[env_col].astype(str).map(train_e_pos).to_numpy(dtype=int)
        design = reaction_norm_design(tr_env_idx, tr_mat_idx, train_e, train_df[target_col].to_numpy(dtype=float))

        rn_hist = []
        for lam, rho in REACTION_NORM_PAIRS:
            cand = solve_reaction_norm(kg, env_vectors, design, lam, rho)
            val_pred = predict_reaction_norm(cand, cross_all, val_qidx, val_e, rho)
            vm = _eval_metrics(val_df, env_col, target_col, val_pred)
            rn_hist.append({"lambda": lam, "rho": rho, "validation": vm, "cand": cand})
        best_rn = max(
            [h for h in rn_hist if math.isfinite(h["validation"]["selection_score"])],
            key=lambda h: h["validation"]["selection_score"],
            default=rn_hist[0],
        )
        pred_rn = predict_reaction_norm(best_rn["cand"], cross_all, test_qidx, test_e, best_rn["rho"])
        m_rn = _eval_metrics(test_df, env_col, target_col, pred_rn)
        records.append({
            "task_key": task_key, "figure": figure, "panel": panel, "scenario": scenario,
            "scenario_family": sc_family, "trait": trait, "method": "reaction_norm",
            "selected_lambda": best_rn["lambda"], "selected_rho": best_rn["rho"],
            "val_macro_pcc": best_rn["validation"]["macro_pcc"], "test_macro_pcc": m_rn["macro_pcc"],
            "test_pooled_pcc": m_rn["pooled_pcc"], "n_test_environments": m_rn["n_test_environments"],
            "test_records": m_rn["n_records"], "n_env_features": len(feat_cols),
        })

    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--gabi-root",
        type=Path,
        default=Path.home() / "g+e" / "fig2_fig3_gabi_v21_temporal_seed3407",
        help="Path to fig2_fig3_gabi_v21_temporal_seed3407",
    )
    ap.add_argument(
        "--manifests",
        nargs="+",
        default=["gabi_temporal_tasks.csv", "gabi_fig23_tasks.csv"],
        help="Manifest CSV names under <gabi-root>/manifests/",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path.home() / "g+e" / "gabi_gblup_reaction_norm_results",
    )
    ap.add_argument("--smoke", action="store_true", help="Run only 1 ENV and 1 G_AND_E task to verify setup quickly")
    args = ap.parse_args()

    t0 = time.time()
    gabi_root = args.gabi_root.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    available_manifests = [m for m in args.manifests if (gabi_root / "manifests" / m).is_file() or Path(m).is_file()]
    if not available_manifests:
        raise FileNotFoundError(f"None of {args.manifests} found under {gabi_root}/manifests")
    print(f"[INFO] GABI_ROOT={gabi_root}", flush=True)
    print(f"[INFO] Using manifests: {available_manifests}", flush=True)

    tasks = _collect_tasks(gabi_root, available_manifests)
    if args.smoke:
        env_row = tasks[tasks["scenario"].astype(str).str.upper() == "ENV"].head(1)
        g_and_e_row = tasks[tasks["scenario"].astype(str).str.upper() == "G_AND_E"].head(1)
        tasks = pd.concat([env_row, g_and_e_row], ignore_index=True)

    print(f"[INFO] Total GABI tasks to evaluate: {len(tasks)}", flush=True)
    runtime_common = _load_runtime_common(gabi_root)
    dosage_cache: dict[Path, tuple[GabiDosageSource, dict[str, str]]] = {}

    all_records: list[dict[str, Any]] = []
    for idx, (_, row) in enumerate(tasks.iterrows(), 1):
        recs = run_task(row, gabi_root, runtime_common, out_dir, dosage_cache)
        all_records.extend(recs)
        if idx % 20 == 0 or idx == len(tasks):
            print(f"[PROGRESS] {idx}/{len(tasks)} tasks finished ({time.time() - t0:.1f}s)", flush=True)

    res_df = pd.DataFrame(all_records)
    task_csv = out_dir / ("gabi_baseline_task_results_smoke.csv" if args.smoke else "gabi_baseline_task_results.csv")
    res_df.to_csv(task_csv, index=False)

    # Summary grouped by scenario_family x scenario x trait x method (matching Figs. S2 & S3!)
    summary = (
        res_df.groupby(["scenario_family", "scenario", "trait", "method"], dropna=False)
        .agg(
            n_tasks=("test_macro_pcc", "count"),
            mean_macro_pcc=("test_macro_pcc", "mean"),
            sd_macro_pcc=("test_macro_pcc", lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else 0.0),
            se_macro_pcc=("test_macro_pcc", lambda x: float(np.std(x, ddof=1) / math.sqrt(len(x))) if len(x) > 1 else 0.0),
            mean_pooled_pcc=("test_pooled_pcc", "mean"),
        )
        .reset_index()
        .sort_values(["scenario", "scenario_family", "trait", "method"])
    )
    sum_csv = out_dir / ("gabi_baseline_summary_smoke.csv" if args.smoke else "gabi_baseline_summary_by_family_trait.csv")
    summary.to_csv(sum_csv, index=False)

    print(f"\n=== GABI Summary ({time.time() - t0:.1f}s) ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nSaved task-level CSV: {task_csv}")
    print(f"Saved summary CSV:    {sum_csv}")


if __name__ == "__main__":
    main()
