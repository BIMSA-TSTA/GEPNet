#!/usr/bin/env python3
# vendored from v15_pcc3_component_ablation_fip_g2f_environment_holdout_joint_holdout_seed3407 (Fig5: D enabled)
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Sampler


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent

PROC = ROOT / "data" / "processed"
SNP_DIR = PROC / "snp_all"
GWAS_DIR = WORKSPACE / "data" / "processed" / "mlm_gxe_gwas"
DEFAULT_G_WEIGHT = GWAS_DIR / "full_main" / "full_snp_EMMAX_G_weight.npy"
DEFAULT_GXE_WEIGHT = GWAS_DIR / "full_interaction" / "full_snp_EMMAX_GE_weight.npy"
DEFAULT_GWAS_SNP_INDEX = GWAS_DIR / "full_main" / "main_effect_gwas.csv"

TRAIN_MASTER = PROC / "exgep_training_master_no_genotype.csv"
TEST_MASTER = PROC / "exgep_testing_master_no_genotype.csv"

TRAIN_INDEX = SNP_DIR / "hybrid_snp_train_index.csv"
TEST_INDEX = SNP_DIR / "hybrid_snp_test_index.csv"

TRAIN_MEMMAP = SNP_DIR / "hybrid_snp_train.memmap"
TEST_MEMMAP = SNP_DIR / "hybrid_snp_test.memmap"

META_JSON = SNP_DIR / "snp_all_meta.json"

SNP_MEAN = SNP_DIR / "full_snp_train_mean.npy"
SNP_STD = SNP_DIR / "full_snp_train_std.npy"
SNP_MEDIAN = SNP_DIR / "full_snp_train_median.npy"

BASE_OUT_NAME = "v13_additive_dominance_heterozygosity_pseudojoint_holdout"
SNP_INFO = SNP_DIR / "snp_info.csv"

TARGET_COL = "Yield_Mg_ha"
HYBRID_COL = "Hybrid"
ENV_COL = "Env"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pearson_corr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() < 2:
        return float("nan")

    yt = y_true[ok]
    yp = y_pred[ok]

    if np.std(yt) == 0 or np.std(yp) == 0:
        return float("nan")

    return float(np.corrcoef(yt, yp)[0, 1])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[ok]
    y_pred = y_pred[ok]

    if len(y_true) == 0:
        return {
            "n": 0,
            "pcc": float("nan"),
            "rmse": float("nan"),
            "mae": float("nan"),
            "r2": float("nan"),
        }

    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    pcc = pearson_corr(y_true, y_pred)

    sse = float(np.sum((y_true - y_pred) ** 2))
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - sse / sst) if sst > 0 else float("nan")

    return {
        "n": int(len(y_true)),
        "pcc": pcc,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
    }


def _weight_summary(x: np.ndarray) -> dict:
    finite = np.isfinite(x)
    xf = x[finite]
    return {
        "length": int(x.shape[0]),
        "finite": int(finite.sum()),
        "nonzero": int(np.count_nonzero(xf)) if xf.size else 0,
        "min": float(np.min(xf)) if xf.size else float("nan"),
        "median": float(np.median(xf)) if xf.size else float("nan"),
        "mean": float(np.mean(xf)) if xf.size else float("nan"),
        "max": float(np.max(xf)) if xf.size else float("nan"),
    }


def load_gwas_weight(
    path: Path,
    n_snps: int,
    label: str,
    normalization: str = "positive_mean",
) -> tuple[np.ndarray, dict]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {label} GWAS weight file: {path}")

    weight = np.load(path).astype(np.float32)
    if weight.ndim != 1:
        weight = weight.reshape(-1)
    if weight.shape[0] != n_snps:
        raise ValueError(
            f"{label} GWAS weight length mismatch: {weight.shape[0]} vs {n_snps}; path={path}"
        )

    weight[~np.isfinite(weight)] = 0.0
    weight[weight < 0] = 0.0

    raw_summary = _weight_summary(weight)

    if normalization == "positive_mean":
        positive = weight[weight > 0]
        scale = float(positive.mean()) if positive.size else 1.0
        if not math.isfinite(scale) or scale <= 0:
            scale = 1.0
        weight = weight / scale
    elif normalization == "none":
        scale = 1.0
    else:
        raise ValueError(f"Unknown weight normalization: {normalization}")

    weight[~np.isfinite(weight)] = 0.0
    normalized_summary = _weight_summary(weight)

    info = {
        "label": label,
        "path": str(path.resolve()),
        "normalization": normalization,
        "normalization_scale": float(scale),
        "raw_summary": raw_summary,
        "normalized_summary": normalized_summary,
    }

    print(f"Using {label} GWAS weight: {path}", flush=True)
    print(
        f"{label} weight after normalization: "
        f"min={normalized_summary['min']:.6g}, "
        f"median={normalized_summary['median']:.6g}, "
        f"mean={normalized_summary['mean']:.6g}, "
        f"max={normalized_summary['max']:.6g}, "
        f"nonzero={normalized_summary['nonzero']}/{n_snps}",
        flush=True,
    )
    return weight.astype(np.float32, copy=False), info


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    exact = {str(c): c for c in df.columns}
    lower = {str(c).lower(): c for c in df.columns}
    for name in candidates:
        if name in exact:
            return exact[name]
        if name.lower() in lower:
            return lower[name.lower()]
    return None


def validate_gwas_snp_order(
    gwas_index_path: Path,
    snp_info_path: Path,
    n_snps: int,
) -> dict:
    """Validate that GWAS weights and model genotype columns use the same SNP order.

    The function first compares a shared SNP-ID column. If IDs are unavailable in one
    file, it compares chromosome and position. It raises on a detected mismatch and
    reports a warning only when the available metadata cannot support a comparison.
    """
    result = {
        "gwas_index_path": str(Path(gwas_index_path)),
        "snp_info_path": str(Path(snp_info_path)),
        "checked": False,
        "method": None,
        "status": None,
    }

    gwas_index_path = Path(gwas_index_path)
    snp_info_path = Path(snp_info_path)
    if not gwas_index_path.exists():
        result["status"] = "GWAS SNP index missing; order check skipped"
        print(f"WARNING: {result['status']}: {gwas_index_path}", flush=True)
        return result
    if not snp_info_path.exists():
        result["status"] = "model SNP info missing; order check skipped"
        print(f"WARNING: {result['status']}: {snp_info_path}", flush=True)
        return result

    gwas = pd.read_csv(gwas_index_path, low_memory=False)
    model = pd.read_csv(snp_info_path, low_memory=False)
    if len(gwas) != n_snps or len(model) != n_snps:
        raise ValueError(
            "SNP-order metadata row mismatch: "
            f"GWAS={len(gwas)}, model={len(model)}, expected={n_snps}"
        )

    id_candidates = ["SNP_ID", "snp_id", "vcf_id", "VCF_ID", "variant_id", "marker_id", "Marker", "ID", "id"]
    g_id = _find_column(gwas, id_candidates)
    m_id = _find_column(model, id_candidates)
    if g_id is not None and m_id is not None:
        a = gwas[g_id].astype(str).str.strip().to_numpy()
        b = model[m_id].astype(str).str.strip().to_numpy()
        if not np.array_equal(a, b):
            bad = np.flatnonzero(a != b)
            i = int(bad[0])
            raise ValueError(
                "GWAS/model SNP ID order mismatch at index "
                f"{i}: GWAS={a[i]!r}, model={b[i]!r}"
            )
        result.update({"checked": True, "method": "SNP_ID", "status": "matched"})
        print(f"SNP order check passed using IDs: {g_id} vs {m_id}", flush=True)
        return result

    chrom_candidates = ["chrom", "chr", "chromosome", "CHR"]
    pos_candidates = ["pos", "position", "bp", "BP", "POS"]
    g_chr = _find_column(gwas, chrom_candidates)
    g_pos = _find_column(gwas, pos_candidates)
    m_chr = _find_column(model, chrom_candidates)
    m_pos = _find_column(model, pos_candidates)
    if None not in (g_chr, g_pos, m_chr, m_pos):
        def norm_chr(s: pd.Series) -> np.ndarray:
            return (
                s.astype(str)
                .str.strip()
                .str.replace(r"^chr", "", regex=True, case=False)
                .to_numpy()
            )

        a_chr = norm_chr(gwas[g_chr])
        b_chr = norm_chr(model[m_chr])
        a_pos = pd.to_numeric(gwas[g_pos], errors="raise").to_numpy(dtype=np.int64)
        b_pos = pd.to_numeric(model[m_pos], errors="raise").to_numpy(dtype=np.int64)
        ok = (a_chr == b_chr) & (a_pos == b_pos)
        if not bool(np.all(ok)):
            i = int(np.flatnonzero(~ok)[0])
            raise ValueError(
                "GWAS/model chromosome-position order mismatch at index "
                f"{i}: GWAS=({a_chr[i]}, {a_pos[i]}), "
                f"model=({b_chr[i]}, {b_pos[i]})"
            )
        result.update({"checked": True, "method": "chrom+pos", "status": "matched"})
        print("SNP order check passed using chromosome + position", flush=True)
        return result

    result["status"] = "no common SNP ID or chromosome-position columns; order check inconclusive"
    print(f"WARNING: {result['status']}", flush=True)
    return result


def load_index(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    if HYBRID_COL not in df.columns:
        raise ValueError(f"{path} must contain column: {HYBRID_COL}")

    if "row_index" not in df.columns:
        df = df.copy()
        df["row_index"] = np.arange(len(df), dtype=int)

    keep = [HYBRID_COL, "row_index"]
    if "vcf_sample" in df.columns:
        keep.append("vcf_sample")

    return df[keep].copy()


def attach_snp_rows(master: pd.DataFrame, index_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
    master = master.copy()
    index_df = index_df.copy()

    master[HYBRID_COL] = master[HYBRID_COL].astype(str)
    index_df[HYBRID_COL] = index_df[HYBRID_COL].astype(str)

    master = master.reset_index(drop=False).rename(columns={"index": "original_row_index"})

    merged = master.merge(index_df, on=HYBRID_COL, how="left", suffixes=("", "_snp"))

    n0 = len(merged)
    merged = merged[merged["row_index"].notna()].copy()
    merged["snp_row_index"] = merged["row_index"].astype(int)
    merged = merged.drop(columns=["row_index"])

    print(
        f"{split_name}: original rows={n0}, "
        f"matched SNP rows={len(merged)}, dropped={n0 - len(merged)}",
        flush=True,
    )

    return merged.reset_index(drop=True)


import re as _exgep34_re


def _exgep34_norm_name(x) -> str:
    return "".join(ch.lower() for ch in str(x) if ch.isalnum())


def _exgep34_tokens(x) -> list[str]:
    return [t.lower() for t in _exgep34_re.split(r"[^A-Za-z0-9]+", str(x)) if t]


def _exgep34_exact_or_none(columns, candidates: list[str]) -> str | None:
    """
    Exact first. This is important for soil K/Ca/Mg/Na and PercentK/Ca/Mg/Na,
    because fuzzy matching can confuse ppm columns with percent saturation columns.
    """
    columns = list(columns)
    col_set = set(columns)

    for c in candidates:
        if c in col_set:
            return c

    norm_to_col = {}
    for c in columns:
        norm_to_col.setdefault(_exgep34_norm_name(c), c)

    for c in candidates:
        key = _exgep34_norm_name(c)
        if key in norm_to_col:
            return norm_to_col[key]

    return None


def _exgep34_stat_score(col: str, preferred_stat: str) -> float:
    col_l = str(col).lower()
    toks = _exgep34_tokens(col_l)

    has_mean = any(x in toks or x in col_l for x in ["mean", "avg", "average", "seasonmean", "seasonavg"])
    has_max = any(x in toks for x in ["max", "maximum"])
    has_min = any(x in toks for x in ["min", "minimum"])
    has_median = any(x in toks for x in ["median"])
    has_sum = any(x in toks for x in ["sum", "total"])
    has_original = not (has_mean or has_max or has_min or has_median or has_sum)

    if preferred_stat == "max":
        if has_max:
            return 80.0
        if has_mean or has_median:
            return 30.0
        if has_original:
            return 20.0
        if has_min:
            return -60.0
        return 0.0

    if preferred_stat == "min":
        if has_min:
            return 80.0
        if has_mean or has_median:
            return 30.0
        if has_original:
            return 20.0
        if has_max:
            return -60.0
        return 0.0

    if preferred_stat == "mean":
        if has_mean:
            return 90.0
        if has_median:
            return 55.0
        if has_original:
            return 40.0
        if has_sum:
            return 10.0
        if has_max or has_min:
            return -25.0
        return 0.0

    if preferred_stat == "soil":
        if has_mean or has_median:
            return 80.0
        if has_original:
            return 70.0
        if has_max or has_min:
            return 20.0
        if has_sum:
            return 10.0
        return 0.0

    return 0.0


def _exgep34_column_score(
    col: str,
    canonical_name: str,
    aliases: list[str],
    preferred_stat: str,
    domain: str,
    forbidden_tokens: list[str] | None = None,
    forbidden_substrings: list[str] | None = None,
) -> float:
    col_s = str(col)
    col_l = col_s.lower()
    col_norm = _exgep34_norm_name(col_s)
    toks = _exgep34_tokens(col_s)

    forbidden_tokens = forbidden_tokens or []
    forbidden_substrings = forbidden_substrings or []

    for ft in forbidden_tokens:
        ft_l = ft.lower()
        if ft_l in toks or ft_l in col_norm:
            return -1e9

    for fs in forbidden_substrings:
        fs_l = fs.lower()
        if fs_l in col_l or _exgep34_norm_name(fs_l) in col_norm:
            return -1e9

    bad_identifier_terms = [
        "hybrid",
        "yield",
        "target",
        "prediction",
        "predicted",
        "row",
        "index",
        "sample",
        "genotype",
        "snp",
        "vcf",
        "fid",
        "iid",
    ]
    if any(x in toks for x in bad_identifier_terms):
        return -1e9

    domain_score = 0.0
    if domain == "weather":
        if "weather" in toks or "g2fe" in toks:
            domain_score += 30.0
        if "soil" in toks:
            domain_score -= 80.0
    elif domain == "soil":
        if "soil" in toks:
            domain_score += 30.0
        if "weather" in toks:
            domain_score -= 80.0

    bases = [canonical_name] + aliases
    name_score = -1e9

    for base in bases:
        base_norm = _exgep34_norm_name(base)
        base_toks = _exgep34_tokens(base)

        if not base_norm:
            continue

        if col_norm == base_norm:
            name_score = max(name_score, 200.0)

        if len(base_toks) == 1:
            if base_toks[0] in toks:
                name_score = max(name_score, 160.0)
        else:
            if all(bt in toks for bt in base_toks):
                name_score = max(name_score, 150.0)

        if len(base_norm) >= 4 and base_norm in col_norm:
            name_score = max(name_score, 120.0)

    if name_score < -1e8:
        return -1e9

    return name_score + domain_score + _exgep34_stat_score(col_s, preferred_stat) - 0.001 * len(col_s)


def _exgep34_find_column(
    columns,
    canonical_name: str,
    aliases: list[str],
    preferred_stat: str,
    domain: str,
    exact_candidates: list[str] | None = None,
    forbidden_tokens: list[str] | None = None,
    forbidden_substrings: list[str] | None = None,
) -> str | None:
    columns = list(columns)

    if exact_candidates:
        exact_col = _exgep34_exact_or_none(columns, exact_candidates)
        if exact_col is not None:
            return exact_col

    scored = []
    for col in columns:
        score = _exgep34_column_score(
            col=col,
            canonical_name=canonical_name,
            aliases=aliases,
            preferred_stat=preferred_stat,
            domain=domain,
            forbidden_tokens=forbidden_tokens,
            forbidden_substrings=forbidden_substrings,
        )
        if score > -1e8:
            scored.append((score, col))

    if not scored:
        return None

    scored.sort(key=lambda x: (-x[0], len(str(x[1])), str(x[1])))
    best_score, best_col = scored[0]

    if best_score < 100:
        return None

    return best_col


def build_env_matrix(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    EXGEP-style environment input, V3.

    Keep the current CNN+Transformer / full SNP / EMMAX framework unchanged.
    Only replace the environmental input with EXGEP-style numeric weather/soil features.

    V3 fixes the main V2 problem:
      K/Ca/Mg/Na must use ppm concentration columns;
      PercentK/PercentCa/PercentMg/PercentNa must use % saturation columns.
    """

    exgep_weather_features = [
        {
            "name": "T2MWET",
            "aliases": ["T2MWET", "WetBulbTemperature", "WetBulbTemp", "WetBulb", "Wet Bulb"],
            "exact_candidates": ["weather_T2MWET_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "QV2M",
            "aliases": ["QV2M", "SpecificHumidity", "Specific Humidity", "SpecificHumidity2m"],
            "exact_candidates": ["weather_QV2M_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "RH2M",
            "aliases": ["RH2M", "RelativeHumidity", "Relative Humidity", "RelativeHumidity2m"],
            "exact_candidates": ["weather_RH2M_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "T2MMAX",
            "aliases": ["T2MMAX", "MaxTemperature", "MaximumTemperature", "Maximum Temperature"],
            "exact_candidates": ["weather_T2M_max", "weather_T2MMAX_mean", "weather_T2MMAX_max"],
            "preferred_stat": "max",
            "domain": "weather",
            "forbidden_tokens": ["t2mmin", "t2mdew", "t2mwet"],
            "forbidden_substrings": [],
        },
        {
            "name": "SWDIR",
            "aliases": [
                "SWDIR",
                "ALLSKY_SFC_SW_DWN",
                "ALLSKY SFC SW DWN",
                "ShortwaveRadiation",
                "Shortwave Radiation",
                "SolarRadiation",
                "Solar Radiation",
            ],
            "exact_candidates": ["weather_ALLSKY_SFC_SW_DWN_mean", "weather_SWDIR_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PS",
            "aliases": ["PS", "SurfacePressure", "Surface Pressure", "Pressure"],
            "exact_candidates": ["weather_PS_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": ["psmc"],
            "forbidden_substrings": [],
        },
        {
            "name": "T2MDEW",
            "aliases": ["T2MDEW", "DewPoint", "Dew Point", "DewFrostPoint", "Dew Frost Point"],
            "exact_candidates": ["weather_T2MDEW_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "WS2M",
            "aliases": ["WS2M", "WindSpeed", "Wind Speed", "WindSpeed2m"],
            "exact_candidates": ["weather_WS2M_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "T2MMIN",
            "aliases": ["T2MMIN", "MinTemperature", "MinimumTemperature", "Minimum Temperature"],
            "exact_candidates": ["weather_T2M_min", "weather_T2MMIN_mean", "weather_T2MMIN_min"],
            "preferred_stat": "min",
            "domain": "weather",
            "forbidden_tokens": ["t2mmax", "t2mdew", "t2mwet"],
            "forbidden_substrings": [],
        },
        {
            "name": "T2M",
            "aliases": ["T2M", "Temperature", "Temperature2m", "MeanTemperature", "Mean Temperature"],
            "exact_candidates": ["weather_T2M_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": ["t2mmax", "t2mmin", "t2mdew", "t2mwet"],
            "forbidden_substrings": [],
        },
        {
            "name": "PRECTOTCORR",
            "aliases": [
                "PRECTOTCORR",
                "CorrectedPrecipitation",
                "Corrected Precipitation",
                "Precipitation",
                "Rainfall",
                "Rain",
            ],
            "exact_candidates": ["weather_PRECTOTCORR_mean"],
            "preferred_stat": "mean",
            "domain": "weather",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
    ]

    exgep_soil_features = [
        {
            "name": "SoilDepth",
            "aliases": ["SoilDepth", "E Depth", "Depth", "SampleDepth", "Sample Depth", "Soil Depth"],
            "exact_candidates": ["soil_E Depth_mean", "soil_SoilDepth_mean", "soil_Soil Depth_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PSMC",
            "aliases": [
                "PSMC",
                "ParticleSizeMineralComponents",
                "Particle Size Mineral Components",
                "ParticleSize",
                "Particle Size",
                "Mineral Components",
                "Texture",
                "Texture No",
            ],
            "exact_candidates": ["soil_Texture No_mean", "soil_PSMC_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["ps"],
            "forbidden_substrings": [],
        },
        {
            "name": "SoilpH",
            "aliases": ["SoilpH", "Soil pH", "1:1 Soil pH", "1 1 Soil pH", "pH"],
            "exact_candidates": ["soil_1:1 Soil pH_mean", "soil_Soil pH_mean", "soil_SoilpH_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["wdrf"],
            "forbidden_substrings": ["buffer"],
        },
        {
            "name": "WDRFpH",
            "aliases": [
                "WDRFpH",
                "WDRF pH",
                "WDRF",
                "WoodruffpH",
                "Woodruff pH",
                "Woodruff",
                "Buffer pH",
            ],
            "exact_candidates": ["soil_WDRF Buffer pH_mean", "soil_WDRFpH_mean", "soil_WDRF pH_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "SSalts",
            "aliases": ["SSalts", "S Salts", "SolubleSalts", "Soluble Salts", "SaltConcentration", "Salts"],
            "exact_candidates": ["soil_1:1 S Salts mmho/cm_mean", "soil_SSalts_mean", "soil_S Salts_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "Organic",
            "aliases": ["Organic", "OrganicMatter", "Organic Matter", "Organic Matter LOI", "LOI"],
            "exact_candidates": ["soil_Organic Matter LOI %_mean", "soil_Organic_mean", "soil_Organic Matter_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "NitrateN",
            "aliases": ["NitrateN", "Nitrate-N", "Nitrate N", "NO3N", "NO3-N", "AvailableNitrites", "Nitrate"],
            "exact_candidates": ["soil_Nitrate-N ppm N_mean", "soil_NitrateN_mean", "soil_Nitrate N_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "NitrogenPerAcre",
            "aliases": [
                "NitrogenPerAcre",
                "Nitrogen Per Acre",
                "Nitrogen/Acre",
                "Nitrogen Acre",
                "N lbs",
                "lbs N",
                "N per acre",
                "Nitrogen lbs",
            ],
            "exact_candidates": ["soil_lbs N/A_mean", "soil_NitrogenPerAcre_mean", "soil_Nitrogen Per Acre_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["nitraten", "nitrate"],
            "forbidden_substrings": ["nitrate"],
        },

        # Important V3 fixed mappings:
        # concentration columns, not saturation percentage columns.
        {
            "name": "K",
            "aliases": ["Potassium", "ppm K", "Potassium ppm K"],
            "exact_candidates": ["soil_Potassium ppm K_mean", "soil_Potassium ppm K", "soil_K ppm_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["percentk", "pctk"],
            "forbidden_substrings": ["%k", "% k", "sat", "saturation"],
        },
        {
            "name": "SulfateS",
            "aliases": ["SulfateS", "Sulfate-S", "Sulfate S", "Sulfate", "ppm S"],
            "exact_candidates": ["soil_Sulfate-S ppm S_mean", "soil_SulfateS_mean", "soil_Sulfate S_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "Ca",
            "aliases": ["Calcium", "ppm Ca", "Calcium ppm Ca"],
            "exact_candidates": ["soil_Calcium ppm Ca_mean", "soil_Calcium ppm Ca", "soil_Ca ppm_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["percentca", "pctca"],
            "forbidden_substrings": ["%ca", "% ca", "sat", "saturation"],
        },
        {
            "name": "Mg",
            "aliases": ["Magnesium", "ppm Mg", "Magnesium ppm Mg"],
            "exact_candidates": ["soil_Magnesium ppm Mg_mean", "soil_Magnesium ppm Mg", "soil_Mg ppm_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["percentmg", "pctmg"],
            "forbidden_substrings": ["%mg", "% mg", "sat", "saturation"],
        },
        {
            "name": "Na",
            "aliases": ["Sodium", "ppm Na", "Sodium ppm Na"],
            "exact_candidates": ["soil_Sodium ppm Na_mean", "soil_Sodium ppm Na", "soil_Na ppm_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["percentna", "pctna"],
            "forbidden_substrings": ["%na", "% na", "sat", "saturation"],
        },
        {
            "name": "CEC",
            "aliases": ["CEC", "CationExchangeCapacity", "Cation Exchange Capacity", "meq", "Sum of Cations"],
            "exact_candidates": ["soil_CEC/Sum of Cations me/100g_mean", "soil_CEC_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PercentH",
            "aliases": ["PercentH", "Percent H", "% H", "PctH", "H percent", "H%", "Hydrogen"],
            "exact_candidates": ["soil_%H Sat_mean", "soil_PercentH_mean", "soil_Percent H_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PercentK",
            "aliases": ["PercentK", "Percent K", "% K", "PctK", "K percent", "K%", "K Sat"],
            "exact_candidates": ["soil_%K Sat_mean", "soil_PercentK_mean", "soil_Percent K_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PercentCa",
            "aliases": ["PercentCa", "Percent Ca", "% Ca", "PctCa", "Ca percent", "Ca%", "Ca Sat"],
            "exact_candidates": ["soil_%Ca Sat_mean", "soil_PercentCa_mean", "soil_Percent Ca_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PercentMg",
            "aliases": ["PercentMg", "Percent Mg", "% Mg", "PctMg", "Mg percent", "Mg%", "Mg Sat"],
            "exact_candidates": ["soil_%Mg Sat_mean", "soil_PercentMg_mean", "soil_Percent Mg_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PercentNa",
            "aliases": ["PercentNa", "Percent Na", "% Na", "PctNa", "Na percent", "Na%", "Na Sat"],
            "exact_candidates": ["soil_%Na Sat_mean", "soil_PercentNa_mean", "soil_Percent Na_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "P",
            "aliases": ["Phosphorus", "ppm P", "P ppm", "Mehlich P", "Mehlich P-III", "Bray P", "BrayP", "Phos"],
            "exact_candidates": ["soil_Mehlich P-III ppm P_mean", "soil_Phosphorus ppm P_mean", "soil_P ppm_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": ["soilph", "wdrfph", "psmc", "percent"],
            "forbidden_substrings": ["ph", "buffer", "percent", "sat"],
        },
        {
            "name": "PercentSand",
            "aliases": ["PercentSand", "Percent Sand", "% Sand", "PctSand", "Sand"],
            "exact_candidates": ["soil_% Sand_mean", "soil_PercentSand_mean", "soil_Percent Sand_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PercentSilt",
            "aliases": ["PercentSilt", "Percent Silt", "% Silt", "PctSilt", "Silt"],
            "exact_candidates": ["soil_% Silt_mean", "soil_PercentSilt_mean", "soil_Percent Silt_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
        {
            "name": "PercentClay",
            "aliases": ["PercentClay", "Percent Clay", "% Clay", "PctClay", "Clay"],
            "exact_candidates": ["soil_% Clay_mean", "soil_PercentClay_mean", "soil_Percent Clay_mean"],
            "preferred_stat": "soil",
            "domain": "soil",
            "forbidden_tokens": [],
            "forbidden_substrings": [],
        },
    ]

    wanted_features = exgep_weather_features + exgep_soil_features
    common_cols = [c for c in train_df.columns if c in test_df.columns]

    selected_cols = []
    feature_mapping = {}
    missing_features = []
    used_cols = set()

    for spec in wanted_features:
        feature_name = spec["name"]
        col = _exgep34_find_column(
            columns=common_cols,
            canonical_name=feature_name,
            aliases=spec["aliases"],
            exact_candidates=spec.get("exact_candidates", []),
            preferred_stat=spec["preferred_stat"],
            domain=spec["domain"],
            forbidden_tokens=spec.get("forbidden_tokens", []),
            forbidden_substrings=spec.get("forbidden_substrings", []),
        )

        if col is None:
            missing_features.append(feature_name)
            feature_mapping[feature_name] = None
            continue

        if col in used_cols:
            missing_features.append(feature_name)
            feature_mapping[feature_name] = f"duplicate_skipped:{col}"
            continue

        selected_cols.append(col)
        used_cols.add(col)
        feature_mapping[feature_name] = col

    if len(selected_cols) == 0:
        raise RuntimeError(
            "No EXGEP environmental features were detected in train/test files. "
            "Please check column names in exgep_training_master_no_genotype.csv and "
            "exgep_testing_master_no_genotype.csv."
        )

    print("EXGEP-style environment input V3: numeric weather/soil only", flush=True)
    print("Matching rule: force ppm columns for K/Ca/Mg/Na and %Sat columns for PercentK/Ca/Mg/Na", flush=True)
    print(f"Detected EXGEP env features: {len(selected_cols)} / 34", flush=True)
    print("Selected environment columns:", flush=True)

    for feature_name, mapped_col in feature_mapping.items():
        print(f"  {feature_name} -> {mapped_col}", flush=True)

    if missing_features:
        print("WARNING: missing EXGEP environmental features:", flush=True)
        print(", ".join(missing_features), flush=True)

    train_num = train_df[selected_cols].apply(pd.to_numeric, errors="coerce")
    test_num = test_df[selected_cols].apply(pd.to_numeric, errors="coerce")

    med = train_num.median(axis=0, skipna=True).fillna(0.0)

    train_num = train_num.fillna(med)
    test_num = test_num.fillna(med)

    mean = train_num.mean(axis=0)
    std = train_num.std(axis=0).replace(0, 1.0).fillna(1.0)

    train_num = (train_num - mean) / std
    test_num = (test_num - mean) / std

    train_x = train_num.to_numpy(dtype=np.float32)
    test_x = test_num.to_numpy(dtype=np.float32)

    info = {
        "env_mode": "EXGEP_34_numeric_weather_soil_only_v3_fixed_soil_ppm_percent_mapping",
        "expected_weather_features": [x["name"] for x in exgep_weather_features],
        "expected_soil_features": [x["name"] for x in exgep_soil_features],
        "feature_mapping": feature_mapping,
        "missing_features": missing_features,
        "env_feature_cols": selected_cols,
        "numeric_cols": selected_cols,
        "categorical_cols": [],
        "dummy_cols": [],
        "numeric_stats": {
            "median": {k: float(v) for k, v in med.items()},
            "mean": {k: float(v) for k, v in mean.items()},
            "std": {k: float(v) for k, v in std.items()},
        },
        "final_env_dim": int(train_x.shape[1]),
        "note": "Only EXGEP-style numeric weather/soil features are used. No one-hot categorical variables. V3 fixes K/Ca/Mg/Na ppm columns and PercentK/Ca/Mg/Na saturation columns.",
    }

    return train_x, test_x, info



def pcc_loss_torch(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    pred = pred.view(-1)
    target = target.view(-1)
    pred = pred - pred.mean()
    target = target - target.mean()
    denom = torch.sqrt(torch.clamp(pred.square().sum() * target.square().sum(), min=eps))
    corr = (pred * target).sum() / denom
    return 1.0 - corr



def within_environment_centered_mse(
    pred: torch.Tensor,
    target: torch.Tensor,
    env_ids: torch.Tensor,
    min_group_size: int = 2,
) -> torch.Tensor:
    """MSE after removing the mean within each environment represented in a batch."""
    losses = []
    for env_id in torch.unique(env_ids):
        mask = env_ids.eq(env_id)
        if int(mask.sum().item()) < int(min_group_size):
            continue
        p = pred[mask]
        t = target[mask]
        losses.append(F.mse_loss(p - p.mean(), t - t.mean()))
    if not losses:
        return pred.new_zeros(())
    return torch.stack(losses).mean()


def within_environment_pairwise_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    env_ids: torch.Tensor,
    min_group_size: int = 3,
    target_tie_eps: float = 1e-6,
) -> torch.Tensor:
    """Pairwise logistic ranking loss using pairs only from the same environment."""
    losses = []
    for env_id in torch.unique(env_ids):
        mask = env_ids.eq(env_id)
        if int(mask.sum().item()) < int(min_group_size):
            continue
        p = pred[mask]
        t = target[mask]
        n = int(p.numel())
        pair_mask = torch.triu(
            torch.ones((n, n), device=p.device, dtype=torch.bool), diagonal=1
        )
        target_diff = t[:, None] - t[None, :]
        pred_diff = p[:, None] - p[None, :]
        valid = pair_mask & target_diff.abs().gt(target_tie_eps)
        if not bool(valid.any()):
            continue
        direction = target_diff[valid].sign()
        losses.append(F.softplus(-direction * pred_diff[valid]).mean())
    if not losses:
        return pred.new_zeros(())
    return torch.stack(losses).mean()


def safe_float(x: torch.Tensor | float) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu())
    return float(x)


def detect_environment_column(df: pd.DataFrame) -> str | None:
    candidates = [
        "Env", "env", "Environment", "environment", "Experiment", "experiment",
        "yearsite", "YearSite", "Year_Site", "location_year", "Location_Year",
        "trial", "Trial", "experiment_name", "ExperimentName", "env_id", "ENV",
    ]
    for c in candidates:
        if c in df.columns:
            nunique = df[c].nunique(dropna=True)
            if 2 <= nunique <= 300:
                return c

    # Try to find the column that contains values such as IAH1_2022, WIH1_2022, NEH1_2022.
    for c in df.columns:
        if c in [TARGET_COL, HYBRID_COL]:
            continue
        s = df[c].astype(str)
        nunique = s.nunique(dropna=True)
        if not (2 <= nunique <= 300):
            continue
        hit = s.str.contains(r"[A-Za-z]{2,4}H\d+_20\d{2}", regex=True, na=False).mean()
        if hit > 0.5:
            return c

    # Fallback: any environment-like column name with a moderate number of levels.
    for c in df.columns:
        cl = c.lower()
        if any(k in cl for k in ["env", "experiment", "yearsite", "trial", "location"]):
            nunique = df[c].nunique(dropna=True)
            if 2 <= nunique <= 300:
                return c
    return None


def grouped_regression_metrics(df: pd.DataFrame, y_col: str, pred_col: str, group_col: str) -> tuple[pd.DataFrame, dict]:
    rows = []
    for group, sub in df.groupby(group_col, dropna=False):
        ok = sub[y_col].notna() & sub[pred_col].notna()
        if ok.sum() < 2:
            continue
        m = regression_metrics(
            sub.loc[ok, y_col].to_numpy(dtype=float),
            sub.loc[ok, pred_col].to_numpy(dtype=float),
        )
        m[group_col] = group
        rows.append(m)

    if not rows:
        return pd.DataFrame(), {
            "group_col": group_col,
            "n_groups": 0,
            "mean_pcc_across_groups": float("nan"),
            "mean_rmse_across_groups": float("nan"),
            "median_pcc_across_groups": float("nan"),
            "median_rmse_across_groups": float("nan"),
        }

    gdf = pd.DataFrame(rows)
    first_cols = [group_col]
    other_cols = [c for c in gdf.columns if c not in first_cols]
    gdf = gdf[first_cols + other_cols]

    summary = {
        "group_col": group_col,
        "n_groups": int(len(gdf)),
        "mean_pcc_across_groups": float(gdf["pcc"].mean(skipna=True)),
        "mean_rmse_across_groups": float(gdf["rmse"].mean(skipna=True)),
        "median_pcc_across_groups": float(gdf["pcc"].median(skipna=True)),
        "median_rmse_across_groups": float(gdf["rmse"].median(skipna=True)),
    }
    return gdf, summary


def build_chromosome_blocks(snp_info_path: Path, n_snps: int, block_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    if not snp_info_path.exists():
        raise FileNotFoundError(f"Missing SNP info file for chromosome-aware tokenization: {snp_info_path}")

    info = pd.read_csv(snp_info_path)
    required = {"snp_index", "chrom", "pos"}
    missing = required - set(info.columns)
    if missing:
        raise ValueError(f"{snp_info_path} must contain columns {sorted(required)}; missing={sorted(missing)}")

    info = info[["snp_index", "chrom", "pos"]].copy()
    info["snp_index"] = pd.to_numeric(info["snp_index"], errors="coerce").astype("Int64")
    info = info.dropna(subset=["snp_index", "chrom"]).copy()
    info["snp_index"] = info["snp_index"].astype(int)

    if len(info) != n_snps:
        raise ValueError(f"snp_info rows after cleaning ({len(info)}) != n_snps ({n_snps})")

    if info["snp_index"].min() != 0 or info["snp_index"].max() != n_snps - 1:
        raise ValueError("snp_index must cover 0..n_snps-1")

    info = info.sort_values("snp_index").reset_index(drop=True)
    if not np.array_equal(info["snp_index"].to_numpy(), np.arange(n_snps)):
        raise ValueError("snp_info is not a complete ordered map of SNP columns")

    chrom_values = list(dict.fromkeys(info["chrom"].astype(str).tolist()))
    chrom_to_id = {c: i for i, c in enumerate(chrom_values)}

    starts: list[int] = []
    ends: list[int] = []
    chrom_ids: list[int] = []
    blocks_per_chrom: dict[str, int] = {}

    for chrom, sub in info.groupby(info["chrom"].astype(str), sort=False):
        idx = sub["snp_index"].to_numpy(dtype=int)
        # Require each chromosome to occupy contiguous columns. This is true for the current snp_info preview.
        if idx.max() - idx.min() + 1 != len(idx):
            raise ValueError(
                f"Chromosome {chrom} SNP indices are not contiguous. "
                "Need a gather-based tokenization implementation."
            )

        chrom_start = int(idx.min())
        chrom_end = int(idx.max()) + 1
        n_blocks = int(math.ceil((chrom_end - chrom_start) / block_size))
        blocks_per_chrom[str(chrom)] = n_blocks

        for b in range(n_blocks):
            s = chrom_start + b * block_size
            e = min(chrom_start + (b + 1) * block_size, chrom_end)
            starts.append(s)
            ends.append(e)
            chrom_ids.append(chrom_to_id[str(chrom)])

    block_lengths = [e - s for s, e in zip(starts, ends)]
    meta = {
        "snp_info_path": str(snp_info_path),
        "block_size": int(block_size),
        "n_chromosomes": int(len(chrom_values)),
        "chromosomes": chrom_values,
        "chrom_to_id": chrom_to_id,
        "n_tokens": int(len(starts)),
        "blocks_per_chrom": blocks_per_chrom,
        "min_block_len": int(min(block_lengths)),
        "max_block_len": int(max(block_lengths)),
        "mean_block_len": float(np.mean(block_lengths)),
        "note": "Chromosome-aware tokenization: each token is a within-chromosome SNP block. MLP/linear projection never mixes SNPs across chromosome boundaries.",
    }

    print("Chromosome-aware SNP tokenization", flush=True)
    print(f"  n_chromosomes={meta['n_chromosomes']}", flush=True)
    print(f"  n_tokens={meta['n_tokens']}", flush=True)
    print(f"  block_len range=[{meta['min_block_len']}, {meta['max_block_len']}], mean={meta['mean_block_len']:.2f}", flush=True)
    print("  blocks_per_chrom:", blocks_per_chrom, flush=True)

    return (
        np.asarray(starts, dtype=np.int64),
        np.asarray(ends, dtype=np.int64),
        np.asarray(chrom_ids, dtype=np.int64),
        meta,
    )


def make_output_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "output_dir", ""):
        return Path(args.output_dir)
    if args.output_suffix:
        name = f"{BASE_OUT_NAME}_{args.output_suffix}"
    elif args.cv_folds and args.cv_folds > 1:
        name = f"{BASE_OUT_NAME}_seed{args.seed}_cv{args.cv_folds}_fold{args.cv_fold_id}"
    else:
        name = f"{BASE_OUT_NAME}_seed{args.seed}"
    return ROOT / "results" / name



def inspect_genotype_encoding(
    memmap_path: Path,
    memmap_shape: tuple[int, int],
    sample_rows: np.ndarray,
    max_hybrids: int,
    max_snps: int,
    seed: int,
    integer_tolerance: float,
) -> dict:
    """Inspect whether the stored dosage matrix is effectively hard 0/1/2 calls.

    Only a small deterministic subsample is read. When almost all finite values are
    close to 0, 1, or 2, the hard heterozygote indicator I(round(x)==1) is used.
    Otherwise a continuous triangular dominance dosage max(0, 1-|x-1|) is safer.
    """
    rng = np.random.default_rng(int(seed))
    rows = np.unique(np.asarray(sample_rows, dtype=np.int64))
    if rows.size == 0:
        raise ValueError('No genotype rows available for encoding inspection')
    if rows.size > int(max_hybrids):
        rows = np.sort(rng.choice(rows, size=int(max_hybrids), replace=False))
    n_snps = int(memmap_shape[1])
    n_cols = min(int(max_snps), n_snps)
    cols = np.sort(rng.choice(np.arange(n_snps), size=n_cols, replace=False))

    mm = np.memmap(memmap_path, dtype='float32', mode='r', shape=memmap_shape)
    chunks = [np.asarray(mm[int(r), cols], dtype=np.float32) for r in rows]
    values = np.concatenate(chunks)
    finite = np.isfinite(values)
    vf = values[finite]
    if vf.size == 0:
        raise ValueError('Genotype diagnostic sample contains no finite values')

    nearest = np.rint(np.clip(vf, 0.0, 2.0))
    distance = np.abs(vf - nearest)
    near_integer_fraction = float(np.mean(distance <= float(integer_tolerance)))
    clipped_fraction = float(np.mean((vf < -integer_tolerance) | (vf > 2.0 + integer_tolerance)))
    rounded = nearest.astype(np.int8)
    counts = {str(k): int(np.sum(rounded == k)) for k in (0, 1, 2)}
    selected_mode = 'hard' if near_integer_fraction >= 0.98 else 'triangular'

    info = {
        'sampled_hybrids': int(len(rows)),
        'sampled_snps_per_hybrid': int(n_cols),
        'sampled_values_total': int(values.size),
        'finite_values': int(vf.size),
        'missing_fraction': float(1.0 - finite.mean()),
        'integer_tolerance': float(integer_tolerance),
        'near_0_1_2_fraction': near_integer_fraction,
        'outside_0_2_fraction': clipped_fraction,
        'rounded_genotype_counts': counts,
        'rounded_heterozygote_fraction': float(counts['1'] / max(1, sum(counts.values()))),
        'recommended_dominance_mode': selected_mode,
        'minimum': float(np.min(vf)),
        'maximum': float(np.max(vf)),
        'mean': float(np.mean(vf)),
        'std': float(np.std(vf)),
    }
    print('Genotype encoding diagnostic:', json.dumps(info, ensure_ascii=False), flush=True)
    return info


class FullSNPDataset(Dataset):
    def __init__(
        self,
        memmap_path: Path,
        memmap_shape: tuple[int, int],
        sample_rows: np.ndarray,
        env_x: np.ndarray,
        y: np.ndarray | None,
        snp_mean: np.ndarray | None,
        snp_std: np.ndarray | None,
        snp_median: np.ndarray | None,
        env_group_ids: np.ndarray | None = None,
        snp_standardize: bool = True,
    ) -> None:
        self.mm = np.memmap(memmap_path, dtype="float32", mode="r", shape=memmap_shape)
        self.sample_rows = sample_rows.astype(np.int64)
        self.env_x = env_x.astype(np.float32)
        self.y = None if y is None else y.astype(np.float32)
        if env_group_ids is None:
            self.env_group_ids = np.zeros(len(self.sample_rows), dtype=np.int64)
        else:
            self.env_group_ids = np.asarray(env_group_ids, dtype=np.int64)
            if len(self.env_group_ids) != len(self.sample_rows):
                raise ValueError("env_group_ids length does not match dataset length")

        self.snp_mean = snp_mean
        self.snp_std = snp_std
        self.snp_median = snp_median
        self.snp_standardize = snp_standardize

    def __len__(self) -> int:
        return len(self.sample_rows)

    def __getitem__(self, idx: int):
        row = int(self.sample_rows[idx])
        x = np.array(self.mm[row, :], dtype=np.float32, copy=True)

        if self.snp_median is not None:
            mask = ~np.isfinite(x)
            if mask.any():
                x[mask] = self.snp_median[mask]
        else:
            x[~np.isfinite(x)] = 0.0

        if self.snp_standardize and self.snp_mean is not None and self.snp_std is not None:
            x = (x - self.snp_mean) / self.snp_std
            x[~np.isfinite(x)] = 0.0

        env = self.env_x[idx]
        if self.y is None:
            return torch.from_numpy(x), torch.from_numpy(env), idx

        return (
            torch.from_numpy(x),
            torch.from_numpy(env),
            torch.tensor(self.y[idx], dtype=torch.float32),
            torch.tensor(self.env_group_ids[idx], dtype=torch.long),
        )


class EnvironmentBalancedBatchSampler(Sampler[list[int]]):
    """Draw a fixed number of records from several environments in every batch.

    Sampling with replacement is used only when an environment contains fewer than
    samples_per_env records. This makes within-environment centering/ranking losses
    estimable while keeping a fixed batch size.
    """

    def __init__(
        self,
        env_group_ids: np.ndarray,
        batch_size: int,
        samples_per_env: int,
        seed: int,
    ) -> None:
        self.env_group_ids = np.asarray(env_group_ids, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.samples_per_env = int(samples_per_env)
        self.seed = int(seed)
        if self.samples_per_env < 2:
            raise ValueError("samples_per_env must be at least 2")
        if self.batch_size % self.samples_per_env != 0:
            raise ValueError("batch_size must be divisible by samples_per_env")
        self.envs_per_batch = self.batch_size // self.samples_per_env
        self.groups = {
            int(e): np.flatnonzero(self.env_group_ids == e)
            for e in np.unique(self.env_group_ids)
        }
        self.environments = np.asarray(sorted(self.groups), dtype=np.int64)
        if len(self.environments) == 0:
            raise ValueError("no environments available for balanced sampling")
        self.n_batches = max(1, int(math.ceil(len(self.env_group_ids) / self.batch_size)))
        self.epoch = 0

    def __len__(self) -> int:
        return self.n_batches

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        for _ in range(self.n_batches):
            chosen_envs = rng.choice(
                self.environments,
                size=self.envs_per_batch,
                replace=len(self.environments) < self.envs_per_batch,
            )
            batch: list[int] = []
            for env_id in chosen_envs:
                candidates = self.groups[int(env_id)]
                picked = rng.choice(
                    candidates,
                    size=self.samples_per_env,
                    replace=len(candidates) < self.samples_per_env,
                )
                batch.extend(int(x) for x in picked)
            rng.shuffle(batch)
            yield batch



class SharedMLPBlockEncoder(nn.Module):
    """Low-capacity block encoder shared by the G and GxE branches."""

    def __init__(self, block_size: int, d_model: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(int(block_size), int(d_model)),
            nn.LayerNorm(int(d_model)),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, blocks: torch.Tensor) -> torch.Tensor:
        return self.encoder(blocks)


class AdditiveDominanceHeterozygosityTransformer(nn.Module):
    """V13: V11B-lite plus explicit dominance and heterozygosity information.

    Additive path
        standardized 0/1/2 dosage -> G-main and GxE weighted block MLPs

    Dominance path
        hard heterozygote indicator I(genotype==1), or continuous triangular
        dominance dosage max(0, 1-|dosage-1|), -> an independent block MLP

    Heterozygosity summary path
        genome-wide rate + one rate per chromosome -> small MLP

    Both new paths are bounded residual additions initialized with small scales so
    the model starts close to the proven V11B-lite backbone instead of replacing it.
    """

    def __init__(
        self,
        n_snps: int,
        env_dim: int,
        g_weight: np.ndarray,
        gxe_weight: np.ndarray,
        block_starts: np.ndarray,
        block_ends: np.ndarray,
        block_chrom_ids: np.ndarray,
        n_chromosomes: int,
        snp_mean: np.ndarray | None,
        snp_std: np.ndarray | None,
        snp_standardized: bool,
        block_size: int = 2048,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
        base_gxe_scale: float = 0.49,
        gate_delta: float = 0.10,
        dominance_mode: str = 'hard',
        dominance_init_scale: float = 0.05,
        dominance_max_scale: float = 0.25,
        heterozygosity_init_scale: float = 0.05,
        heterozygosity_max_scale: float = 0.25,
        disable_dominance: bool = False,
        disable_heterozygosity: bool = False,
        use_film: bool = False,
        film_gamma_scale: float = 0.10,
        film_beta_scale: float = 0.10,
    ) -> None:
        super().__init__()
        self.n_snps = int(n_snps)
        self.block_size = int(block_size)
        self.n_tokens = int(len(block_starts))
        self.n_chromosomes = int(n_chromosomes)
        self.base_gxe_scale = float(base_gxe_scale)
        self.gate_delta = float(gate_delta)
        self.snp_standardized = bool(snp_standardized)
        self.dominance_mode = str(dominance_mode)
        self.disable_dominance = bool(disable_dominance)
        self.disable_heterozygosity = bool(disable_heterozygosity)
        self.dominance_max_scale = float(dominance_max_scale)
        self.heterozygosity_max_scale = float(heterozygosity_max_scale)
        self.use_film = bool(use_film)
        self.film_gamma_scale = float(film_gamma_scale)
        self.film_beta_scale = float(film_beta_scale)

        if self.dominance_mode not in {'hard', 'triangular'}:
            raise ValueError('dominance_mode must resolve to hard or triangular')
        if not (0.0 < self.base_gxe_scale < 1.0):
            raise ValueError('base_gxe_scale must be in (0,1)')
        if self.gate_delta < 0:
            raise ValueError('gate_delta must be non-negative')
        if self.base_gxe_scale - self.gate_delta <= 0:
            raise ValueError('base_gxe_scale - gate_delta must remain positive')
        if self.base_gxe_scale + self.gate_delta >= 1:
            raise ValueError('base_gxe_scale + gate_delta must remain below 1')
        if g_weight.shape[0] != self.n_snps or gxe_weight.shape[0] != self.n_snps:
            raise ValueError('G/GxE weight length does not match n_snps')
        if not self.disable_dominance:
            if not (0.0 < dominance_init_scale < dominance_max_scale):
                raise ValueError('dominance_init_scale must be in (0, dominance_max_scale)')
            if dominance_max_scale <= 0:
                raise ValueError('dominance_max_scale must be positive')
        if not self.disable_heterozygosity:
            if not (0.0 < heterozygosity_init_scale < heterozygosity_max_scale):
                raise ValueError('heterozygosity_init_scale must be in (0, heterozygosity_max_scale)')
            if heterozygosity_max_scale <= 0:
                raise ValueError('heterozygosity_max_scale must be positive')

        self.register_buffer('block_starts', torch.tensor(block_starts, dtype=torch.long))
        self.register_buffer('block_ends', torch.tensor(block_ends, dtype=torch.long))
        self.register_buffer('block_chrom_ids', torch.tensor(block_chrom_ids, dtype=torch.long))

        g_block_weight = self._pack_numpy_vector(g_weight, block_starts, block_ends, block_size, pad_value=0.0)
        gxe_block_weight = self._pack_numpy_vector(gxe_weight, block_starts, block_ends, block_size, pad_value=0.0)
        valid_mask = np.zeros((len(block_starts), block_size), dtype=np.float32)
        for i, (s, e) in enumerate(zip(block_starts, block_ends)):
            valid_mask[i, : int(e) - int(s)] = 1.0
        self.register_buffer('g_block_weight', torch.from_numpy(g_block_weight))
        self.register_buffer('gxe_block_weight', torch.from_numpy(gxe_block_weight))
        self.register_buffer('block_valid_mask', torch.from_numpy(valid_mask))

        if self.snp_standardized:
            if snp_mean is None or snp_std is None:
                raise ValueError('SNP mean/std are required to reconstruct raw dosage from standardized input')
            mean_blocks = self._pack_numpy_vector(
                np.asarray(snp_mean, dtype=np.float32), block_starts, block_ends, block_size, pad_value=0.0
            )
            std_blocks = self._pack_numpy_vector(
                np.asarray(snp_std, dtype=np.float32), block_starts, block_ends, block_size, pad_value=1.0
            )
        else:
            mean_blocks = np.zeros((len(block_starts), block_size), dtype=np.float32)
            std_blocks = np.ones((len(block_starts), block_size), dtype=np.float32)
        self.register_buffer('snp_mean_blocks', torch.from_numpy(mean_blocks))
        self.register_buffer('snp_std_blocks', torch.from_numpy(std_blocks))

        # Original V11B additive backbone.
        self.block_mlp = SharedMLPBlockEncoder(block_size, d_model, dropout)

        # Separate dominance encoder: unweighted because no dominance-GWAS prior is available.
        if not self.disable_dominance:
            self.dominance_block_mlp = SharedMLPBlockEncoder(block_size, d_model, dropout)
            p = float(dominance_init_scale / dominance_max_scale)
            self.dominance_scale_logit = nn.Parameter(torch.tensor(math.log(p / (1.0 - p)), dtype=torch.float32))
        else:
            self.dominance_block_mlp = None
            self.register_parameter('dominance_scale_logit', None)

        # Eleven summary features for maize here: global + one per chromosome.
        if not self.disable_heterozygosity:
            het_hidden = max(16, d_model // 2)
            self.heterozygosity_mlp = nn.Sequential(
                nn.Linear(self.n_chromosomes + 1, het_hidden),
                nn.LayerNorm(het_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(het_hidden, d_model),
            )
            nn.init.zeros_(self.heterozygosity_mlp[-1].weight)
            nn.init.zeros_(self.heterozygosity_mlp[-1].bias)
            p = float(heterozygosity_init_scale / heterozygosity_max_scale)
            self.heterozygosity_scale_logit = nn.Parameter(
                torch.tensor(math.log(p / (1.0 - p)), dtype=torch.float32)
            )
        else:
            self.heterozygosity_mlp = None
            self.register_parameter('heterozygosity_scale_logit', None)

        self.env_mlp = nn.Sequential(
            nn.Linear(env_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )

        self.pos_embedding = nn.Parameter(torch.zeros(1, self.n_tokens, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        self.chrom_embedding = nn.Embedding(self.n_chromosomes, d_model)
        nn.init.trunc_normal_(self.chrom_embedding.weight, std=0.02)

        self.gate_router = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        nn.init.zeros_(self.gate_router[-1].weight)
        nn.init.zeros_(self.gate_router[-1].bias)

        self.fusion_norm = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.genome_norm = nn.LayerNorm(d_model)

        if self.use_film:
            self.film_gamma = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model)
            )
            self.film_beta = nn.Sequential(
                nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model)
            )
            nn.init.zeros_(self.film_gamma[-1].weight)
            nn.init.zeros_(self.film_gamma[-1].bias)
            nn.init.zeros_(self.film_beta[-1].weight)
            nn.init.zeros_(self.film_beta[-1].bias)
            head_dim = d_model * 3
        else:
            head_dim = d_model * 2

        self.head = nn.Sequential(
            nn.Linear(head_dim, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    @staticmethod
    def _pack_numpy_vector(
        values: np.ndarray,
        block_starts: np.ndarray,
        block_ends: np.ndarray,
        block_size: int,
        pad_value: float,
    ) -> np.ndarray:
        packed = np.full((len(block_starts), block_size), float(pad_value), dtype=np.float32)
        for i, (s, e) in enumerate(zip(block_starts, block_ends)):
            s = int(s)
            e = int(e)
            packed[i, : e - s] = values[s:e]
        return packed

    def _make_chromosome_blocks(self, snp_x: torch.Tensor) -> torch.Tensor:
        blocks = []
        for s_t, e_t in zip(self.block_starts, self.block_ends):
            s = int(s_t.item())
            e = int(e_t.item())
            xb = snp_x[:, s:e]
            if xb.shape[1] < self.block_size:
                xb = F.pad(xb, (0, self.block_size - xb.shape[1]), value=0.0)
            blocks.append(xb)
        return torch.stack(blocks, dim=1)

    def set_attribution_missing_mask(self, missing_mask: torch.Tensor | None) -> None:
        """Set a batch-local mask for mean-imputed genotype coordinates.

        This runtime-only attribute is deliberately absent from ``state_dict``.
        It is used only by the triangular attribution continuation: observed
        0/1/2 endpoints use the differentiable triangular code, while missing
        cells retain the trained model's hard code and therefore have no
        artificial dominance gradient through their imputed dosage.
        """
        if missing_mask is None:
            self._attribution_missing_mask_blocks = None
            return
        if missing_mask.ndim != 2 or int(missing_mask.shape[1]) != self.n_snps:
            raise ValueError('attribution missing mask must have shape [batch, n_snps]')
        self._attribution_missing_mask_blocks = self._make_chromosome_blocks(
            missing_mask.to(device=self.block_starts.device, dtype=torch.float32)
        ).to(dtype=torch.bool)

    def clear_attribution_missing_mask(self) -> None:
        self._attribution_missing_mask_blocks = None

    def _dominance_and_heterozygosity(
        self,
        standardized_blocks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Recover original 0/1/2 dosage before constructing the dominance code.
        if self.snp_standardized:
            raw = standardized_blocks.float() * self.snp_std_blocks.unsqueeze(0) + self.snp_mean_blocks.unsqueeze(0)
        else:
            raw = standardized_blocks.float()
        raw = torch.clamp(raw, 0.0, 2.0)
        if self.dominance_mode == 'hard':
            dominance = (torch.round(raw) == 1.0).to(raw.dtype)
        else:
            # Float32 standardize -> inverse-standardize can reconstruct observed
            # 0/1/2 dosages as near-integers (for example 0.99999994).  Snap only
            # those numerical endpoints to the exact category using a
            # straight-through correction: forward values match the trained hard
            # model, while d(raw_safe)/d(raw)=1 preserves the continuous path
            # derivative used by IG/IH. Interior path values are unchanged.
            rounded = torch.round(raw)
            near_observed_endpoint = torch.abs(raw - rounded) <= 1.0e-4
            raw_safe = torch.where(
                near_observed_endpoint,
                raw + (rounded - raw).detach(),
                raw,
            )
            triangular_dominance = torch.clamp(
                1.0 - torch.abs(raw_safe - 1.0), min=0.0, max=1.0
            )
            missing_blocks = getattr(self, '_attribution_missing_mask_blocks', None)
            if missing_blocks is None:
                dominance = triangular_dominance
            else:
                if missing_blocks.shape != triangular_dominance.shape:
                    raise ValueError('attribution missing mask does not match current batch')
                hard_dominance = (torch.round(raw) == 1.0).to(raw.dtype)
                dominance = torch.where(
                    missing_blocks, hard_dominance, triangular_dominance
                )
        dominance = dominance * self.block_valid_mask.unsqueeze(0)

        global_den = self.block_valid_mask.sum().clamp_min(1.0)
        global_rate = dominance.sum(dim=(1, 2)) / global_den
        chromosome_rates = []
        for chrom_id in range(self.n_chromosomes):
            token_mask = self.block_chrom_ids == chrom_id
            chrom_den = self.block_valid_mask[token_mask].sum().clamp_min(1.0)
            chromosome_rates.append(dominance[:, token_mask, :].sum(dim=(1, 2)) / chrom_den)
        heterozygosity = torch.stack([global_rate, *chromosome_rates], dim=1)
        return dominance, heterozygosity

    def forward(
        self,
        snp_x: torch.Tensor,
        env_x: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        blocks = self._make_chromosome_blocks(snp_x)
        g_tokens = self.block_mlp(blocks * self.g_block_weight.unsqueeze(0))
        gxe_tokens = self.block_mlp(blocks * self.gxe_block_weight.unsqueeze(0))

        dominance_blocks, heterozygosity = self._dominance_and_heterozygosity(blocks)
        if self.disable_dominance:
            dominance_scale = blocks.new_zeros(())
            dominance_tokens = torch.zeros_like(g_tokens)
        else:
            dominance_scale = self.dominance_max_scale * torch.sigmoid(self.dominance_scale_logit)
            dominance_tokens = self.dominance_block_mlp(dominance_blocks.to(dtype=blocks.dtype))

        env = self.env_mlp(env_x)
        block_context = self.pos_embedding + self.chrom_embedding(self.block_chrom_ids).unsqueeze(0)
        env_context = env.unsqueeze(1).expand(-1, self.n_tokens, -1)
        position_context = block_context.expand(snp_x.shape[0], -1, -1)
        gate_logit = self.gate_router(torch.cat([env_context, position_context], dim=-1)).squeeze(-1)
        alpha = self.base_gxe_scale + self.gate_delta * torch.tanh(gate_logit)

        tokens = self.fusion_norm(
            g_tokens + alpha.unsqueeze(-1) * gxe_tokens + dominance_scale * dominance_tokens
        )
        tokens = tokens + block_context
        tokens = self.transformer(tokens)
        genome = self.genome_norm(tokens.mean(dim=1))

        if self.disable_heterozygosity:
            heterozygosity_scale = genome.new_zeros(())
            genome_aug = genome
        else:
            heterozygosity_scale = self.heterozygosity_max_scale * torch.sigmoid(
                self.heterozygosity_scale_logit
            )
            het_embedding = self.heterozygosity_mlp(heterozygosity.to(dtype=genome.dtype))
            genome_aug = genome + heterozygosity_scale * het_embedding

        if self.use_film:
            gamma = 1.0 + self.film_gamma_scale * torch.tanh(self.film_gamma(env))
            beta = self.film_beta_scale * self.film_beta(env)
            genome_film = gamma * genome_aug + beta
            z = torch.cat([genome_aug, env, genome_film - genome_aug], dim=1)
        else:
            z = torch.cat([genome_aug, env], dim=1)

        pred = self.head(z).squeeze(1)
        normalized_deviation = (alpha - self.base_gxe_scale) / max(self.gate_delta, 1e-8)
        aux = {
            'alpha': alpha,
            'alpha_mean': alpha.mean(),
            'alpha_std': alpha.std(unbiased=False),
            'alpha_min': alpha.min(),
            'alpha_max': alpha.max(),
            'gate_l2': torch.square(normalized_deviation).mean(),
            'dominance_scale': dominance_scale,
            'heterozygosity_scale': heterozygosity_scale,
            'global_heterozygosity': heterozygosity[:, 0],
            'chromosome_heterozygosity': heterozygosity[:, 1:],
        }
        return pred, aux


def make_pseudo_joint_holdout_split(
    df: pd.DataFrame,
    seed: int,
    n_holdout_envs: int,
    hybrid_fraction: float,
    min_env_records: int,
    min_valid_envs: int,
    min_total_records: int,
    attempts: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Construct a historical pseudo-joint_holdout validation split.

    Training rows use neither held-out environments nor held-out hybrids.
    Validation rows are the intersection of held-out environments and held-out
    hybrids. The two off-diagonal quadrants are discarded during model selection.
    """
    if ENV_COL not in df.columns or HYBRID_COL not in df.columns:
        raise ValueError(f'data must contain {ENV_COL} and {HYBRID_COL}')
    if not (0.0 < hybrid_fraction < 1.0):
        raise ValueError('hybrid_fraction must be in (0,1)')
    if n_holdout_envs < 2:
        raise ValueError('n_holdout_envs must be at least 2')

    env_values = df[ENV_COL].astype(str).to_numpy()
    hybrid_values = df[HYBRID_COL].astype(str).to_numpy()
    environments = np.asarray(sorted(pd.unique(env_values)), dtype=object)
    hybrids = np.asarray(sorted(pd.unique(hybrid_values)), dtype=object)
    if n_holdout_envs >= len(environments):
        raise ValueError('n_holdout_envs must be smaller than number of environments')

    n_holdout_hybrids = max(2, int(round(len(hybrids) * hybrid_fraction)))
    rng = np.random.default_rng(seed)
    best = None

    for attempt in range(int(attempts)):
        held_envs = set(rng.choice(environments, size=n_holdout_envs, replace=False).tolist())
        held_hybrids = set(rng.choice(hybrids, size=n_holdout_hybrids, replace=False).tolist())
        env_held = np.fromiter((x in held_envs for x in env_values), dtype=bool, count=len(df))
        hybrid_held = np.fromiter((x in held_hybrids for x in hybrid_values), dtype=bool, count=len(df))
        raw_val = env_held & hybrid_held
        val_counts = pd.Series(env_values[raw_val]).value_counts()
        valid_envs = set(val_counts[val_counts >= int(min_env_records)].index.astype(str))
        val_mask = raw_val & np.fromiter((x in valid_envs for x in env_values), dtype=bool, count=len(df))
        train_mask = (~env_held) & (~hybrid_held)

        n_valid_envs = len(valid_envs)
        n_val = int(val_mask.sum())
        n_train = int(train_mask.sum())
        if n_valid_envs < min_valid_envs or n_val < min_total_records or n_train == 0:
            continue

        counts = pd.Series(env_values[val_mask]).value_counts().to_numpy(dtype=float)
        imbalance = float(np.std(counts) / max(np.mean(counts), 1.0))
        score = (n_valid_envs, n_val, -imbalance)
        if best is None or score > best['score']:
            best = {
                'score': score,
                'attempt': attempt,
                'held_envs': held_envs,
                'valid_envs': valid_envs,
                'held_hybrids': held_hybrids,
                'env_held': env_held,
                'hybrid_held': hybrid_held,
                'train_mask': train_mask,
                'val_mask': val_mask,
            }

    if best is None:
        raise RuntimeError(
            'Could not construct pseudo-joint_holdout split. Reduce min constraints or increase attempts.'
        )

    train_idx = np.flatnonzero(best['train_mask'])
    val_idx = np.flatnonzero(best['val_mask'])
    train_envs = set(env_values[train_idx])
    val_envs = set(env_values[val_idx])
    train_hybrids = set(hybrid_values[train_idx])
    val_hybrids = set(hybrid_values[val_idx])
    if train_envs & val_envs:
        raise AssertionError('pseudo-joint_holdout environment overlap')
    if train_hybrids & val_hybrids:
        raise AssertionError('pseudo-joint_holdout hybrid overlap')

    role = np.full(len(df), 'discard_cross_quadrant', dtype=object)
    role[best['train_mask']] = 'pseudo_train'
    raw_val = best['env_held'] & best['hybrid_held']
    role[raw_val & ~best['val_mask']] = 'discard_sparse_pseudo_env'
    role[best['val_mask']] = 'pseudo_joint_holdout_validation'

    split_df = pd.DataFrame({
        'row_index_in_attached_train_df': np.arange(len(df), dtype=int),
        'original_row_index': df['original_row_index'].to_numpy(dtype=int),
        ENV_COL: env_values,
        HYBRID_COL: hybrid_values,
        'environment_held_out': best['env_held'],
        'hybrid_held_out': best['hybrid_held'],
        'pseudo_joint_holdout_role': role,
    })
    val_counts = split_df.loc[split_df['pseudo_joint_holdout_role'].eq('pseudo_joint_holdout_validation'), ENV_COL].value_counts()
    info = {
        'seed': int(seed),
        'selected_attempt': int(best['attempt']),
        'requested_holdout_environments': int(n_holdout_envs),
        'valid_validation_environments': sorted(val_envs),
        'all_randomly_held_environments': sorted(best['held_envs']),
        'hybrid_fraction': float(hybrid_fraction),
        'n_randomly_held_hybrids': int(len(best['held_hybrids'])),
        'n_train_rows': int(len(train_idx)),
        'n_validation_rows': int(len(val_idx)),
        'n_discarded_rows': int(len(df) - len(train_idx) - len(val_idx)),
        'n_train_environments': int(len(train_envs)),
        'n_validation_environments': int(len(val_envs)),
        'n_train_hybrids': int(len(train_hybrids)),
        'n_validation_hybrids': int(len(val_hybrids)),
        'minimum_records_per_validation_environment': int(val_counts.min()),
        'maximum_records_per_validation_environment': int(val_counts.max()),
        'mean_records_per_validation_environment': float(val_counts.mean()),
        'environment_overlap': int(len(train_envs & val_envs)),
        'hybrid_overlap': int(len(train_hybrids & val_hybrids)),
    }
    return split_df, train_idx, val_idx, info


def load_pseudo_joint_holdout_split(
    path: Path,
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    split_df = pd.read_csv(path, low_memory=False)
    required = {
        'row_index_in_attached_train_df', 'original_row_index', ENV_COL,
        HYBRID_COL, 'pseudo_joint_holdout_role'
    }
    missing = required - set(split_df.columns)
    if missing:
        raise ValueError(f'pseudo split missing columns: {sorted(missing)}')
    if len(split_df) != len(df):
        raise ValueError('pseudo split row count does not match attached training data')
    split_df = split_df.sort_values('row_index_in_attached_train_df').reset_index(drop=True)
    expected = np.arange(len(df), dtype=int)
    if not np.array_equal(split_df['row_index_in_attached_train_df'].to_numpy(dtype=int), expected):
        raise ValueError('pseudo split row index must cover 0..n-1')
    if not np.array_equal(split_df['original_row_index'].to_numpy(dtype=int), df['original_row_index'].to_numpy(dtype=int)):
        raise ValueError('pseudo split original row order mismatch')
    if not np.array_equal(split_df[ENV_COL].astype(str).to_numpy(), df[ENV_COL].astype(str).to_numpy()):
        raise ValueError('pseudo split environment order mismatch')
    if not np.array_equal(split_df[HYBRID_COL].astype(str).to_numpy(), df[HYBRID_COL].astype(str).to_numpy()):
        raise ValueError('pseudo split hybrid order mismatch')
    train_idx = np.flatnonzero(split_df['pseudo_joint_holdout_role'].eq('pseudo_train'))
    val_idx = np.flatnonzero(split_df['pseudo_joint_holdout_role'].eq('pseudo_joint_holdout_validation'))
    if len(train_idx) == 0 or len(val_idx) == 0:
        raise ValueError('pseudo split has empty train or validation')
    train_envs = set(df.iloc[train_idx][ENV_COL].astype(str))
    val_envs = set(df.iloc[val_idx][ENV_COL].astype(str))
    train_hybrids = set(df.iloc[train_idx][HYBRID_COL].astype(str))
    val_hybrids = set(df.iloc[val_idx][HYBRID_COL].astype(str))
    if train_envs & val_envs or train_hybrids & val_hybrids:
        raise ValueError('loaded pseudo split is not joint_holdout-disjoint')
    counts = df.iloc[val_idx][ENV_COL].astype(str).value_counts()
    info = {
        'source': str(path),
        'n_train_rows': int(len(train_idx)),
        'n_validation_rows': int(len(val_idx)),
        'n_discarded_rows': int(len(df) - len(train_idx) - len(val_idx)),
        'n_train_environments': int(len(train_envs)),
        'n_validation_environments': int(len(val_envs)),
        'n_train_hybrids': int(len(train_hybrids)),
        'n_validation_hybrids': int(len(val_hybrids)),
        'valid_validation_environments': sorted(val_envs),
        'minimum_records_per_validation_environment': int(counts.min()),
        'maximum_records_per_validation_environment': int(counts.max()),
        'mean_records_per_validation_environment': float(counts.mean()),
        'environment_overlap': 0,
        'hybrid_overlap': 0,
    }
    return split_df, train_idx, val_idx, info


def run_epoch_v13(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    scaler,
    device: torch.device,
    train: bool,
    y_mean: float,
    y_std: float,
    use_amp: bool,
    pcc_loss_weight: float,
    within_env_weight: float,
    rank_weight: float,
    gate_l2_weight: float,
    min_group_size: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.train(train)
    totals = {k: [] for k in [
        'loss', 'mse', 'pcc_loss', 'within_env', 'rank', 'gate_l2',
        'alpha_mean', 'alpha_std', 'alpha_min', 'alpha_max',
        'dominance_scale', 'heterozygosity_scale', 'global_heterozygosity',
    ]}
    preds, trues = [], []

    for snp_x, env_x, y, env_ids in loader:
        snp_x = snp_x.to(device, non_blocking=True)
        env_x = env_x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        env_ids = env_ids.to(device, non_blocking=True)
        y_norm = (y - y_mean) / y_std
        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            pred_norm, aux = model(snp_x, env_x)
            mse = F.mse_loss(pred_norm, y_norm)
            pcc_term = pcc_loss_torch(pred_norm, y_norm) if pred_norm.numel() > 1 else pred_norm.new_zeros(())
            within = within_environment_centered_mse(pred_norm, y_norm, env_ids, min_group_size=2)
            rank = within_environment_pairwise_rank_loss(
                pred_norm, y_norm, env_ids, min_group_size=min_group_size
            )
            gate_l2 = aux['gate_l2']
            loss = (
                mse
                + pcc_loss_weight * pcc_term
                + within_env_weight * within
                + rank_weight * rank
                + gate_l2_weight * gate_l2
            )

        if train:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()

        values = {
            'loss': loss, 'mse': mse, 'pcc_loss': pcc_term,
            'within_env': within, 'rank': rank, 'gate_l2': gate_l2,
            'alpha_mean': aux['alpha_mean'], 'alpha_std': aux['alpha_std'],
            'alpha_min': aux['alpha_min'], 'alpha_max': aux['alpha_max'],
            'dominance_scale': aux['dominance_scale'],
            'heterozygosity_scale': aux['heterozygosity_scale'],
            'global_heterozygosity': aux['global_heterozygosity'].mean(),
        }
        for key, value in values.items():
            totals[key].append(safe_float(value))
        preds.append(pred_norm.detach().cpu().numpy() * y_std + y_mean)
        trues.append(y.detach().cpu().numpy())

    stats = {k: float(np.mean(v)) if v else float('nan') for k, v in totals.items()}
    return stats, np.concatenate(trues), np.concatenate(preds)


@torch.no_grad()
def predict_v13(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    y_mean: float,
    y_std: float,
    use_amp: bool,
) -> dict[str, np.ndarray]:
    model.eval()
    values: dict[str, list[np.ndarray]] = {
        'prediction': [],
        'alpha_mean': [], 'alpha_std': [], 'alpha_min': [], 'alpha_max': [],
        'dominance_scale': [], 'heterozygosity_scale': [],
        'global_heterozygosity': [], 'chromosome_heterozygosity': [],
    }
    for batch in loader:
        snp_x = batch[0].to(device, non_blocking=True)
        env_x = batch[1].to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=use_amp):
            pred_norm, aux = model(snp_x, env_x)
        alpha = aux['alpha'].detach().cpu().numpy()
        batch_n = alpha.shape[0]
        values['prediction'].append(pred_norm.detach().cpu().numpy() * y_std + y_mean)
        values['alpha_mean'].append(alpha.mean(axis=1))
        values['alpha_std'].append(alpha.std(axis=1))
        values['alpha_min'].append(alpha.min(axis=1))
        values['alpha_max'].append(alpha.max(axis=1))
        values['dominance_scale'].append(np.full(batch_n, safe_float(aux['dominance_scale']), dtype=np.float32))
        values['heterozygosity_scale'].append(
            np.full(batch_n, safe_float(aux['heterozygosity_scale']), dtype=np.float32)
        )
        values['global_heterozygosity'].append(
            aux['global_heterozygosity'].detach().cpu().numpy().astype(np.float32)
        )
        values['chromosome_heterozygosity'].append(
            aux['chromosome_heterozygosity'].detach().cpu().numpy().astype(np.float32)
        )
    return {
        key: np.concatenate(parts, axis=0)
        for key, parts in values.items()
    }


def create_loader(
    dataset: FullSNPDataset,
    batch_size: int,
    samples_per_env: int,
    seed: int,
    num_workers: int,
    pin_memory: bool,
    train: bool,
) -> DataLoader:
    if train and samples_per_env > 0:
        sampler = EnvironmentBalancedBatchSampler(
            dataset.env_group_ids,
            batch_size=batch_size,
            samples_per_env=samples_per_env,
            seed=seed,
        )
        return DataLoader(
            dataset, batch_sampler=sampler, num_workers=num_workers, pin_memory=pin_memory
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def instantiate_model(
    args: argparse.Namespace,
    n_snps: int,
    env_dim: int,
    g_weight: np.ndarray,
    gxe_weight: np.ndarray,
    block_starts: np.ndarray,
    block_ends: np.ndarray,
    block_chrom_ids: np.ndarray,
    n_chromosomes: int,
    snp_mean: np.ndarray | None,
    snp_std: np.ndarray | None,
    device: torch.device,
) -> AdditiveDominanceHeterozygosityTransformer:
    return AdditiveDominanceHeterozygosityTransformer(
        n_snps=n_snps,
        env_dim=env_dim,
        g_weight=g_weight,
        gxe_weight=gxe_weight,
        block_starts=block_starts,
        block_ends=block_ends,
        block_chrom_ids=block_chrom_ids,
        n_chromosomes=n_chromosomes,
        snp_mean=snp_mean,
        snp_std=snp_std,
        snp_standardized=not args.no_snp_standardize,
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        dropout=args.dropout,
        base_gxe_scale=args.base_gxe_scale,
        gate_delta=args.gate_delta,
        dominance_mode=args.resolved_dominance_mode,
        dominance_init_scale=args.dominance_init_scale,
        dominance_max_scale=args.dominance_max_scale,
        heterozygosity_init_scale=args.heterozygosity_init_scale,
        heterozygosity_max_scale=args.heterozygosity_max_scale,
        disable_dominance=args.disable_dominance,
        disable_heterozygosity=args.disable_heterozygosity,
        use_film=args.use_film,
        film_gamma_scale=args.film_gamma_scale,
        film_beta_scale=args.film_beta_scale,
    ).to(device)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight-decay', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--num-workers', type=int, default=0)

    parser.add_argument('--block-size', type=int, default=2048)
    parser.add_argument('--d-model', type=int, default=64)
    parser.add_argument('--n-heads', type=int, default=4)
    parser.add_argument('--n-layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.15)
    parser.add_argument('--base-gxe-scale', type=float, default=0.49)
    parser.add_argument('--gate-delta', type=float, default=0.10)
    parser.add_argument('--gate-l2-weight', type=float, default=0.01)

    parser.add_argument('--dominance-mode', choices=['auto', 'hard', 'triangular'], default='auto')
    parser.add_argument('--genotype-integer-tolerance', type=float, default=0.05)
    parser.add_argument('--genotype-diagnostic-hybrids', type=int, default=64)
    parser.add_argument('--genotype-diagnostic-snps', type=int, default=20000)
    parser.add_argument('--dominance-init-scale', type=float, default=0.05)
    parser.add_argument('--dominance-max-scale', type=float, default=0.25)
    parser.add_argument('--heterozygosity-init-scale', type=float, default=0.05)
    parser.add_argument('--heterozygosity-max-scale', type=float, default=0.25)
    parser.add_argument('--disable-dominance', action='store_true')
    parser.add_argument('--disable-heterozygosity', action='store_true')

    parser.add_argument('--use-film', action='store_true')
    parser.add_argument('--film-gamma-scale', type=float, default=0.10)
    parser.add_argument('--film-beta-scale', type=float, default=0.10)

    parser.add_argument('--pcc-loss-weight', type=float, default=0.05)
    parser.add_argument('--within-env-weight', type=float, default=0.0)
    parser.add_argument('--rank-weight', type=float, default=0.0)
    parser.add_argument('--samples-per-env', type=int, default=0)
    parser.add_argument('--min-group-size', type=int, default=3)

    parser.add_argument('--pseudo-joint_holdout-envs', type=int, default=10)
    parser.add_argument('--pseudo-joint_holdout-hybrid-fraction', type=float, default=0.15)
    parser.add_argument('--pseudo-joint_holdout-min-env-records', type=int, default=20)
    parser.add_argument('--pseudo-joint_holdout-min-valid-envs', type=int, default=8)
    parser.add_argument('--pseudo-joint_holdout-min-total-records', type=int, default=500)
    parser.add_argument('--pseudo-joint_holdout-attempts', type=int, default=1000)
    parser.add_argument('--pseudo-split-csv', type=Path, default=None)
    parser.add_argument('--dry-run-pseudo-split', action='store_true')

    parser.add_argument('--g-weight-path', type=Path, default=DEFAULT_G_WEIGHT)
    parser.add_argument('--gxe-weight-path', type=Path, default=DEFAULT_GXE_WEIGHT)
    parser.add_argument('--pseudo-g-weight-path', type=Path, default=None)
    parser.add_argument('--pseudo-gxe-weight-path', type=Path, default=None)
    parser.add_argument('--gwas-snp-index', type=Path, default=DEFAULT_GWAS_SNP_INDEX)
    parser.add_argument('--weight-normalization', choices=['positive_mean', 'none'], default='positive_mean')
    parser.add_argument('--skip-snp-order-check', action='store_true')
    parser.add_argument('--no-snp-standardize', action='store_true')

    parser.add_argument('--train-master', type=Path, default=TRAIN_MASTER)
    parser.add_argument('--test-master', type=Path, default=TEST_MASTER)
    parser.add_argument('--snp-data-dir', type=Path, default=SNP_DIR)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()

    global TRAIN_INDEX, TEST_INDEX, TRAIN_MEMMAP, TEST_MEMMAP, META_JSON, SNP_MEAN, SNP_STD, SNP_MEDIAN, SNP_INFO
    snp_dir = args.snp_data_dir
    TRAIN_INDEX = snp_dir / 'hybrid_snp_train_index.csv'
    TEST_INDEX = snp_dir / 'hybrid_snp_test_index.csv'
    TRAIN_MEMMAP = snp_dir / 'hybrid_snp_train.memmap'
    TEST_MEMMAP = snp_dir / 'hybrid_snp_test.memmap'
    META_JSON = snp_dir / 'snp_all_meta.json'
    SNP_MEAN = snp_dir / 'full_snp_train_mean.npy'
    SNP_STD = snp_dir / 'full_snp_train_std.npy'
    SNP_MEDIAN = snp_dir / 'full_snp_train_median.npy'
    SNP_INFO = snp_dir / 'snp_info.csv'

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    start_time = time.time()
    set_seed(args.seed)

    meta = json.loads(META_JSON.read_text())
    n_train_hybrids = int(meta['n_train_hybrids'])
    n_test_hybrids = int(meta['n_test_hybrids'])
    n_snps = int(meta['n_snps'])

    print('========== V13: additive + dominance + chromosome heterozygosity, pseudo-joint_holdout selection ==========', flush=True)
    print(f'n_train_hybrids={n_train_hybrids}', flush=True)
    print(f'n_test_hybrids={n_test_hybrids}', flush=True)
    print(f'n_snps={n_snps}', flush=True)
    print(f'fusion alpha range=[{args.base_gxe_scale-args.gate_delta:.3f}, {args.base_gxe_scale+args.gate_delta:.3f}]', flush=True)
    print(f'use FiLM={args.use_film}', flush=True)
    print(f'dominance enabled={not args.disable_dominance}, heterozygosity enabled={not args.disable_heterozygosity}', flush=True)

    full_g_weight, full_g_info = load_gwas_weight(
        args.g_weight_path, n_snps, 'G-main full-historical', args.weight_normalization
    )
    full_gxe_weight, full_gxe_info = load_gwas_weight(
        args.gxe_weight_path, n_snps, 'GxE full-historical', args.weight_normalization
    )
    pseudo_g_path = args.pseudo_g_weight_path or args.g_weight_path
    pseudo_gxe_path = args.pseudo_gxe_weight_path or args.gxe_weight_path
    if pseudo_g_path.resolve() == args.g_weight_path.resolve() and pseudo_gxe_path.resolve() == args.gxe_weight_path.resolve():
        print('WARNING: pseudo-joint_holdout model selection uses full-historical GWAS priors.', flush=True)
        print('         For fully nested model selection, recompute G/GxE GWAS on pseudo-training rows and pass', flush=True)
        print('         --pseudo-g-weight-path and --pseudo-gxe-weight-path.', flush=True)
        pseudo_weight_nested = False
        pseudo_g_weight, pseudo_g_info = full_g_weight, full_g_info
        pseudo_gxe_weight, pseudo_gxe_info = full_gxe_weight, full_gxe_info
    else:
        pseudo_weight_nested = True
        pseudo_g_weight, pseudo_g_info = load_gwas_weight(
            pseudo_g_path, n_snps, 'G-main pseudo-train', args.weight_normalization
        )
        pseudo_gxe_weight, pseudo_gxe_info = load_gwas_weight(
            pseudo_gxe_path, n_snps, 'GxE pseudo-train', args.weight_normalization
        )

    if args.skip_snp_order_check:
        snp_order_info = {'checked': False, 'status': 'skipped'}
    else:
        snp_order_info = validate_gwas_snp_order(args.gwas_snp_index, SNP_INFO, n_snps)

    snp_mean = np.load(SNP_MEAN).astype(np.float32) if SNP_MEAN.exists() else None
    snp_std = np.load(SNP_STD).astype(np.float32) if SNP_STD.exists() else None
    snp_median = np.load(SNP_MEDIAN).astype(np.float32) if SNP_MEDIAN.exists() else None
    if snp_std is not None:
        snp_std[~np.isfinite(snp_std)] = 1.0
        snp_std[snp_std <= 0] = 1.0

    train_master = pd.read_csv(args.train_master, low_memory=False).reset_index(drop=True)
    test_master = pd.read_csv(args.test_master, low_memory=False).reset_index(drop=True)
    train_df = attach_snp_rows(train_master, load_index(TRAIN_INDEX), 'train')
    test_df = attach_snp_rows(test_master, load_index(TEST_INDEX), 'test')
    if TARGET_COL not in train_df.columns:
        raise ValueError(f'training file must contain {TARGET_COL}')
    before = len(train_df)
    train_df = train_df[train_df[TARGET_COL].notna()].copy().reset_index(drop=True)
    print(f'train target non-missing rows={len(train_df)}, dropped={before-len(train_df)}', flush=True)

    y_all = train_df[TARGET_COL].to_numpy(dtype=np.float32)
    snp_rows_all = train_df['snp_row_index'].to_numpy(dtype=np.int64)

    genotype_encoding_info = inspect_genotype_encoding(
        TRAIN_MEMMAP, (n_train_hybrids, n_snps), snp_rows_all,
        max_hybrids=args.genotype_diagnostic_hybrids,
        max_snps=args.genotype_diagnostic_snps,
        seed=args.seed,
        integer_tolerance=args.genotype_integer_tolerance,
    )
    if args.dominance_mode == 'auto':
        args.resolved_dominance_mode = genotype_encoding_info['recommended_dominance_mode']
    else:
        args.resolved_dominance_mode = args.dominance_mode
    genotype_encoding_info['requested_dominance_mode'] = args.dominance_mode
    genotype_encoding_info['resolved_dominance_mode'] = args.resolved_dominance_mode
    (out_dir / 'genotype_encoding_diagnostic.json').write_text(
        json.dumps(genotype_encoding_info, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print(f"Resolved dominance mode: {args.resolved_dominance_mode}", flush=True)

    if args.pseudo_split_csv is not None:
        split_df, tune_train_idx, tune_val_idx, split_info = load_pseudo_joint_holdout_split(
            args.pseudo_split_csv, train_df
        )
    else:
        split_df, tune_train_idx, tune_val_idx, split_info = make_pseudo_joint_holdout_split(
            train_df,
            seed=args.seed,
            n_holdout_envs=args.pseudo_joint_holdout_envs,
            hybrid_fraction=args.pseudo_joint_holdout_hybrid_fraction,
            min_env_records=args.pseudo_joint_holdout_min_env_records,
            min_valid_envs=args.pseudo_joint_holdout_min_valid_envs,
            min_total_records=args.pseudo_joint_holdout_min_total_records,
            attempts=args.pseudo_joint_holdout_attempts,
        )
    split_df.to_csv(out_dir / 'pseudo_joint_holdout_split.csv', index=False)
    (out_dir / 'pseudo_joint_holdout_split_info.json').write_text(
        json.dumps(split_info, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    print('Pseudo-joint_holdout split:', json.dumps(split_info, ensure_ascii=False), flush=True)
    if args.dry_run_pseudo_split:
        print('Dry run requested; stopping after split generation.', flush=True)
        return

    block_starts, block_ends, block_chrom_ids, block_info = build_chromosome_blocks(
        SNP_INFO, n_snps=n_snps, block_size=args.block_size
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    pin_memory = device.type == 'cuda'
    print(f'device={device}', flush=True)
    if device.type == 'cuda':
        print(f'GPU={torch.cuda.get_device_name(0)}', flush=True)

    # ------------------------------------------------------------------
    # Stage A: historical pseudo-joint_holdout model selection.
    # ------------------------------------------------------------------
    tune_train_df = train_df.iloc[tune_train_idx].copy()
    tune_val_df = train_df.iloc[tune_val_idx].copy()
    tune_env_train, tune_env_val, tune_env_info = build_env_matrix(tune_train_df, tune_val_df)
    tune_y_mean = float(np.mean(y_all[tune_train_idx]))
    tune_y_std = float(np.std(y_all[tune_train_idx]))
    if not math.isfinite(tune_y_std) or tune_y_std <= 0:
        tune_y_std = 1.0

    tune_levels = sorted(set(train_df.iloc[tune_train_idx][ENV_COL].astype(str)) | set(train_df.iloc[tune_val_idx][ENV_COL].astype(str)))
    tune_env_to_id = {x: i for i, x in enumerate(tune_levels)}
    tune_train_groups = train_df.iloc[tune_train_idx][ENV_COL].astype(str).map(tune_env_to_id).to_numpy(dtype=np.int64)
    tune_val_groups = train_df.iloc[tune_val_idx][ENV_COL].astype(str).map(tune_env_to_id).to_numpy(dtype=np.int64)

    tune_train_ds = FullSNPDataset(
        TRAIN_MEMMAP, (n_train_hybrids, n_snps), snp_rows_all[tune_train_idx],
        tune_env_train, y_all[tune_train_idx], snp_mean, snp_std, snp_median,
        env_group_ids=tune_train_groups, snp_standardize=not args.no_snp_standardize,
    )
    tune_val_ds = FullSNPDataset(
        TRAIN_MEMMAP, (n_train_hybrids, n_snps), snp_rows_all[tune_val_idx],
        tune_env_val, y_all[tune_val_idx], snp_mean, snp_std, snp_median,
        env_group_ids=tune_val_groups, snp_standardize=not args.no_snp_standardize,
    )
    tune_train_loader = create_loader(
        tune_train_ds, args.batch_size, args.samples_per_env, args.seed,
        args.num_workers, pin_memory, train=True,
    )
    tune_val_loader = create_loader(
        tune_val_ds, args.batch_size, 0, args.seed,
        args.num_workers, pin_memory, train=False,
    )

    set_seed(args.seed)
    tune_model = instantiate_model(
        args, n_snps, tune_env_train.shape[1], pseudo_g_weight, pseudo_gxe_weight,
        block_starts, block_ends, block_chrom_ids, block_info['n_chromosomes'],
        snp_mean, snp_std, device,
    )
    print(f'tune model trainable parameters={sum(p.numel() for p in tune_model.parameters() if p.requires_grad):,}', flush=True)
    tune_optimizer = torch.optim.AdamW(tune_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    tune_scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    best_macro = -float('inf')
    best_epoch = 0
    bad_epochs = 0
    best_path = out_dir / 'model_pseudo_joint_holdout_best_macro_pcc.pt'
    tune_history = []
    val_env_labels = train_df.iloc[tune_val_idx][ENV_COL].astype(str).to_numpy()

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        tr_stats, tr_true, tr_pred = run_epoch_v13(
            tune_model, tune_train_loader, tune_optimizer, tune_scaler, device, True,
            tune_y_mean, tune_y_std, use_amp, args.pcc_loss_weight,
            args.within_env_weight, args.rank_weight, args.gate_l2_weight,
            args.min_group_size,
        )
        va_stats, va_true, va_pred = run_epoch_v13(
            tune_model, tune_val_loader, tune_optimizer, tune_scaler, device, False,
            tune_y_mean, tune_y_std, use_amp, 0.0, 0.0, 0.0, 0.0,
            args.min_group_size,
        )
        tr_m = regression_metrics(tr_true, tr_pred)
        va_m = regression_metrics(va_true, va_pred)
        val_epoch_df = pd.DataFrame({ENV_COL: val_env_labels, TARGET_COL: va_true, 'prediction': va_pred})
        _, val_group_summary = grouped_regression_metrics(
            val_epoch_df, TARGET_COL, 'prediction', ENV_COL
        )
        macro_pcc = float(val_group_summary['mean_pcc_across_groups'])
        macro_rmse = float(val_group_summary['mean_rmse_across_groups'])
        row = {
            'epoch': epoch,
            'train_pcc': tr_m['pcc'], 'train_rmse': tr_m['rmse'],
            'pseudo_val_pooled_pcc': va_m['pcc'], 'pseudo_val_rmse': va_m['rmse'],
            'pseudo_val_macro_pcc': macro_pcc, 'pseudo_val_macro_rmse': macro_rmse,
            'train_loss': tr_stats['loss'], 'train_gate_l2': tr_stats['gate_l2'],
            'val_alpha_mean': va_stats['alpha_mean'], 'val_alpha_std': va_stats['alpha_std'],
            'val_alpha_min': va_stats['alpha_min'], 'val_alpha_max': va_stats['alpha_max'],
            'val_dominance_scale': va_stats['dominance_scale'],
            'val_heterozygosity_scale': va_stats['heterozygosity_scale'],
            'val_global_heterozygosity': va_stats['global_heterozygosity'],
            'elapsed_sec': time.time() - ep_start,
        }
        tune_history.append(row)
        print(
            f"Tune epoch {epoch:03d} | train RMSE={tr_m['rmse']:.4f} PCC={tr_m['pcc']:.4f} | "
            f"pseudo-joint_holdout MacroPCC={macro_pcc:.4f} MacroRMSE={macro_rmse:.4f} "
            f"pooledPCC={va_m['pcc']:.4f} | alpha={va_stats['alpha_mean']:.4f}+/-{va_stats['alpha_std']:.4f} "
            f"dom={va_stats['dominance_scale']:.4f} het={va_stats['heterozygosity_scale']:.4f} | "
            f"time={row['elapsed_sec']:.1f}s",
            flush=True,
        )
        if math.isfinite(macro_pcc) and macro_pcc > best_macro:
            best_macro = macro_pcc
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                'model_state_dict': tune_model.state_dict(),
                'best_epoch': best_epoch,
                'best_pseudo_joint_holdout_macro_pcc': best_macro,
                'y_mean': tune_y_mean,
                'y_std': tune_y_std,
                'env_info': tune_env_info,
                'block_info': block_info,
                'args': vars(args),
                'architecture': 'V13_additive_dominance_heterozygosity',
            }, best_path)
            print(f'  saved pseudo-joint_holdout best model: {best_path}', flush=True)
        else:
            bad_epochs += 1
        pd.DataFrame(tune_history).to_csv(out_dir / 'pseudo_joint_holdout_training_history.csv', index=False)
        if bad_epochs >= args.patience:
            print(f'Early stopping at tune epoch {epoch}; best epoch={best_epoch}, MacroPCC={best_macro:.6f}', flush=True)
            break

    if best_epoch <= 0 or not best_path.exists():
        raise RuntimeError('No valid pseudo-joint_holdout checkpoint was saved')

    best_ckpt = torch.load(best_path, map_location=device)
    tune_model.load_state_dict(best_ckpt['model_state_dict'])
    pseudo_prediction = predict_v13(
        tune_model, tune_val_loader, device, tune_y_mean, tune_y_std, use_amp
    )
    pseudo_pred = pseudo_prediction['prediction']
    pseudo_out = tune_val_df.copy()
    pseudo_out['predicted_Yield_Mg_ha'] = pseudo_pred
    pseudo_out['gxe_scale_mean'] = pseudo_prediction['alpha_mean']
    pseudo_out['gxe_scale_std'] = pseudo_prediction['alpha_std']
    pseudo_out['gxe_scale_min'] = pseudo_prediction['alpha_min']
    pseudo_out['gxe_scale_max'] = pseudo_prediction['alpha_max']
    pseudo_out['dominance_scale'] = pseudo_prediction['dominance_scale']
    pseudo_out['heterozygosity_scale'] = pseudo_prediction['heterozygosity_scale']
    pseudo_out['global_heterozygosity'] = pseudo_prediction['global_heterozygosity']
    for chrom_idx, chrom_label in enumerate(block_info['chromosomes']):
        pseudo_out[f'heterozygosity_chr{chrom_label}'] = pseudo_prediction['chromosome_heterozygosity'][:, chrom_idx]
    pseudo_out.to_csv(out_dir / 'predictions_pseudo_joint_holdout_validation_best_macro_pcc.csv', index=False)
    pseudo_group_df, pseudo_group_summary = grouped_regression_metrics(
        pseudo_out, TARGET_COL, 'predicted_Yield_Mg_ha', ENV_COL
    )
    pseudo_group_df.to_csv(out_dir / 'pseudo_joint_holdout_validation_group_metrics.csv', index=False)
    pseudo_metrics = regression_metrics(
        pseudo_out[TARGET_COL].to_numpy(dtype=float), pseudo_pred
    )

    # ------------------------------------------------------------------
    # Stage B: refit from scratch on all historical records for the number
    # of epochs selected only by historical pseudo-joint_holdout validation.
    # ------------------------------------------------------------------
    full_env_train, full_env_test, full_env_info = build_env_matrix(train_df, test_df)
    full_y_mean = float(np.mean(y_all))
    full_y_std = float(np.std(y_all))
    if not math.isfinite(full_y_std) or full_y_std <= 0:
        full_y_std = 1.0
    all_envs = sorted(set(train_df[ENV_COL].astype(str)) | set(test_df[ENV_COL].astype(str)))
    all_env_to_id = {x: i for i, x in enumerate(all_envs)}
    full_train_groups = train_df[ENV_COL].astype(str).map(all_env_to_id).to_numpy(dtype=np.int64)
    full_test_groups = test_df[ENV_COL].astype(str).map(all_env_to_id).to_numpy(dtype=np.int64)

    full_train_ds = FullSNPDataset(
        TRAIN_MEMMAP, (n_train_hybrids, n_snps), snp_rows_all,
        full_env_train, y_all, snp_mean, snp_std, snp_median,
        env_group_ids=full_train_groups, snp_standardize=not args.no_snp_standardize,
    )
    test_y = test_df[TARGET_COL].to_numpy(dtype=np.float32) if TARGET_COL in test_df.columns else None
    full_test_ds = FullSNPDataset(
        TEST_MEMMAP, (n_test_hybrids, n_snps), test_df['snp_row_index'].to_numpy(dtype=np.int64),
        full_env_test, test_y, snp_mean, snp_std, snp_median,
        env_group_ids=full_test_groups, snp_standardize=not args.no_snp_standardize,
    )
    full_train_loader = create_loader(
        full_train_ds, args.batch_size, args.samples_per_env, args.seed + 1000,
        args.num_workers, pin_memory, train=True,
    )
    full_test_loader = create_loader(
        full_test_ds, args.batch_size, 0, args.seed,
        args.num_workers, pin_memory, train=False,
    )

    set_seed(args.seed + 1000)
    final_model = instantiate_model(
        args, n_snps, full_env_train.shape[1], full_g_weight, full_gxe_weight,
        block_starts, block_ends, block_chrom_ids, block_info['n_chromosomes'],
        snp_mean, snp_std, device,
    )
    print(f'final refit model trainable parameters={sum(p.numel() for p in final_model.parameters() if p.requires_grad):,}', flush=True)
    final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    final_scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    refit_history = []
    for epoch in range(1, best_epoch + 1):
        ep_start = time.time()
        stats, y_true, y_pred = run_epoch_v13(
            final_model, full_train_loader, final_optimizer, final_scaler, device, True,
            full_y_mean, full_y_std, use_amp, args.pcc_loss_weight,
            args.within_env_weight, args.rank_weight, args.gate_l2_weight,
            args.min_group_size,
        )
        m = regression_metrics(y_true, y_pred)
        row = {
            'epoch': epoch, 'train_pcc': m['pcc'], 'train_rmse': m['rmse'],
            'train_loss': stats['loss'], 'alpha_mean': stats['alpha_mean'],
            'alpha_std': stats['alpha_std'], 'alpha_min': stats['alpha_min'],
            'alpha_max': stats['alpha_max'],
            'dominance_scale': stats['dominance_scale'],
            'heterozygosity_scale': stats['heterozygosity_scale'],
            'global_heterozygosity': stats['global_heterozygosity'],
            'elapsed_sec': time.time() - ep_start,
        }
        refit_history.append(row)
        print(
            f"Refit epoch {epoch:03d}/{best_epoch:03d} | RMSE={m['rmse']:.4f} PCC={m['pcc']:.4f} | "
            f"alpha={stats['alpha_mean']:.4f}+/-{stats['alpha_std']:.4f} "
            f"dom={stats['dominance_scale']:.4f} het={stats['heterozygosity_scale']:.4f} | "
            f"time={row['elapsed_sec']:.1f}s",
            flush=True,
        )
        pd.DataFrame(refit_history).to_csv(out_dir / 'full_historical_refit_history.csv', index=False)

    final_model_path = out_dir / 'model_refit_pseudo_joint_holdout_selected_epoch.pt'
    torch.save({
        'model_state_dict': final_model.state_dict(),
        'selected_epoch_from_pseudo_joint_holdout': best_epoch,
        'best_pseudo_joint_holdout_macro_pcc': best_macro,
        'y_mean': full_y_mean,
        'y_std': full_y_std,
        'env_info': full_env_info,
        'block_info': block_info,
        'args': vars(args),
        'architecture': 'V13_additive_dominance_heterozygosity',
    }, final_model_path)

    test_prediction = predict_v13(
        final_model, full_test_loader, device, full_y_mean, full_y_std, use_amp
    )
    test_pred = test_prediction['prediction']
    test_out = test_df.copy()
    test_out['predicted_Yield_Mg_ha'] = test_pred
    test_out['gxe_scale_mean'] = test_prediction['alpha_mean']
    test_out['gxe_scale_std'] = test_prediction['alpha_std']
    test_out['gxe_scale_min'] = test_prediction['alpha_min']
    test_out['gxe_scale_max'] = test_prediction['alpha_max']
    test_out['dominance_scale'] = test_prediction['dominance_scale']
    test_out['heterozygosity_scale'] = test_prediction['heterozygosity_scale']
    test_out['global_heterozygosity'] = test_prediction['global_heterozygosity']
    heterozygosity_columns = ['global_heterozygosity']
    for chrom_idx, chrom_label in enumerate(block_info['chromosomes']):
        col = f'heterozygosity_chr{chrom_label}'
        test_out[col] = test_prediction['chromosome_heterozygosity'][:, chrom_idx]
        heterozygosity_columns.append(col)
    test_out['checkpoint'] = 'full_historical_refit_pseudo_joint_holdout_selected_epoch'
    primary_prediction_path = out_dir / 'predictions_test_best_macro_pcc.csv'
    test_out.to_csv(primary_prediction_path, index=False)
    test_out.to_csv(out_dir / 'predictions_test_refit_pseudo_joint_holdout_selected.csv', index=False)

    full_test_metrics = None
    full_test_group_summary = None
    if TARGET_COL in test_out.columns and test_out[TARGET_COL].notna().any():
        ok = test_out[TARGET_COL].notna()
        full_test_metrics = regression_metrics(
            test_out.loc[ok, TARGET_COL].to_numpy(dtype=float),
            test_out.loc[ok, 'predicted_Yield_Mg_ha'].to_numpy(dtype=float),
        )
        full_test_group_df, full_test_group_summary = grouped_regression_metrics(
            test_out.loc[ok].copy(), TARGET_COL, 'predicted_Yield_Mg_ha', ENV_COL
        )
        full_test_group_df.to_csv(out_dir / 'full_2022_group_metrics_refit.csv', index=False)

    gate_by_env = test_out.groupby(ENV_COL)[
        ['gxe_scale_mean', 'gxe_scale_std', 'gxe_scale_min', 'gxe_scale_max']
    ].mean().reset_index()
    gate_by_env.to_csv(out_dir / 'gxe_dynamic_scale_by_environment_refit.csv', index=False)

    heterozygosity_by_env = test_out.groupby(ENV_COL)[heterozygosity_columns].mean().reset_index()
    heterozygosity_by_env.to_csv(out_dir / 'heterozygosity_by_environment_refit.csv', index=False)
    heterozygosity_by_hybrid = test_out.groupby(HYBRID_COL)[heterozygosity_columns].first().reset_index()
    heterozygosity_by_hybrid.to_csv(out_dir / 'heterozygosity_by_hybrid_refit.csv', index=False)

    metrics = {
        'architecture': 'V13_additive_dominance_heterozygosity',
        'design': {
            'G_coefficient': 1.0,
            'base_GxE_scale': args.base_gxe_scale,
            'gate_delta': args.gate_delta,
            'allowed_GxE_scale_range': [
                args.base_gxe_scale - args.gate_delta,
                args.base_gxe_scale + args.gate_delta,
            ],
            'router_conditioning': 'environment_embedding + chromosome_block_identity',
            'additive_channel': 'standardized dosage with G-main and GxE GWAS weighting',
            'dominance_channel': {
                'enabled': not args.disable_dominance,
                'mode': args.resolved_dominance_mode,
                'unweighted_independent_block_mlp': True,
                'initial_scale': args.dominance_init_scale,
                'maximum_scale': args.dominance_max_scale,
            },
            'heterozygosity_channel': {
                'enabled': not args.disable_heterozygosity,
                'features': 'genome-wide plus one rate per chromosome',
                'initial_scale': args.heterozygosity_init_scale,
                'maximum_scale': args.heterozygosity_max_scale,
            },
            'residual_expert': False,
            'FiLM': bool(args.use_film),
        },
        'pseudo_joint_holdout_split': split_info,
        'pseudo_joint_holdout_selected_epoch': int(best_epoch),
        'best_pseudo_joint_holdout_macro_pcc': float(best_macro),
        'pseudo_joint_holdout_validation_metrics': pseudo_metrics,
        'pseudo_joint_holdout_validation_group_summary': pseudo_group_summary,
        'full_2022_metrics_supplementary_not_used_for_selection': full_test_metrics,
        'full_2022_group_summary_supplementary_not_used_for_selection': full_test_group_summary,
        'n_historical_rows_refit': int(len(train_df)),
        'n_2022_rows_predicted': int(len(test_df)),
        'n_snps': int(n_snps),
        'n_tokens': int(len(block_starts)),
        'pseudo_GWAS_priors_recomputed_on_pseudo_training_only': bool(pseudo_weight_nested),
        'pseudo_model_selection_limitation': (
            None if pseudo_weight_nested else
            'Pseudo-joint_holdout neural-network split is disjoint, but GWAS priors and SNP standardization '
            'were computed from the full historical population.'
        ),
        'g_weight_info_full': full_g_info,
        'gxe_weight_info_full': full_gxe_info,
        'g_weight_info_pseudo': pseudo_g_info,
        'gxe_weight_info_pseudo': pseudo_gxe_info,
        'snp_order_info': snp_order_info,
        'genotype_encoding_diagnostic': genotype_encoding_info,
        'block_info': block_info,
        'elapsed_total_sec': float(time.time() - start_time),
        'primary_prediction_path': str(primary_prediction_path),
        'final_model_path': str(final_model_path),
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
    }
    (out_dir / 'metrics.json').write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    (out_dir / 'env_preprocessing_pseudo_joint_holdout.json').write_text(
        json.dumps(tune_env_info, indent=2, ensure_ascii=False), encoding='utf-8'
    )
    (out_dir / 'env_preprocessing_full_refit.json').write_text(
        json.dumps(full_env_info, indent=2, ensure_ascii=False), encoding='utf-8'
    )

    print('========== V13 additive/dominance/heterozygosity finished ==========', flush=True)
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
    print(f'Primary prediction: {primary_prediction_path}', flush=True)
    print(f'Final model: {final_model_path}', flush=True)


if __name__ == '__main__':
    main()
