#!/usr/bin/env python3
"""Major 15: Rht-D1-region LD audit and candidate-SNP LD locus merging.

The script deliberately reports LD with markers in a user-defined Rht-D1 window.
It does not claim direct LD with Rht-D1 unless the marker set itself assays that
locus. Candidate rows may contain repeated SNPs (for example, one row per
SNP-environment pair); LD and locus construction use unique SNP IDs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


def pick(df: pd.DataFrame, names: list[str], required: bool = True):
    lower = {str(c).strip().lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lower:
            return lower[name.lower()]
    for col in df.columns:
        normalized = str(col).lower().replace(" ", "_")
        if any(name.lower() in normalized for name in names):
            return col
    if required:
        raise KeyError(f"Missing one of {names}; columns={list(df.columns)}")
    return None


def norm_chr(value) -> str:
    text = str(value).strip().upper()
    text = re.sub(r"^CHROMOSOME", "", text)
    text = re.sub(r"^CHR", "", text)
    return text


def load_snp_info(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    id_col = pick(df, ["snp_id", "snp", "marker_id", "marker", "rsid", "id"])
    chr_col = pick(df, ["chromosome", "chrom", "chr"])
    # FIP snp_index.csv stores physical coordinates in `start`; its Boolean
    # `position_available` flag must never be selected by fuzzy name matching.
    pos_col = pick(df, ["physical_position", "position", "pos", "bp", "start"])
    out = pd.DataFrame({
        "snp_id": df[id_col].astype(str),
        "chromosome": df[chr_col].map(norm_chr),
        "position": pd.to_numeric(df[pos_col], errors="coerce"),
    })
    out["original_index"] = np.arange(len(out), dtype=int)
    if out["snp_id"].duplicated().any():
        examples = out.loc[out["snp_id"].duplicated(), "snp_id"].head(10).tolist()
        raise ValueError(f"Duplicate SNP IDs in snp_info: {examples}")
    return out


def load_candidates(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    id_col = pick(df, ["snp_id", "snp", "marker_id", "marker", "rsid", "snp_name"])
    out = df.copy()
    out["snp_id"] = out[id_col].astype(str)
    out["candidate_row_id"] = np.arange(len(out), dtype=int)
    return out


def read_genotype(path: Path, rows: int | None, cols: int | None, dtype: str) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        x = np.load(path, mmap_mode="r")
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "allele2_dosage" in archive.files:
                key = "allele2_dosage"
            elif "genotype" in archive.files:
                key = "genotype"
            elif len(archive.files) == 1:
                key = archive.files[0]
            else:
                raise ValueError(
                    "NPZ must contain allele2_dosage or genotype; refusing to guess "
                    f"among fields={archive.files}"
                )
            x = np.asarray(archive[key])
    elif suffix in {".csv", ".tsv", ".txt"}:
        sep = "\t" if suffix in {".tsv", ".txt"} else ","
        x = pd.read_csv(path, sep=sep, low_memory=False).apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float64)
    elif suffix in {".memmap", ".bin", ".raw"}:
        if rows is None or cols is None:
            raise ValueError("Memmap input requires --genotype-rows and --genotype-cols")
        x = np.memmap(path, dtype=dtype, mode="r", shape=(rows, cols))
    else:
        raise ValueError("Genotype must be .npy, .npz, .csv, .tsv, .txt, .memmap, .bin or .raw")
    if x.ndim != 2:
        raise ValueError(f"Genotype matrix must be two-dimensional, got {x.shape}")
    return x


def pair_r2(x: np.ndarray, y: np.ndarray, min_samples: int) -> tuple[float, int]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < min_samples:
        return math.nan, n
    x = x[ok]
    y = y[ok]
    x = x - x.mean()
    y = y - y.mean()
    denominator = math.sqrt(float(x @ x) * float(y @ y))
    if not math.isfinite(denominator) or denominator <= 0:
        return math.nan, n
    correlation = float((x @ y) / denominator)
    return correlation * correlation, n


def columns_for(genotype: np.ndarray, indices: list[int]) -> dict[int, np.ndarray]:
    # Load only markers needed for the audit rather than densifying the genome.
    return {index: np.asarray(genotype[:, index], dtype=np.float64) for index in indices}


def candidate_snps(candidates: pd.DataFrame, info: pd.DataFrame) -> pd.DataFrame:
    merged = candidates.merge(info, on="snp_id", how="left", validate="many_to_one")
    missing = merged.loc[merged["original_index"].isna(), "snp_id"].drop_duplicates().tolist()
    if missing:
        raise ValueError(f"Candidate SNPs absent from snp_info, first 20={missing[:20]}")
    merged["original_index"] = merged["original_index"].astype(int)
    if merged["position"].isna().any():
        bad = merged.loc[merged["position"].isna(), "snp_id"].drop_duplicates().tolist()
        raise ValueError(f"Candidate SNPs without physical positions, first 20={bad[:20]}")
    # One record per SNP for graph construction. Original candidate rows are restored later.
    return merged.sort_values("candidate_row_id").drop_duplicates("snp_id").reset_index(drop=True)


def build_candidate_pair_ld(
    snps: pd.DataFrame, genotype: np.ndarray, min_samples: int
) -> pd.DataFrame:
    needed = sorted(snps["original_index"].astype(int).tolist())
    values = columns_for(genotype, needed)
    records = []
    by_chr = {chrom: part for chrom, part in snps.groupby("chromosome", sort=False)}
    for chrom, part in by_chr.items():
        for a, b in itertools.combinations(part.itertuples(), 2):
            r2, n = pair_r2(
                values[int(a.original_index)], values[int(b.original_index)], min_samples
            )
            records.append({
                "snp_1": a.snp_id,
                "snp_2": b.snp_id,
                "chromosome": chrom,
                "position_1": float(a.position),
                "position_2": float(b.position),
                "distance_bp": abs(float(a.position) - float(b.position)),
                "r2": r2,
                "n_genotype_samples": n,
            })
    return pd.DataFrame.from_records(records, columns=[
        "snp_1", "snp_2", "chromosome", "position_1", "position_2",
        "distance_bp", "r2", "n_genotype_samples",
    ])


def build_rht_ld(
    snps: pd.DataFrame,
    info: pd.DataFrame,
    genotype: np.ndarray,
    chromosome: str,
    rht_position: float,
    rht_window_bp: float,
    region_start_bp: float,
    region_end_bp: float,
    min_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    chrom = norm_chr(chromosome)
    chr_info = info.loc[info["chromosome"].eq(chrom) & info["position"].notna()].copy()
    rht_lo = rht_position - rht_window_bp
    rht_hi = rht_position + rht_window_bp
    rht_markers = chr_info.loc[chr_info["position"].between(rht_lo, rht_hi)].copy()
    broad = snps.loc[
        snps["chromosome"].eq(chrom)
        & snps["position"].between(region_start_bp, region_end_bp)
    ].copy()
    left = chr_info.loc[chr_info["position"] < rht_position].sort_values("position").tail(1)
    right = chr_info.loc[chr_info["position"] > rht_position].sort_values("position").head(1)
    flanking = pd.concat([left, right], ignore_index=True).drop_duplicates("snp_id")

    needed = set(broad["original_index"].astype(int))
    needed.update(rht_markers["original_index"].astype(int))
    needed.update(flanking["original_index"].astype(int))
    values = columns_for(genotype, sorted(needed))
    records = []
    for candidate in broad.itertuples():
        x = values[int(candidate.original_index)]
        for marker in rht_markers.itertuples():
            r2, n = pair_r2(x, values[int(marker.original_index)], min_samples)
            records.append({
                "candidate_snp": candidate.snp_id,
                "candidate_position": float(candidate.position),
                "rht_window_snp": marker.snp_id,
                "rht_window_position": float(marker.position),
                "r2": r2,
                "n_genotype_samples": n,
                "candidate_equals_window_marker": candidate.snp_id == marker.snp_id,
            })
    pair_columns = [
        "candidate_snp", "candidate_position", "rht_window_snp", "rht_window_position",
        "r2", "n_genotype_samples", "candidate_equals_window_marker",
    ]
    pairs = pd.DataFrame.from_records(records, columns=pair_columns)

    # Immediate flanking-marker LD is reported separately from the full Rht window.
    flank_records = []
    for candidate in broad.itertuples():
        x = values[int(candidate.original_index)]
        for marker in flanking.itertuples():
            r2, n = pair_r2(x, values[int(marker.original_index)], min_samples)
            flank_records.append({
                "candidate_snp": candidate.snp_id,
                "flanking_snp": marker.snp_id,
                "flanking_position": float(marker.position),
                "side": "left" if marker.position < rht_position else "right",
                "r2": r2,
                "n_genotype_samples": n,
            })
    flank_columns = [
        "candidate_snp", "flanking_snp", "flanking_position", "side", "r2",
        "n_genotype_samples",
    ]
    flank_pairs = pd.DataFrame.from_records(flank_records, columns=flank_columns)

    summary = snps[["snp_id", "chromosome", "position"]].copy()
    summary["in_rht_broad_region"] = summary["snp_id"].isin(set(broad["snp_id"]))
    summary["within_rht_window"] = (
        summary["chromosome"].eq(chrom) & summary["position"].between(rht_lo, rht_hi)
    )
    if not pairs.empty:
        best_idx = pairs.groupby("candidate_snp")["r2"].idxmax()
        best = pairs.loc[best_idx].set_index("candidate_snp")
        summary["rht_window_max_r2"] = summary["snp_id"].map(best["r2"])
        summary["rht_window_best_snp"] = summary["snp_id"].map(best["rht_window_snp"])
        summary["rht_window_best_position"] = summary["snp_id"].map(best["rht_window_position"])
    else:
        summary["rht_window_max_r2"] = np.nan
        summary["rht_window_best_snp"] = pd.NA
        summary["rht_window_best_position"] = np.nan
    for side in ("left", "right"):
        if not flank_pairs.empty:
            part = flank_pairs.loc[flank_pairs["side"].eq(side)].set_index("candidate_snp")
            summary[f"nearest_{side}_flanking_snp"] = summary["snp_id"].map(part["flanking_snp"])
            summary[f"nearest_{side}_flanking_r2"] = summary["snp_id"].map(part["r2"])
        else:
            summary[f"nearest_{side}_flanking_snp"] = pd.NA
            summary[f"nearest_{side}_flanking_r2"] = np.nan
    metadata = {
        "rht_chromosome": chrom,
        "rht_position": rht_position,
        "rht_window_start": rht_lo,
        "rht_window_end": rht_hi,
        "broad_region_start": region_start_bp,
        "broad_region_end": region_end_bp,
        "n_rht_window_markers": int(len(rht_markers)),
        "n_immediate_flanking_markers": int(len(flanking)),
        "n_candidates_in_broad_region": int(len(broad)),
        "rht_ld_computable": bool(len(rht_markers) and len(broad)),
    }
    return pairs, summary, {"flanking_pairs": flank_pairs, **metadata}


class UnionFind:
    def __init__(self, items):
        self.parent = {item: item for item in items}

    def find(self, item):
        parent = self.parent[item]
        if parent != item:
            self.parent[item] = self.find(parent)
        return self.parent[item]

    def union(self, a, b):
        a = self.find(a)
        b = self.find(b)
        if a != b:
            self.parent[b] = a


def assign_loci(
    snps: pd.DataFrame,
    pair_ld: pd.DataFrame,
    rht_summary: pd.DataFrame,
    threshold: float,
    score_column: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = snps.copy()
    work["candidate_order"] = np.arange(len(work))
    if score_column:
        if score_column not in work.columns:
            raise KeyError(f"Score column {score_column!r} not found in candidates")
        work["_lead_score"] = pd.to_numeric(work[score_column], errors="coerce")
    else:
        work["_lead_score"] = np.nan
    uf = UnionFind(work["snp_id"].tolist())
    if not pair_ld.empty:
        linked = pair_ld.loc[pair_ld["r2"].ge(threshold)]
        for row in linked.itertuples():
            uf.union(row.snp_1, row.snp_2)
    work["_component"] = work["snp_id"].map(lambda x: uf.find(x))

    # The highest-scoring member is the lead; candidate order is the deterministic tie-break.
    ordered = work.sort_values(
        ["_component", "_lead_score", "candidate_order"],
        ascending=[True, False, True],
        na_position="last",
    )
    lead_map = ordered.drop_duplicates("_component").set_index("_component")["snp_id"]
    work["lead_snp"] = work["_component"].map(lead_map)
    lead_positions = work.set_index("snp_id")["position"]
    lead_chr = work.set_index("snp_id")["chromosome"]
    component_order = work.drop_duplicates("_component").copy()
    component_order["_lead_chr"] = component_order["lead_snp"].map(lead_chr)
    component_order["_lead_pos"] = component_order["lead_snp"].map(lead_positions)
    component_order = component_order.sort_values(["_lead_chr", "_lead_pos", "lead_snp"])
    locus_map = {
        component: f"L{index:03d}"
        for index, component in enumerate(component_order["_component"], start=1)
    }
    work["ld_locus"] = work["_component"].map(locus_map)

    rht_columns = [c for c in rht_summary.columns if c not in {"chromosome", "position"}]
    work = work.merge(rht_summary[rht_columns], on="snp_id", how="left", validate="one_to_one")
    rows = []
    for locus, part in work.groupby("ld_locus", sort=True):
        positions = part["position"].astype(float)
        environment_col = next((c for c in ["environment_feature", "environment", "feature"] if c in part), None)
        rows.append({
            "ld_locus": locus,
            "lead_snp": part["lead_snp"].iloc[0],
            "chromosome": part["chromosome"].iloc[0],
            "locus_start_bp": float(positions.min()),
            "locus_end_bp": float(positions.max()),
            "locus_span_bp": float(positions.max() - positions.min()),
            "n_markers": int(part["snp_id"].nunique()),
            "member_snps": ";".join(part.sort_values("position")["snp_id"].tolist()),
            "member_genes": ";".join(sorted(set(part["gene"].dropna().astype(str)))) if "gene" in part else "",
            "environment_features": ";".join(sorted(set(part[environment_col].dropna().astype(str)))) if environment_col else "",
            "overlaps_rht_window": bool(part["within_rht_window"].any()),
            "max_rht_window_r2": float(part["rht_window_max_r2"].max()),
            "rht_high_ld": bool(part["rht_window_max_r2"].ge(threshold).any()),
        })
    loci = pd.DataFrame(rows)
    keep = [c for c in work.columns if c not in {"_component", "_lead_score", "candidate_order"}]
    return work[keep], loci


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--snp-info", type=Path, required=True)
    parser.add_argument("--genotype", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--rht-chromosome", default="4D")
    parser.add_argument("--rht-position", type=float, required=True,
                        help="Rht-D1 coordinate in the SAME reference build as snp_info")
    parser.add_argument("--rht-window-kb", type=float, default=1000.0,
                        help="Window on each side of Rht-D1 used to select regional markers")
    parser.add_argument("--region-start-mb", type=float, default=1.2)
    parser.add_argument("--region-end-mb", type=float, default=26.0)
    parser.add_argument("--r2-threshold", type=float, default=0.8)
    parser.add_argument("--min-genotype-samples", type=int, default=10)
    parser.add_argument("--score-column", default=None,
                        help="Optional attribution-score column used to choose each locus lead SNP")
    parser.add_argument("--large-locus-span-mb", type=float, default=5.0,
                        help="Audit warning threshold; does not split LD components")
    parser.add_argument("--genotype-rows", type=int)
    parser.add_argument("--genotype-cols", type=int)
    parser.add_argument("--genotype-dtype", default="float32")
    return parser.parse_args()


def main():
    args = parse_args()
    if not 0 <= args.r2_threshold <= 1:
        raise ValueError("r2 threshold must be between 0 and 1")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidates = load_candidates(args.candidates)
    info = load_snp_info(args.snp_info)
    genotype = read_genotype(
        args.genotype, args.genotype_rows, args.genotype_cols, args.genotype_dtype
    )
    if genotype.shape[1] != len(info):
        raise ValueError(
            f"Genotype columns={genotype.shape[1]} but snp_info rows={len(info)}"
        )
    snps = candidate_snps(candidates, info)
    pair_ld = build_candidate_pair_ld(snps, genotype, args.min_genotype_samples)
    rht_pairs, rht_summary, rht_meta = build_rht_ld(
        snps, info, genotype, args.rht_chromosome, args.rht_position,
        args.rht_window_kb * 1000.0, args.region_start_mb * 1e6,
        args.region_end_mb * 1e6, args.min_genotype_samples,
    )
    assigned, loci = assign_loci(
        snps, pair_ld, rht_summary, args.r2_threshold, args.score_column
    )
    # Restore every original row, including repeated SNP-environment candidates.
    assignment_columns = [
        "snp_id", "original_index", "chromosome", "position", "ld_locus", "lead_snp",
        "in_rht_broad_region", "within_rht_window", "rht_window_max_r2",
        "rht_window_best_snp", "rht_window_best_position",
        "nearest_left_flanking_snp", "nearest_left_flanking_r2",
        "nearest_right_flanking_snp", "nearest_right_flanking_r2",
    ]
    final = candidates.merge(
        assigned[assignment_columns], on="snp_id", how="left", validate="many_to_one"
    ).sort_values("candidate_row_id")

    pair_ld.to_csv(args.output_dir / "candidate_pairwise_ld.csv", index=False)
    rht_pairs.to_csv(args.output_dir / "candidate_to_rht_window_ld.csv", index=False)
    rht_meta["flanking_pairs"].to_csv(
        args.output_dir / "candidate_to_immediate_flanking_ld.csv", index=False
    )
    final.to_csv(args.output_dir / "candidates_with_ld_loci.csv", index=False)
    loci.to_csv(args.output_dir / "ld_locus_summary.csv", index=False)
    large = loci.loc[loci["locus_span_bp"] > args.large_locus_span_mb * 1e6]
    large[["ld_locus", "chromosome", "locus_span_bp", "member_snps"]].to_csv(
        args.output_dir / "large_locus_review.csv", index=False
    )
    audit = {
        "status": "COMPLETE",
        "candidate_rows": int(len(candidates)),
        "unique_candidate_snps": int(len(snps)),
        "ld_locus_count": int(len(loci)),
        "rht_high_ld_locus_count": int(loci["rht_high_ld"].sum()),
        "large_locus_review_count": int(len(large)),
        "genotype_shape": list(genotype.shape),
        "r2_threshold": args.r2_threshold,
        "min_genotype_samples": args.min_genotype_samples,
        "score_column": args.score_column,
        "important_interpretation_rule": (
            "LD is with assayed markers in the Rht-D1 window; do not call it direct "
            "Rht-D1 LD unless the causal/genic variant itself was assayed."
        ),
        **{k: v for k, v in rht_meta.items() if k != "flanking_pairs"},
        "inputs": {
            "candidates": str(args.candidates.resolve()),
            "snp_info": str(args.snp_info.resolve()),
            "genotype": str(args.genotype.resolve()),
        },
    }
    (args.output_dir / "ld_locus_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
