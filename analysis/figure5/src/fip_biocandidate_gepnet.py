#!/usr/bin/env python3
"""Annotate strict-v20 FIP HSSI cells and lock five literature-supported pairs.

This module is deliberately downstream of the locked HSSI analysis.  It never
changes model training, GradientSHAP, Integrated Hessians, bootstrap frequency,
or global-label permutation p-values.

Workflow
--------
1. ``shortlist`` validates v20, maps markers to an assembly-matched wheat gene
   annotation, computes dosage QC, and writes a diverse 12--15-pair review set.
2. ``literature`` optionally queries Europe PMC and writes search results only.
   Search hits are *not* treated as verified biological evidence.
3. A reviewer completes ``literature_evidence_template.csv``.
4. ``lock`` accepts only verified A/B evidence, exact gene overlaps, adequate
   dosage support and nonredundant loci, then freezes exactly five pairs.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

REVISION = "2026-09-01-fip-biocandidate-dml-gepnet"
V20_REVISION = "2026-09-01-fip-top1-stable99-p001-hssi-v20"
V20_BRANCH = "all_snp_factor_hssi_global_label_top1_stable99_v20"
OUTPUT_NAME = "biocandidate_dml_gepnet"
DEFAULT_ASSEMBLY = "IWGSC_RefSeq_v1.0"
DEFAULT_DOSAGE_NPZ = Path("external_inputs/wheat_preparation/server_ready/genotype_mapped_only/genotype_allele2_count.npz")
EXPECTED_HSSI = {
    "strength_n_cells": 8912,
    "bootstrap_replicates": 100,
    "permutation_replicates": 100,
    "stability_minimum_count": "at least 99 of 100 bootstrap replicates",
    "p_lt_0_01_max_null_exceedances": 0,
}

FACTOR_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "temperature_heat_frost",
        ("temperature", "heat", "frost", "gdd"),
        ("heat", "temperature", "thermal", "cold", "frost", "chilling", "vernal", "hsp", "heat shock"),
    ),
    (
        "water_humidity_drought",
        ("humidity", "precipitation", "wet"),
        ("water", "humidity", "drought", "dehydrat", "aba", "abscisic", "aquaporin", "osmotic", "stomata"),
    ),
    (
        "light_radiation_photosynthesis",
        ("irradiance", "solar", "radiation"),
        ("light", "radiation", "photosynth", "chlorophyll", "photoperiod", "phytochrome", "circadian"),
    ),
    (
        "season_development_growth",
        ("season_days",),
        ("growth", "height", "development", "flower", "heading", "maturity", "cell elongation", "gibberellin", "auxin"),
    ),
)
GENERAL_GROWTH_TERMS = (
    "growth", "height", "development", "biomass", "yield", "cell elongation",
    "meristem", "gibberellin", "auxin", "brassinosteroid", "tillering",
)


def out_dir(root: Path) -> Path:
    return root / "results/fip_hgr" / OUTPUT_NAME


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frame_sha256(frame: pd.DataFrame, columns: Iterable[str]) -> str:
    text = frame.loc[:, list(columns)].to_csv(index=False, lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_chrom(value: Any) -> str:
    text = str(value).strip()
    if text.lower().startswith("chr"):
        text = text[3:]
    text = text.replace("chromosome", "").replace(" ", "")
    return text.upper()


def _first_column(frame: pd.DataFrame, names: Iterable[str], required: bool = True) -> str | None:
    direct = {str(c): str(c) for c in frame.columns}
    lower = {str(c).lower(): str(c) for c in frame.columns}
    for name in names:
        if name in direct:
            return direct[name]
        if name.lower() in lower:
            return lower[name.lower()]
    if required:
        raise ValueError(f"none of columns {list(names)} found; columns={list(frame.columns)}")
    return None


def _read_table(path: Path) -> pd.DataFrame:
    suffix = "".join(path.suffixes).lower()
    compression = "gzip" if suffix.endswith(".gz") else "infer"
    sep = "\t" if any(x in suffix for x in (".tsv", ".tdt", ".gff")) else None
    return pd.read_csv(path, sep=sep, engine="python", compression=compression, low_memory=False)


def _parse_gff_attributes(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in str(text).strip().split(";"):
        if not item:
            continue
        if "=" in item:
            key, value = item.split("=", 1)
        elif " " in item:
            key, value = item.split(" ", 1)
        else:
            continue
        result[key.strip()] = urllib.parse.unquote(value.strip().strip('"'))
    return result


def read_gene_annotation(path: Path, assembly: str) -> pd.DataFrame:
    """Read GFF3/GTF or a normalized interval table."""
    suffix = "".join(path.suffixes).lower()
    if ".gff" in suffix or ".gtf" in suffix:
        opener = gzip.open if suffix.endswith(".gz") else open
        rows: list[dict[str, Any]] = []
        with opener(path, "rt", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line or line.startswith("#"):
                    continue
                fields = line.rstrip("\n").split("\t")
                if len(fields) != 9 or fields[2].lower() not in {"gene", "pseudogene"}:
                    continue
                attrs = _parse_gff_attributes(fields[8])
                rows.append({
                    "gene_chrom": normalize_chrom(fields[0]),
                    "gene_start": int(fields[3]),
                    "gene_end": int(fields[4]),
                    "gene_strand": fields[6],
                    "gene_id": attrs.get("ID") or attrs.get("gene_id") or attrs.get("Name") or "",
                    "gene_name": attrs.get("Name") or attrs.get("gene_name") or attrs.get("gene") or "",
                    "gene_description": attrs.get("description") or attrs.get("Note") or attrs.get("product") or "",
                    "gene_biotype": attrs.get("biotype") or attrs.get("gene_biotype") or "",
                })
        frame = pd.DataFrame(rows)
    else:
        raw = _read_table(path)
        chrom = _first_column(raw, ["chrom", "chr", "chromosome", "seqid", "gene_chrom"])
        start = _first_column(raw, ["start", "gene_start", "begin"])
        end = _first_column(raw, ["end", "gene_end", "stop"])
        gid = _first_column(raw, ["gene_id", "id", "gene", "locus_id"])
        name = _first_column(raw, ["gene_name", "name", "symbol"], required=False)
        desc = _first_column(raw, ["gene_description", "description", "annotation", "product"], required=False)
        strand = _first_column(raw, ["strand", "gene_strand"], required=False)
        biotype = _first_column(raw, ["gene_biotype", "biotype", "type"], required=False)
        frame = pd.DataFrame({
            "gene_chrom": raw[chrom].map(normalize_chrom),
            "gene_start": pd.to_numeric(raw[start], errors="coerce"),
            "gene_end": pd.to_numeric(raw[end], errors="coerce"),
            "gene_id": raw[gid].astype(str),
            "gene_name": raw[name].astype(str) if name else "",
            "gene_description": raw[desc].astype(str) if desc else "",
            "gene_strand": raw[strand].astype(str) if strand else "",
            "gene_biotype": raw[biotype].astype(str) if biotype else "",
        })
    if frame.empty:
        raise ValueError(f"no gene intervals parsed from {path}")
    frame["gene_start"] = pd.to_numeric(frame["gene_start"], errors="coerce")
    frame["gene_end"] = pd.to_numeric(frame["gene_end"], errors="coerce")
    frame = frame.dropna(subset=["gene_start", "gene_end"]).copy()
    frame[["gene_start", "gene_end"]] = frame[["gene_start", "gene_end"]].astype(np.int64)
    swap = frame["gene_start"] > frame["gene_end"]
    frame.loc[swap, ["gene_start", "gene_end"]] = frame.loc[swap, ["gene_end", "gene_start"]].to_numpy()
    frame["gene_assembly"] = str(assembly)
    frame = frame.drop_duplicates(["gene_chrom", "gene_start", "gene_end", "gene_id"])
    return frame.reset_index(drop=True)


def read_marker_map(path: Path, assembly: str) -> pd.DataFrame:
    raw = _read_table(path)
    marker = _first_column(raw, ["marker_id", "marker_name", "marker_name_full", "snp_id", "name", "SNP"])
    chrom = _first_column(raw, ["chrom", "chr", "chromosome", "mapped_chr"])
    pos = _first_column(raw, ["pos", "position", "start", "physical_position", "bp"])
    frame = pd.DataFrame({
        "marker_id_map": raw[marker].astype(str).str.strip(),
        "map_chrom": raw[chrom].map(normalize_chrom),
        "map_pos": pd.to_numeric(raw[pos], errors="coerce"),
    }).dropna(subset=["map_pos"])
    frame["map_pos"] = frame["map_pos"].astype(np.int64)
    frame["marker_assembly"] = str(assembly)
    duplicate = frame.groupby("marker_id_map")["map_chrom"].nunique()
    ambiguous = set(duplicate[duplicate > 1].index)
    frame = frame.loc[~frame["marker_id_map"].isin(ambiguous)]
    return frame.drop_duplicates("marker_id_map").reset_index(drop=True)


def validate_v20(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    branch = root / "results/fip_hgr" / V20_BRANCH
    audit_path = branch / "HSSI_audit.json"
    candidate_path = branch / "HSSI_candidates.csv"
    if not audit_path.is_file() or not candidate_path.is_file():
        raise FileNotFoundError(
            "strict v20 output missing; run scripts/submit_fip_stable99_hssi.sh first"
        )
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("revision") != V20_REVISION or audit.get("status") != "PASS":
        raise ValueError("strict v20 audit revision/status changed")
    for key, value in EXPECTED_HSSI.items():
        if audit.get(key) != value:
            raise ValueError(f"strict v20 contract changed: {key}={audit.get(key)!r}, expected={value!r}")
    candidates = pd.read_csv(candidate_path, low_memory=False)
    if len(candidates) != int(audit.get("n_candidates", -1)):
        raise ValueError("v20 candidate row count does not match audit")
    if candidates.empty:
        raise ValueError("v20 has zero strict HSSI candidates; biological/DML selection cannot proceed")
    required = {
        "flat_index", "snp_index", "environment_factor", "material_mean_abs_ih",
        "bootstrap_frequency", "global_label_permutation_p", "pass_all",
    }
    missing = required - set(candidates.columns)
    if missing:
        raise ValueError(f"v20 candidate table lacks {sorted(missing)}")
    if not candidates["pass_all"].astype(str).str.lower().eq("true").all():
        raise ValueError("v20 candidate table contains non-passing cells")
    return candidates, audit


def factor_family(name: str) -> tuple[str, tuple[str, ...]]:
    lower = str(name).lower()
    for family, factor_terms, gene_terms in FACTOR_RULES:
        if any(term in lower for term in factor_terms):
            return family, gene_terms
    return "other_environment", GENERAL_GROWTH_TERMS


def _marker_label_column(frame: pd.DataFrame) -> str:
    for name in ("marker_id", "marker_name_full", "marker_metadata", "snp_id"):
        if name in frame.columns:
            return name
    raise ValueError("candidate table contains no marker identifier")


def resolve_candidate_positions(
    candidates: pd.DataFrame,
    marker_map: pd.DataFrame | None,
    marker_assembly: str,
) -> pd.DataFrame:
    frame = candidates.copy()
    label = _marker_label_column(frame)
    frame["resolved_marker_id"] = frame[label].astype(str).str.strip()
    chrom_col = _first_column(frame, ["chrom", "chr", "chromosome"], required=False)
    pos_col = _first_column(frame, ["start", "pos", "position", "marker_position"], required=False)
    frame["resolved_chrom"] = frame[chrom_col].map(normalize_chrom) if chrom_col else ""
    frame["resolved_pos"] = pd.to_numeric(frame[pos_col], errors="coerce") if pos_col else np.nan
    valid_existing = frame["resolved_pos"].notna() & frame["resolved_pos"].gt(0) & frame["resolved_chrom"].ne("")
    frame["coordinate_source"] = np.where(valid_existing, "v20_snp_metadata", "unresolved")
    if marker_map is not None:
        frame = frame.merge(
            marker_map[["marker_id_map", "map_chrom", "map_pos"]],
            left_on="resolved_marker_id", right_on="marker_id_map", how="left", validate="many_to_one",
        )
        use_map = ~valid_existing & frame["map_pos"].notna()
        frame.loc[use_map, "resolved_chrom"] = frame.loc[use_map, "map_chrom"]
        frame.loc[use_map, "resolved_pos"] = frame.loc[use_map, "map_pos"]
        frame.loc[use_map, "coordinate_source"] = "external_marker_map"
        both = valid_existing & frame["map_pos"].notna()
        mismatch = both & (
            frame["resolved_chrom"].ne(frame["map_chrom"])
            | frame["resolved_pos"].astype(float).sub(frame["map_pos"].astype(float)).abs().gt(1)
        )
        if mismatch.any():
            examples = frame.loc[mismatch, ["resolved_marker_id", "resolved_chrom", "resolved_pos", "map_chrom", "map_pos"]].head(8)
            raise ValueError(f"candidate and external marker coordinates disagree:\n{examples}")
    frame["marker_assembly"] = str(marker_assembly)
    return frame


def annotate_genes(candidates: pd.DataFrame, genes: pd.DataFrame, nearest_bp: int) -> pd.DataFrame:
    by_chrom = {name: group.sort_values("gene_start") for name, group in genes.groupby("gene_chrom")}
    rows: list[dict[str, Any]] = []
    for _, candidate in candidates.iterrows():
        base = candidate.to_dict()
        chrom = normalize_chrom(base.get("resolved_chrom", ""))
        pos = pd.to_numeric(pd.Series([base.get("resolved_pos")]), errors="coerce").iloc[0]
        if not chrom or pd.isna(pos) or chrom not in by_chrom:
            rows.append({**base, "gene_relation": "unmapped", "distance_to_gene_bp": np.nan,
                         "gene_id": "", "gene_name": "", "gene_description": ""})
            continue
        pos_i = int(pos)
        g = by_chrom[chrom]
        overlap = g.loc[(g["gene_start"] <= pos_i) & (g["gene_end"] >= pos_i)]
        if not overlap.empty:
            for _, gene in overlap.iterrows():
                rows.append({**base, **gene.to_dict(), "gene_relation": "exact_overlap", "distance_to_gene_bp": 0})
            continue
        distance = np.minimum((g["gene_start"] - pos_i).abs(), (g["gene_end"] - pos_i).abs())
        nearest_i = distance.idxmin()
        nearest = g.loc[nearest_i]
        d = int(distance.loc[nearest_i])
        if d <= int(nearest_bp):
            relation = "nearest_within_100kb" if d <= 100_000 else "nearest_100kb_to_1Mb"
            rows.append({**base, **nearest.to_dict(), "gene_relation": relation, "distance_to_gene_bp": d})
        else:
            rows.append({**base, "gene_relation": "no_gene_within_window", "distance_to_gene_bp": d,
                         "gene_id": "", "gene_name": "", "gene_description": ""})
    return pd.DataFrame(rows)


def dosage_qc(root: Path, snp_indices: Iterable[int], dosage_path: Path | None) -> pd.DataFrame:
    path = dosage_path
    if path is None:
        audit_path = root / "data/fip_hgr_full/prepare_audit.json"
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            path = Path(audit.get("dosage", {}).get("path", ""))
    if path is None or not path.is_file():
        path = root / DEFAULT_DOSAGE_NPZ
    if not path.is_file():
        raise FileNotFoundError(
            "raw dosage NPZ is unavailable; pass --dosage-npz or run preparation first"
        )
    with np.load(path, allow_pickle=False) as archive:
        dosage = np.asarray(archive["allele2_dosage"], dtype=np.float32)
    unique = np.unique(np.asarray(list(snp_indices), dtype=np.int64))
    if np.any((unique < 0) | (unique >= dosage.shape[1])):
        raise IndexError("candidate snp_index outside dosage matrix")
    rows = []
    for index in unique:
        x = dosage[:, index]
        observed = x[np.isfinite(x)]
        rounded = np.rint(observed).astype(int)
        counts = np.bincount(np.clip(rounded, 0, 2), minlength=3)
        af = float(observed.mean() / 2.0) if len(observed) else np.nan
        rows.append({
            "snp_index": int(index),
            "dosage_call_rate": float(len(observed) / len(x)),
            "allele2_frequency": af,
            "maf": float(min(af, 1.0 - af)) if np.isfinite(af) else np.nan,
            "dosage_0_count_qc": int(counts[0]),
            "dosage_1_count_qc": int(counts[1]),
            "dosage_2_count_qc": int(counts[2]),
            "minor_homozygote_count": int(min(counts[0], counts[2])),
        })
    return pd.DataFrame(rows)


def score_annotation(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    families, keyword_scores, matched_terms = [], [], []
    for _, row in result.iterrows():
        family, terms = factor_family(str(row["environment_factor"]))
        text = " ".join(str(row.get(key, "")) for key in ("gene_id", "gene_name", "gene_description")).lower()
        hits = sorted({term for term in tuple(terms) + GENERAL_GROWTH_TERMS if term in text})
        families.append(family)
        keyword_scores.append(len(hits))
        matched_terms.append(";".join(hits))
    result["environment_family"] = families
    result["annotation_keyword_score"] = keyword_scores
    result["annotation_keyword_terms"] = matched_terms
    result["annotation_keyword_only_not_evidence"] = True
    relation_score = result["gene_relation"].map({"exact_overlap": 4, "nearest_within_100kb": 2, "nearest_100kb_to_1Mb": 1}).fillna(0)
    strength = pd.to_numeric(result["material_mean_abs_ih"], errors="coerce").rank(pct=True).fillna(0)
    stability = pd.to_numeric(result["bootstrap_frequency"], errors="coerce").fillna(0)
    result["shortlist_score"] = relation_score + np.minimum(result["annotation_keyword_score"], 4) + strength + stability
    result["literature_query"] = result.apply(
        lambda row: build_literature_query(row), axis=1,
    )
    return result


def build_literature_query(row: pd.Series) -> str:
    gene = str(row.get("gene_name") or row.get("gene_id") or "").strip()
    marker = str(row.get("resolved_marker_id", "")).strip()
    family = str(row.get("environment_family", "environment")).replace("_", " ")
    entity = gene if gene and gene.lower() != "nan" else marker
    return f'({entity}) AND (wheat OR "Triticum aestivum") AND ({family}) AND (growth OR height OR development)'


def diverse_shortlist(frame: pd.DataFrame, n: int) -> pd.DataFrame:
    eligible = frame.loc[
        frame["gene_relation"].eq("exact_overlap")
        & pd.to_numeric(frame["maf"], errors="coerce").ge(0.05)
        & pd.to_numeric(frame["dosage_call_rate"], errors="coerce").ge(0.90)
        & pd.to_numeric(frame["minor_homozygote_count"], errors="coerce").ge(5)
    ].copy()
    # One row per HSSI pair: retain its best overlapping gene for review.
    eligible = eligible.sort_values(
        ["flat_index", "annotation_keyword_score", "shortlist_score", "gene_id"],
        ascending=[True, False, False, True],
    ).drop_duplicates("flat_index")
    eligible = eligible.sort_values(
        ["shortlist_score", "material_mean_abs_ih", "bootstrap_frequency", "flat_index"],
        ascending=[False, False, False, True],
    )
    selected: list[int] = []
    family_count: defaultdict[str, int] = defaultdict(int)
    used_markers: set[str] = set()
    for idx, row in eligible.iterrows():
        family = str(row["environment_family"])
        marker = str(row["resolved_marker_id"])
        if marker in used_markers or family_count[family] >= 4:
            continue
        selected.append(idx)
        used_markers.add(marker)
        family_count[family] += 1
        if len(selected) >= int(n):
            break
    if len(selected) < min(5, int(n)):
        raise RuntimeError(
            f"only {len(selected)} exact-overlap, dosage-supported, diverse pairs are available; "
            "do not weaken criteria silently"
        )
    result = eligible.loc[selected].copy().reset_index(drop=True)
    result.insert(0, "review_rank", np.arange(1, len(result) + 1))
    result.insert(1, "pair_id", result["flat_index"].map(lambda value: f"FIP_HGR_{int(value)}"))
    return result


def evidence_template(shortlist: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "pair_id", "review_rank", "flat_index", "resolved_marker_id", "resolved_chrom", "resolved_pos",
        "gene_id", "gene_name", "gene_relation", "environment_factor", "environment_family", "literature_query",
    ]
    result = shortlist[keep].copy()
    result["verified"] = False
    result["evidence_grade"] = ""
    result["support_type"] = ""
    result["pmid"] = ""
    result["pmcid"] = ""
    result["doi"] = ""
    result["article_title"] = ""
    result["evidence_summary"] = ""
    result["same_gene_supported"] = False
    result["same_environment_family_supported"] = False
    result["growth_or_height_supported"] = False
    result["reviewer"] = ""
    result["review_date"] = ""
    return result


def mode_shortlist(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    if str(args.marker_assembly) != str(args.gene_assembly):
        raise ValueError("marker and gene assembly must match exactly; liftover is not performed")
    candidates, audit = validate_v20(root)
    genes = read_gene_annotation(args.gene_annotation, args.gene_assembly)
    marker_map = read_marker_map(args.marker_map, args.marker_assembly) if args.marker_map else None
    positioned = resolve_candidate_positions(candidates, marker_map, args.marker_assembly)
    annotated = annotate_genes(positioned, genes, args.nearest_bp)
    qc = dosage_qc(root, candidates["snp_index"].astype(int), args.dosage_npz)
    annotated = annotated.merge(qc, on="snp_index", how="left", validate="many_to_one")
    annotated = score_annotation(annotated)
    shortlist = diverse_shortlist(annotated, args.shortlist_n)

    out = out_dir(root)
    out.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(out / "v20_candidates_gene_annotation.csv.gz", index=False, compression="gzip")
    shortlist.to_csv(out / "biological_shortlist_for_review.csv", index=False)
    evidence_template(shortlist).to_csv(out / "literature_evidence_template.csv", index=False)
    shortlist[["pair_id", "literature_query"]].to_csv(out / "literature_queries.csv", index=False)
    payload = {
        "revision": REVISION,
        "status": "SHORTLIST_READY",
        "source_hssi_revision": V20_REVISION,
        "source_hssi_candidates": int(len(candidates)),
        "shortlist_n": int(len(shortlist)),
        "exact_overlap_shortlist_n": int(shortlist["gene_relation"].eq("exact_overlap").sum()),
        "marker_assembly": str(args.marker_assembly),
        "gene_assembly": str(args.gene_assembly),
        "gene_annotation": str(args.gene_annotation.resolve()),
        "gene_annotation_sha256": file_sha256(args.gene_annotation),
        "marker_map": str(args.marker_map.resolve()) if args.marker_map else None,
        "marker_map_sha256": file_sha256(args.marker_map) if args.marker_map else None,
        "dosage_npz": str((args.dosage_npz or DEFAULT_DOSAGE_NPZ).resolve()),
        "selection_note": "keyword matches prioritize review only; they are not literature evidence",
        "next_step": "review literature_evidence_template.csv, then run lock",
        "v20_audit_n_candidates": int(audit["n_candidates"]),
    }
    write_json(out / "shortlist_audit.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def _europe_pmc_search(query: str, page_size: int, timeout: int) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({
        "query": query, "format": "json", "pageSize": int(page_size), "resultType": "core",
    })
    request = urllib.request.Request(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + params,
        headers={"User-Agent": "GxEplore-FIP-gepnet/1.0"},
    )
    with urllib.request.urlopen(request, timeout=int(timeout)) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return list(payload.get("resultList", {}).get("result", []))


def mode_literature(args: argparse.Namespace) -> dict[str, Any]:
    out = out_dir(args.root.resolve())
    shortlist_path = out / "biological_shortlist_for_review.csv"
    if not shortlist_path.is_file():
        raise FileNotFoundError(shortlist_path)
    shortlist = pd.read_csv(shortlist_path, low_memory=False)
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for _, item in shortlist.iterrows():
        try:
            hits = _europe_pmc_search(str(item["literature_query"]), args.page_size, args.timeout)
            for rank, hit in enumerate(hits, start=1):
                rows.append({
                    "pair_id": item["pair_id"], "search_rank": rank,
                    "query": item["literature_query"], "title": hit.get("title", ""),
                    "author_string": hit.get("authorString", ""), "journal": hit.get("journalTitle", ""),
                    "year": hit.get("pubYear", ""), "pmid": hit.get("pmid", ""),
                    "pmcid": hit.get("pmcid", ""), "doi": hit.get("doi", ""),
                    "abstract": hit.get("abstractText", ""),
                    "automated_hit_not_verified": True,
                })
        except Exception as exc:  # Network access is optional on the cluster.
            errors.append({"pair_id": str(item["pair_id"]), "error": f"{type(exc).__name__}: {exc}"})
    pd.DataFrame(rows).to_csv(out / "europe_pmc_search_hits.csv", index=False)
    pd.DataFrame(errors).to_csv(out / "europe_pmc_search_errors.csv", index=False)
    payload = {
        "revision": REVISION, "status": "PASS" if rows else "NO_ONLINE_HITS",
        "queries": int(len(shortlist)), "hits": int(len(rows)), "errors": int(len(errors)),
        "evidence_status": "unverified search metadata; manual full-text review required",
    }
    write_json(out / "literature_search_audit.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def _truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def _load_raw_dosage(path: Path | None) -> np.ndarray:
    with np.load(path or DEFAULT_DOSAGE_NPZ, allow_pickle=False) as archive:
        return np.asarray(archive["allele2_dosage"], dtype=np.float32)


def pairwise_r2(dosage: np.ndarray, left: int, right: int) -> float:
    x, y = dosage[:, int(left)], dosage[:, int(right)]
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10 or np.std(x[mask]) <= 0 or np.std(y[mask]) <= 0:
        return np.nan
    return float(np.corrcoef(x[mask], y[mask])[0, 1] ** 2)


def mode_lock(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    out = out_dir(root)
    shortlist = pd.read_csv(out / "biological_shortlist_for_review.csv", low_memory=False)
    evidence = pd.read_csv(args.evidence, dtype=str, keep_default_na=False)
    required = {
        "pair_id", "verified", "evidence_grade", "evidence_summary", "same_gene_supported",
        "same_environment_family_supported", "growth_or_height_supported", "reviewer",
    }
    missing = required - set(evidence.columns)
    if missing:
        raise ValueError(f"evidence table lacks {sorted(missing)}")
    if evidence["pair_id"].duplicated().any():
        raise ValueError("evidence table has duplicate pair_id")
    merged = shortlist.merge(evidence, on="pair_id", suffixes=("", "_evidence"), validate="one_to_one")
    verified = (
        _truthy(merged["verified"])
        & merged["evidence_grade"].str.upper().isin({"A", "B"})
        & _truthy(merged["same_gene_supported"])
        & _truthy(merged["same_environment_family_supported"])
        & _truthy(merged["growth_or_height_supported"])
        & merged["evidence_summary"].str.strip().ne("")
        & merged["reviewer"].str.strip().ne("")
        & merged["gene_relation"].eq("exact_overlap")
    )
    eligible = merged.loc[verified].copy()
    eligible["grade_order"] = eligible["evidence_grade"].str.upper().map({"A": 0, "B": 1})
    eligible = eligible.sort_values(
        ["grade_order", "shortlist_score", "material_mean_abs_ih", "pair_id"],
        ascending=[True, False, False, True],
    )
    dosage = _load_raw_dosage(args.dosage_npz)
    selected_rows: list[pd.Series] = []
    family_count: defaultdict[str, int] = defaultdict(int)
    rejected: list[dict[str, Any]] = []
    for _, row in eligible.iterrows():
        if family_count[str(row["environment_family"])] >= int(args.max_per_family):
            rejected.append({"pair_id": row["pair_id"], "reason": "environment_family_cap"})
            continue
        linked = False
        for previous in selected_rows:
            if str(previous["resolved_chrom"]) == str(row["resolved_chrom"]):
                r2 = pairwise_r2(dosage, int(previous["snp_index"]), int(row["snp_index"]))
                if np.isfinite(r2) and r2 >= float(args.max_ld_r2):
                    rejected.append({"pair_id": row["pair_id"], "reason": f"LD_r2={r2:.4f}_with_{previous['pair_id']}"})
                    linked = True
                    break
        if linked:
            continue
        selected_rows.append(row)
        family_count[str(row["environment_family"])] += 1
        if len(selected_rows) == int(args.lock_n):
            break
    if len(selected_rows) != int(args.lock_n):
        raise RuntimeError(
            f"only {len(selected_rows)} pairs meet verified A/B, exact-overlap, diversity and LD criteria; "
            f"need exactly {args.lock_n}. Review more literature rather than weakening automatically."
        )
    locked = pd.DataFrame(selected_rows).drop(columns=["grade_order"], errors="ignore").reset_index(drop=True)
    locked.insert(0, "dml_candidate_index", np.arange(len(locked), dtype=int))
    locked["locked_before_dml"] = True
    locked["dml_analysis_role"] = "exploratory orthogonalized support; not causal or independent confirmation"
    locked.to_csv(out / "five_pairs_locked_for_dml.csv", index=False, quoting=csv.QUOTE_MINIMAL)
    pd.DataFrame(rejected).to_csv(out / "lock_rejections.csv", index=False)
    fingerprint = frame_sha256(
        locked, ["dml_candidate_index", "pair_id", "flat_index", "snp_index", "environment_factor", "gene_id"],
    )
    payload = {
        "revision": REVISION, "status": "LOCKED", "n_pairs": int(len(locked)),
        "source_hssi_revision": V20_REVISION, "source_shortlist": str((out / "biological_shortlist_for_review.csv").resolve()),
        "evidence_file": str(args.evidence.resolve()), "evidence_sha256": file_sha256(args.evidence),
        "only_verified_evidence_grades": ["A", "B"], "exact_gene_overlap_required": True,
        "max_ld_r2": float(args.max_ld_r2), "max_per_environment_family": int(args.max_per_family),
        "pair_ids": locked["pair_id"].tolist(), "lock_fingerprint": fingerprint,
        "locked_before_any_dml_result": True,
    }
    write_json(out / "five_pair_lock.json", payload)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return payload


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="mode", required=True)

    short = sub.add_parser("shortlist")
    short.add_argument("--root", type=Path, required=True)
    short.add_argument("--gene-annotation", type=Path, required=True)
    short.add_argument("--marker-map", type=Path)
    short.add_argument("--gene-assembly", default=DEFAULT_ASSEMBLY)
    short.add_argument("--marker-assembly", default=DEFAULT_ASSEMBLY)
    short.add_argument("--dosage-npz", type=Path)
    short.add_argument("--shortlist-n", type=int, default=15)
    short.add_argument("--nearest-bp", type=int, default=1_000_000)

    literature = sub.add_parser("literature")
    literature.add_argument("--root", type=Path, required=True)
    literature.add_argument("--page-size", type=int, default=10)
    literature.add_argument("--timeout", type=int, default=30)

    lock = sub.add_parser("lock")
    lock.add_argument("--root", type=Path, required=True)
    lock.add_argument("--evidence", type=Path, required=True)
    lock.add_argument("--dosage-npz", type=Path)
    lock.add_argument("--lock-n", type=int, default=5)
    lock.add_argument("--max-per-family", type=int, default=2)
    lock.add_argument("--max-ld-r2", type=float, default=0.80)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.mode == "shortlist":
        mode_shortlist(args)
    elif args.mode == "literature":
        mode_literature(args)
    elif args.mode == "lock":
        mode_lock(args)
    else:
        raise AssertionError(args.mode)


if __name__ == "__main__":
    main()
