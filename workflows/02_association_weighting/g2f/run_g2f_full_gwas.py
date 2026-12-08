#!/usr/bin/env python3
"""Recompute G2F G and G×E GWAS using the full train-only EMMAX-style model."""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from inputs import G_AND_E_RUN_IDS, load_inputs, sha256
from null_model import fit_null
from scan import scan_block_standard

PACKAGE = Path(__file__).resolve().parent
VERSION = "full_emmax_g2f_correct_whitening_v1"


def load_weight_transform(path):
    """Verify the original statistical routines before using the equivalent adapter."""
    expected = json.loads((PACKAGE / "reference_function_hashes.json").read_text(encoding="utf-8"))
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    normalized = deepcopy(tree)
    # Python 3.12 adds an empty type_params field to ordinary functions.
    # The reference fingerprints were generated using the pre-3.12 format.
    for node in ast.walk(normalized):
        if hasattr(node, "type_params") and not node.type_params:
            del node.type_params
    digests = {
        node.name: hashlib.sha256(ast.dump(node).encode()).hexdigest()
        for node in normalized.body if isinstance(node, ast.FunctionDef)
    }
    differences = [
        name for name, digest in expected.items()
        if digests.get(name) != digest
    ]
    if differences:
        raise ValueError(
            f"Source {path} differs from the archived full EMMAX core in {differences}. "
            "Use the archived full EMMAX source or inspect these differences before running."
        )
    kernel = ast.Module(body=[functions["p_to_weight"]], type_ignores=[])
    from typing import Any
    namespace = {"np": np, "math": math, "Any": Any}
    exec(compile(kernel, str(path), "exec"), namespace)
    return namespace["p_to_weight"]


def write_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def write_npy(path, values):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    os.replace(temporary, path)


def marker_panel(panel_path, n):
    if panel_path is None:
        return np.arange(n, dtype=np.int64)
    index = np.load(panel_path, allow_pickle=False)
    if (index.ndim != 1 or index.dtype.kind not in "iu" or len(index) < 4
            or np.any(index < 0) or np.any(index >= n) or len(np.unique(index)) != len(index)):
        raise ValueError("SNP mask needs a one-dimensional array of unique valid matrix-column indices.")
    return index.astype(np.int64)


def block_results(path, length):
    with np.load(path, allow_pickle=False) as block:
        p_main, p_gxe, main_valid, rank = [block[k] for k in ("p_main", "p_gxe", "main_valid", "rank")]
    for array in (p_main, p_gxe, main_valid, rank):
        if array.shape != (length,):
            raise ValueError(f"Malformed SNP checkpoint: {path}")
    for p in (p_main, p_gxe):
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError(f"Invalid p-values in {path}")
    return p_main, p_gxe, main_valid, rank


def scan_or_resume(args, inputs, panel, scan_indices, directory, transform, settings):
    complete = directory / "COMPLETE"
    run_identity = directory / "run_identity.json"
    required = ("p_main.npy", "p_gxe.npy", "g_weight.npy", "gxe_weight.npy", "gwas_snp_index.csv",
                "marker_testable_main.npy", "interaction_rank.npy", "emmax_weight_audit.json", "delta_grid_search.csv",
                "snp_weight_table.csv")
    state = json.loads(run_identity.read_text(encoding="utf-8")) if run_identity.is_file() else None
    if state is not None and state != settings:
        raise ValueError(f"Run identity changed for {directory}. Choose a new output root.")
    if complete.is_file():
        if state is None or any(not (directory / name).is_file() for name in required):
            raise ValueError(f"Invalid COMPLETE marker in {directory}. Inspect saved outputs.")
        print(f"SKIP {args.trait}, outputs already complete: {directory}", flush=True)
        return
    if state is None:
        write_json(run_identity, settings)

    checkpoint = directory / "checkpoints"
    checkpoint.mkdir(exist_ok=True)
    p_main = np.empty(len(scan_indices), dtype=np.float64)
    p_gxe = np.empty_like(p_main)
    valid = np.empty(len(scan_indices), dtype=bool)
    rank = np.empty(len(scan_indices), dtype=np.int32)
    start_time = time.monotonic()
    print(f"FITTING NULL {args.trait}: {len(inputs.y):,} train records, "
          f"{len(inputs.genotype_rows):,} hybrids, {len(panel):,} kinship/PC SNPs", flush=True)
    model = fit_null(inputs, args.block_size, panel)
    model.delta_grid.to_csv(directory / "delta_grid_search.csv", index=False)
    print(f"NULL FIT delta={model.delta:.8g}, base rank={model.q_base.shape[1]}, "
          f"GxE terms={model.env_w.shape[1]}", flush=True)
    reused = 0
    for start in range(0, len(scan_indices), args.block_size):
        stop = min(start + args.block_size, len(scan_indices))
        partial = checkpoint / f"snps_{start:07d}_{stop:07d}.npz"
        if partial.is_file():
            result = block_results(partial, stop - start)
            reused += stop - start
        else:
            result = scan_block_standard(model, scan_indices[start:stop])
            if any(not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) for p in result[:2]):
                raise ValueError(f"{args.trait}: invalid p-values for scan positions {start}:{stop}.")
            temporary = partial.with_name(partial.name + ".tmp")
            with temporary.open("wb") as handle:
                np.savez(handle, p_main=result[0], p_gxe=result[1], main_valid=result[2], rank=result[3])
            os.replace(temporary, partial)
        p_main[start:stop], p_gxe[start:stop], valid[start:stop], rank[start:stop] = result
        if start == 0 or stop == len(scan_indices) or (start // args.block_size + 1) % 10 == 0:
            print(f"SCAN {args.trait} {stop:,}/{len(scan_indices):,} "
                  f"(reused {reused:,}) elapsed={time.monotonic() - start_time:.1f}s", flush=True)
    if not valid.any() or not (rank > 0).any():
        raise ValueError(f"{args.trait}: no estimable main-effect or G×E tests in selected markers.")

    weights_g, transform_g = transform(p_main, 95.0, 12.0)
    weights_gxe, transform_gxe = transform(p_gxe, 95.0, 12.0)
    for name, data in (
        ("p_main", p_main), ("p_gxe", p_gxe), ("g_weight", weights_g), ("gxe_weight", weights_gxe),
        ("marker_testable_main", valid), ("interaction_rank", rank),
    ):
        write_npy(directory / f"{name}.npy", data)
    marker_table = inputs.marker_info.iloc[scan_indices].copy()
    marker_table.insert(0, "scan_index", np.arange(len(scan_indices)))
    marker_table.to_csv(directory / "gwas_snp_index.csv", index=False)
    result_table = marker_table.assign(
        p_main=p_main, p_gxe=p_gxe, g_weight=weights_g, gxe_weight=weights_gxe,
        main_effect_testable=valid, gxe_df=rank,
    )
    result_table.to_csv(directory / "snp_weight_table.csv", index=False)
    audit = {
        **settings, **inputs.audit,
        "model_version": VERSION,
        "reused_scan_markers": reused,
        "train_sample_count": len(inputs.y),
        "train_material_count": len(inputs.genotype_rows),
        "validation_sample_count_used": 0,
        "test_sample_count_used": 0,
        "validation_test_phenotypes_used": False,
        "n_scanned_snps": len(scan_indices),
        "n_kinship_snps": len(panel),
        "n_testable_g": int(valid.sum()),
        "n_testable_gxe": int(np.sum(rank > 0)),
        "n_zero_p_main": int(np.sum(p_main == 0)),
        "n_zero_p_gxe": int(np.sum(p_gxe == 0)),
        "interaction_design": "raw SNP-by-drop-first-environment columns constructed in record space, then jointly transformed by the fitted symmetric record-space whitener",
        "interaction_df": "numerical rank of the interaction after projection off the null and SNP main term",
        "null": model.audit,
        "transforms": {"g_weight": transform_g, "gxe_weight": transform_gxe},
        "elapsed_seconds_current_attempt": time.monotonic() - start_time,
    }
    write_json(directory / "emmax_weight_audit.json", audit)
    tmp_marker = directory / "COMPLETE.tmp"
    tmp_marker.write_text(VERSION + "\n", encoding="utf-8")
    os.replace(tmp_marker, complete)
    print(f"COMPLETE {args.trait}: {directory}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trait", choices=G_AND_E_RUN_IDS, required=True)
    parser.add_argument("--snp-root", type=Path, required=True)
    parser.add_argument("--emmax-source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--canonical-root", type=Path, default=PACKAGE / "data" / "canonical")
    parser.add_argument("--snp-mask-index", type=Path, help="Optional .npy of original full-panel SNP column indices")
    parser.add_argument("--smoke-markers", type=int, default=0, help="Scan only a fixed, evenly spaced subset")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if args.block_size < 1 or args.smoke_markers < 0:
        parser.error("--block-size must be positive; --smoke-markers cannot be negative")
    source = args.emmax_source.resolve()
    transform = load_weight_transform(source)
    inputs = load_inputs(args.canonical_root, args.snp_root, args.trait)
    panel = marker_panel(args.snp_mask_index, inputs.genotype.shape[1])
    if args.smoke_markers and args.smoke_markers >= len(panel):
        parser.error("--smoke-markers must be smaller than the kinship SNP panel")
    scan_indices = panel[np.linspace(0, len(panel) - 1, args.smoke_markers, dtype=int)] if args.smoke_markers else panel
    genotype_path = Path(inputs.audit["genotype_path"])
    stat = genotype_path.stat()
    settings = {
        "mode": "smoke" if args.smoke_markers else "production",
        "trait": args.trait,
        "source_full_emmax": str(source),
        "source_sha256": sha256(source),
        "source_hashes": inputs.source_hashes,
        "adapter_sha256": {name: sha256(PACKAGE / name) for name in ("run_g2f_full_gwas.py", "inputs.py", "null_model.py", "scan.py")},
        "genotype_fingerprint": {"path": str(genotype_path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns},
        "panel_sha256": hashlib.sha256(panel.astype("<i8", copy=False).tobytes()).hexdigest(),
        "scan_sha256": hashlib.sha256(scan_indices.astype("<i8", copy=False).tobytes()).hexdigest(),
        "block_size": args.block_size,
    }
    print(f"INPUTS OK {args.trait} strict G_AND_E run_id={inputs.audit['run_id']} "
          f"train={len(inputs.y):,} val/test used=0/0 "
          f"panel={len(panel):,} scan={len(scan_indices):,} full_core_source=verified", flush=True)
    if args.preflight:
        return
    directory = args.output_root.resolve() / args.trait
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"{directory} already has a running writer.\n")
        scan_or_resume(args, inputs, panel, scan_indices, directory, transform, settings)


if __name__ == "__main__":
    main()
