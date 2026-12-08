#!/usr/bin/env python3
"""Reconstruct per-task FIP and GABI split CSV/JSON directories from compact split tables.

Run from the archive root:
    python data/materialize_splits.py
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


def materialize_fip(fip_dir: Path) -> int:
    pheno_path = fip_dir / "phenotypes.csv"
    splits_path = fip_dir / "fip_splits.csv"
    summaries_path = fip_dir / "fip_split_summaries.json"

    with pheno_path.open("r", encoding="utf-8", newline="") as f:
        pheno_reader = csv.DictReader(f)
        base_cols = [c for c in (pheno_reader.fieldnames or []) if c != "partition"]
        pheno_by_id = {r["sample_id"]: r for r in pheno_reader}

    extra_cols = [
        "partition", "scenario", "task_id", "fold", "seed",
        "genotype_seen_in_train", "environment_seen_in_train",
    ]
    out_cols = base_cols + extra_cols

    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with splits_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["rel_path"]].append(row)

    written = 0
    for rel_path, rows in grouped.items():
        dst = fip_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8", newline="") as fout:
            w = csv.DictWriter(fout, fieldnames=out_cols)
            w.writeheader()
            for srow in rows:
                base = pheno_by_id[srow["sample_id"]]
                merged = {c: base[c] for c in base_cols}
                for c in extra_cols:
                    merged[c] = srow[c]
                w.writerow(merged)
        written += 1

    if summaries_path.exists():
        summaries = json.loads(summaries_path.read_text(encoding="utf-8"))
        for rel_path, obj in summaries.items():
            dst = fip_dir / rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
            written += 1
            for part_name in ("train.csv", "validation.csv", "test.csv"):
                part_file = dst.parent / part_name
                if not part_file.exists():
                    with part_file.open("w", encoding="utf-8", newline="") as fout:
                        w = csv.DictWriter(fout, fieldnames=out_cols)
                        w.writeheader()
                    written += 1

    return written


def materialize_gabi(gabi_dir: Path) -> int:
    pheno_path = gabi_dir / "phenotypes.csv"
    splits_path = gabi_dir / "gabi_splits.csv"

    with pheno_path.open("r", encoding="utf-8", newline="") as f:
        pheno_reader = csv.DictReader(f)
        cols = list(pheno_reader.fieldnames or [])
        pheno_by_id = {r["record_id"]: r for r in pheno_reader}

    grouped: dict[str, list[str]] = defaultdict(list)
    with splits_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["rel_path"]].append(row["record_id"])

    written = 0
    for rel_path, rec_ids in grouped.items():
        dst = gabi_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        with dst.open("w", encoding="utf-8", newline="") as fout:
            w = csv.DictWriter(fout, fieldnames=cols)
            w.writeheader()
            for rid in rec_ids:
                w.writerow(pheno_by_id[rid])
        written += 1

    return written


def materialize_g2f(g2f_dir: Path) -> int:
    import zipfile
    bundle = g2f_dir / "g2f_splits_55.npz"
    if not bundle.exists():
        return 0
    splits_dir = g2f_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    with zipfile.ZipFile(bundle, "r") as zin:
        for item in zin.infolist():
            run_name, member = item.filename.split("__", 1)
            grouped[run_name].append((member, zin.read(item.filename)))
    written = 0
    for run_name, members in sorted(grouped.items()):
        dst = splits_dir / f"{run_name}.npz"
        with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for member, payload in members:
                zout.writestr(member, payload)
        written += 1
    return written


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    n_fip = materialize_fip(data_dir / "FIP")
    n_gabi = materialize_gabi(data_dir / "GABI")
    n_g2f = materialize_g2f(data_dir / "G2F")
    print(f"Materialized {n_fip} FIP split files, {n_gabi} GABI split files, and {n_g2f} G2F split files.")


if __name__ == "__main__":
    main()
