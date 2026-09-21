#!/usr/bin/env python3
"""Prepare locked tasks, LD16815 runtime files and task-specific GEPNet priors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from g2f_common import build_task_map, extension_gwas_row
from protocol import (
    ENVIRONMENT_HOLDOUT_TASKS,
    JOINT_HOLDOUT_TASKS,
    PANEL_CSV_SHA256,
    SELECTED_INDICES_SHA256,
    SELECTED_SNPS,
    SOURCE_SNPS,
    TASKS,
    TEST_MEMMAP_SHA256,
    TRAIN_MEMMAP_SHA256,
    TRAITS,
)


PANEL_CANDIDATES = (
    Path("/home/dcyang/g+e/G2F_LD16815_CPU_panel_builder_seed3407_v1/outputs/panels/ld16815"),
    Path("/home/dcyang/g+e/G2F_LD16815_panels_seed3407/outputs/panels/ld16815"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: dict, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def atomic_npy(array: np.ndarray, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, array)
    os.replace(temporary, path)


def atomic_text(text: str, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def one(frame: pd.DataFrame, column: str, value: object) -> pd.Series:
    selected = frame.loc[frame[column].astype(str).eq(str(value))]
    if len(selected) != 1:
        raise ValueError(f"{column}={value} resolved to {len(selected)} rows")
    return selected.iloc[0]


def discover_panel(explicit: Path | None) -> Path:
    candidates = [explicit] if explicit is not None else list(PANEL_CANDIDATES)
    required = (
        "PANEL_IDENTITY.json",
        "selected_snp_indices.npy",
        "snp_info.csv",
        "hybrid_snp_train.memmap",
        "hybrid_snp_test.memmap",
        "hybrid_snp_train_index.csv",
        "hybrid_snp_test_index.csv",
        "snp_all_meta.json",
        "full_snp_train_mean.npy",
        "full_snp_train_std.npy",
        "full_snp_train_median.npy",
    )
    for candidate in candidates:
        candidate = candidate.expanduser().resolve()
        if all((candidate / name).is_file() for name in required):
            return candidate
    raise FileNotFoundError(
        "Could not locate the completed LD16815 panel. Set PANEL_ROOT. Checked: "
        + ", ".join(str(path) for path in candidates)
    )


def lock_task_map(task_map: pd.DataFrame) -> pd.DataFrame:
    locked = pd.read_csv(
        ROOT / "state/ge_biformer_run_manifest_55.csv",
        dtype={"source_task_id": str},
        low_memory=False,
    )
    locked = locked.sort_values("run_id").reset_index(drop=True)
    task_map = task_map.sort_values("global_index").reset_index(drop=True)
    if len(task_map) != TASKS or len(locked) != TASKS:
        raise ValueError("Task manifest does not contain exactly 55 rows")
    for index in range(TASKS):
        observed = task_map.iloc[index]
        expected = locked.iloc[index]
        checks = {
            "run_id": int(observed.global_index) == int(expected.run_id),
            "source_task_id": str(observed.source_task_id) == str(expected.source_task_id),
            "trait": str(observed.trait) == str(expected.trait),
            "scenario": str(observed.scenario) == str(expected.scenario),
        }
        if not all(checks.values()):
            raise ValueError(
                f"GE-BiFormer task identity mismatch at row {index}: {checks}"
            )
    task_map = task_map.copy()
    task_map["run_id"] = locked["run_id"].astype(int)
    task_map["target_environment"] = locked["target_environment"].astype(str)
    task_map["output_key"] = locked["output_key"].astype(str)
    task_map["train_n"] = locked["train_n"].astype(int)
    task_map["validation_n"] = locked["validation_n"].astype(int)
    task_map["test_n"] = locked["test_n"].astype(int)
    task_map["seed"] = 3407
    if set(task_map.trait.astype(str)) != set(TRAITS):
        raise ValueError("Trait set mismatch")
    if int(task_map.scenario.eq("environment_holdout").sum()) != ENVIRONMENT_HOLDOUT_TASKS:
        raise ValueError("environment_holdout task count mismatch")
    if int(task_map.scenario.eq("joint_holdout").sum()) != JOINT_HOLDOUT_TASKS:
        raise ValueError("joint_holdout task count mismatch")
    return task_map


def build_snp_runtime(panel: Path, control: Path) -> tuple[Path, np.ndarray, pd.DataFrame]:
    identity = json.loads((panel / "PANEL_IDENTITY.json").read_text(encoding="utf-8"))
    if identity.get("status") != "PASS" or int(identity.get("selected_snps", -1)) != SELECTED_SNPS:
        raise ValueError("Panel identity is not the completed LD16815 panel")
    expected_hashes = {
        "snp_info.csv": PANEL_CSV_SHA256,
        "selected_snp_indices.npy": SELECTED_INDICES_SHA256,
        "hybrid_snp_train.memmap": TRAIN_MEMMAP_SHA256,
        "hybrid_snp_test.memmap": TEST_MEMMAP_SHA256,
    }
    observed_hashes = {name: sha256(panel / name) for name in expected_hashes}
    if observed_hashes != expected_hashes:
        raise ValueError(
            f"LD16815 core hash mismatch: observed={observed_hashes}"
        )

    selected = np.load(panel / "selected_snp_indices.npy").astype(np.int64)
    if selected.shape != (SELECTED_SNPS,) or len(np.unique(selected)) != SELECTED_SNPS:
        raise ValueError("selected_snp_indices.npy is not 16,815 unique indices")
    if selected.min() < 0 or selected.max() >= SOURCE_SNPS:
        raise ValueError("Selected SNP indices are outside the 427,478-source range")

    source_info = pd.read_csv(panel / "snp_info.csv", low_memory=False)
    if len(source_info) != SELECTED_SNPS:
        raise ValueError("Panel SNP metadata row count mismatch")
    runtime_info = source_info.copy()
    if "source_snp_index" not in runtime_info.columns:
        runtime_info["source_snp_index"] = selected
    runtime_info["snp_index"] = np.arange(SELECTED_SNPS, dtype=np.int64)
    if not np.array_equal(
        pd.to_numeric(runtime_info["source_snp_index"], errors="raise").to_numpy(np.int64),
        selected,
    ):
        raise ValueError("Panel source SNP index order does not match selected indices")

    runtime = control / "ld16815_snp_runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    info_path = runtime / "snp_info.csv"
    temporary = info_path.with_name(f".{info_path.name}.tmp.{os.getpid()}")
    runtime_info.to_csv(temporary, index=False)
    os.replace(temporary, info_path)

    for filename in (
        "hybrid_snp_train.memmap",
        "hybrid_snp_test.memmap",
        "hybrid_snp_train_index.csv",
        "hybrid_snp_test_index.csv",
        "snp_all_meta.json",
        "full_snp_train_mean.npy",
        "full_snp_train_std.npy",
        "full_snp_train_median.npy",
        "selected_snp_indices.npy",
        "PANEL_IDENTITY.json",
    ):
        destination = runtime / filename
        source = (panel / filename).resolve()
        if destination.is_symlink() and destination.resolve() == source:
            continue
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"Runtime path exists but is not the expected symlink: {destination}"
            )
        destination.symlink_to(source)

    gwas_index = runtime / "gwas_snp_index.csv"
    if not gwas_index.exists():
        gwas_index.symlink_to("snp_info.csv")
    return runtime, selected, runtime_info


def weight_source(
    task: pd.Series,
    five_trait_root: Path,
    g2f_full_root: Path,
    yield_manifest: pd.DataFrame,
    extension_manifest: pd.DataFrame,
) -> Path:
    if str(task.scope) == "yield":
        row = one(yield_manifest, "task_id", task.source_task_id)
        weight_row = one(yield_manifest, "task_id", int(row.weight_task_id))
        return (
            g2f_full_root
            / "yield_control/fast_emmax_weights"
            / str(weight_row.output_key)
        )
    row = one(extension_manifest, "task_id", task.source_task_id)
    gwas_row = extension_gwas_row(five_trait_root, row)
    return g2f_full_root / "extension/fast_emmax/cache" / str(gwas_row.cache_key)


def find_column(frame: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lower = {str(column).lower(): column for column in frame.columns}
    for candidate in candidates:
        if candidate.lower() in lower:
            return lower[candidate.lower()]
    return None


def verify_source_order(
    source_index_path: Path,
    runtime_info: pd.DataFrame,
    selected: np.ndarray,
) -> str:
    source = pd.read_csv(source_index_path, low_memory=False)
    if len(source) != SOURCE_SNPS:
        raise ValueError(f"Full GWAS SNP index has {len(source)} rows, expected {SOURCE_SNPS}")
    subset = source.iloc[selected].reset_index(drop=True)
    id_candidates = (
        "vcf_id", "snp_id", "source_snp_id", "variant_id", "marker_id", "id"
    )
    source_id = find_column(subset, id_candidates)
    panel_id = find_column(runtime_info, id_candidates)
    if source_id is not None and panel_id is not None:
        left = subset[source_id].astype(str).str.strip().to_numpy()
        right = runtime_info[panel_id].astype(str).str.strip().to_numpy()
        if not np.array_equal(left, right):
            bad = int(np.flatnonzero(left != right)[0])
            raise ValueError(
                f"Prior/panel SNP ID mismatch at panel row {bad}: {left[bad]} != {right[bad]}"
            )
        return f"ID:{source_id}->{panel_id}"
    source_chr = find_column(subset, ("chrom", "chr", "chromosome"))
    source_pos = find_column(subset, ("pos", "position", "bp"))
    panel_chr = find_column(runtime_info, ("chrom", "chr", "chromosome"))
    panel_pos = find_column(runtime_info, ("pos", "position", "bp"))
    if None in (source_chr, source_pos, panel_chr, panel_pos):
        raise ValueError("Cannot verify the full-prior SNP order against LD16815")
    left_chr = subset[source_chr].astype(str).to_numpy()
    right_chr = runtime_info[panel_chr].astype(str).to_numpy()
    left_pos = pd.to_numeric(subset[source_pos], errors="raise").to_numpy(np.int64)
    right_pos = pd.to_numeric(runtime_info[panel_pos], errors="raise").to_numpy(np.int64)
    if not np.array_equal(left_chr, right_chr) or not np.array_equal(left_pos, right_pos):
        raise ValueError("Prior/panel chromosome-position order mismatch")
    return "chromosome_position"


def build_subset_priors(
    task_map: pd.DataFrame,
    five_trait_root: Path,
    g2f_full_root: Path,
    control: Path,
    selected: np.ndarray,
    runtime_info: pd.DataFrame,
) -> list[dict]:
    yield_manifest = pd.read_csv(
        g2f_full_root / "yield_control/exgep_environment_holdout_joint_holdout_final2022_task_manifest.csv",
        low_memory=False,
    )
    extension_manifest = pd.read_csv(
        five_trait_root / "data/manifests/task_manifest.csv",
        low_memory=False,
    )
    prior_root = control / "ld16815_priors"
    prior_root.mkdir(parents=True, exist_ok=True)
    order_cache: dict[Path, str] = {}
    records = []
    for task in task_map.itertuples(index=False):
        task_series = pd.Series(task._asdict())
        source = weight_source(
            task_series,
            five_trait_root,
            g2f_full_root,
            yield_manifest,
            extension_manifest,
        ).resolve()
        required = (
            "g_weight.npy",
            "gxe_weight.npy",
            "gwas_snp_index.csv",
            "fast_emmax_manifest.json",
            "COMPLETE",
        )
        missing = [name for name in required if not (source / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing full-SNP prior files in {source}: {missing}")
        if source not in order_cache:
            order_cache[source] = verify_source_order(
                source / "gwas_snp_index.csv", runtime_info, selected
            )

        destination = prior_root / f"run_{int(task.run_id):03d}"
        destination.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": int(task.run_id),
            "source": str(source),
            "order_check": order_cache[source],
        }
        for filename in ("g_weight.npy", "gxe_weight.npy"):
            full = np.load(source / filename).reshape(-1)
            if full.shape != (SOURCE_SNPS,) or not np.isfinite(full).all():
                raise ValueError(f"Invalid full-SNP prior: {source / filename}")
            subset = full[selected].astype(np.float32)
            if subset.shape != (SELECTED_SNPS,) or not np.isfinite(subset).all():
                raise ValueError(f"Invalid subset prior for run {task.run_id}/{filename}")
            output = destination / filename
            atomic_npy(subset, output)
            record[f"{filename}_sha256"] = sha256(output)

        # The established GEPNet trainer refuses to consume a prior unless the
        # task-specific train-only audit and completion marker are colocated
        # with the weight arrays. Preserve the original audit verbatim under
        # ``source_fast_emmax_manifest`` and add an explicit, verifiable record
        # of the LD16815 projection performed here.
        source_manifest = json.loads(
            (source / "fast_emmax_manifest.json").read_text(encoding="utf-8")
        )
        train_index_sha256 = source_manifest.get("task", {}).get(
            "train_index_sha256"
        )
        if not isinstance(train_index_sha256, str) or len(train_index_sha256) != 64:
            raise ValueError(
                f"Invalid train-only prior manifest: {source / 'fast_emmax_manifest.json'}"
            )
        subset_manifest = {
            **source_manifest,
            "source_fast_emmax_manifest": str(
                source / "fast_emmax_manifest.json"
            ),
            "ld16815_subset": {
                "status": "PASS",
                "method": (
                    "Select the exact GE-BiFormer LD16815 indices from the "
                    "task-specific train-only full-SNP G/GxE prior arrays"
                ),
                "source_snps": SOURCE_SNPS,
                "selected_snps": SELECTED_SNPS,
                "selected_indices_sha256": SELECTED_INDICES_SHA256,
                "panel_csv_sha256": PANEL_CSV_SHA256,
                "g_weight_sha256": record["g_weight.npy_sha256"],
                "gxe_weight_sha256": record["gxe_weight.npy_sha256"],
                "same_task_training_rows": True,
                "test_phenotypes_used": False,
            },
        }
        atomic_json(subset_manifest, destination / "fast_emmax_manifest.json")
        atomic_text("COMPLETE\n", destination / "COMPLETE")
        record["train_index_sha256"] = train_index_sha256
        record["fast_emmax_manifest_sha256"] = sha256(
            destination / "fast_emmax_manifest.json"
        )
        records.append(record)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--five-trait-root", type=Path, required=True)
    parser.add_argument("--g2f-full-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path)
    args = parser.parse_args()

    five_trait_root = args.five_trait_root.expanduser().resolve()
    g2f_full_root = args.g2f_full_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    control = output_root / "control"
    control.mkdir(parents=True, exist_ok=True)

    panel = discover_panel(args.panel_root)
    task_map = lock_task_map(
        build_task_map(five_trait_root, g2f_full_root / "yield_control")
    )
    task_map.to_csv(control / "task_map_55.csv", index=False)
    runtime, selected, runtime_info = build_snp_runtime(panel, control)
    priors = build_subset_priors(
        task_map,
        five_trait_root,
        g2f_full_root,
        control,
        selected,
        runtime_info,
    )
    report = {
        "status": "PASS",
        "dataset": "G2F",
        "model": "GEPNet full",
        "traits": list(TRAITS),
        "tasks": len(task_map),
        "environment_holdout_tasks": int(task_map.scenario.eq("environment_holdout").sum()),
        "joint_holdout_tasks": int(task_map.scenario.eq("joint_holdout").sum()),
        "seed": 3407,
        "source_snps": SOURCE_SNPS,
        "selected_snps": SELECTED_SNPS,
        "same_panel_as_ge_biformer": True,
        "panel_root": str(panel),
        "runtime_snp_root": str(runtime),
        "prior_subsets": len(priors),
        "all_prior_values_finite": True,
        "architecture": "full GEPNet; no ablation",
        "loss": "paired PCC/MSE validation search",
        "patience": 5,
        "batch_size": 128,
    }
    atomic_json(report, control / "PREPARE_REPORT.json")
    atomic_json({"status": "PASS", "runs": priors}, control / "PRIOR_SUBSET_REPORT.json")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
