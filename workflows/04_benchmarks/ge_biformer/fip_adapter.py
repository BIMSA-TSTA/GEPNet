"""Small, model-independent adapter for the canonical FIP data contract."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
FIP_BASE = ROOT.parent / "02_association_weighting" / "fip"
if str(FIP_BASE) not in sys.path:
    sys.path.insert(0, str(FIP_BASE))

import wheat_nucleotide_baseline_common as common  # noqa: E402


TARGET_SCALE_CHOICES = ("standardized", "legacy_qc2400")


class FIPRecordDataset(Dataset):
    """Expose one canonical split as SNP, environment, target and environment ID."""

    def __init__(self, prepared: common.PreparedModelData, partition: str,
                 target_scale: str) -> None:
        if target_scale not in TARGET_SCALE_CHOICES:
            raise ValueError(f"Unsupported target scale: {target_scale}")
        self.dosage = prepared.dosage_standardized
        self.material_rows = prepared.material_rows[partition]
        self.environment = prepared.environment_x[partition]
        self.phenotype = (
            prepared.phenotype_standardized[partition]
            if target_scale == "standardized"
            else prepared.phenotype[partition]
        )
        self.environment_group_ids = prepared.environment_group_ids[partition]
        lengths = {
            len(self.material_rows),
            len(self.environment),
            len(self.phenotype),
            len(self.environment_group_ids),
        }
        if len(lengths) != 1:
            raise ValueError("FIP record arrays have inconsistent lengths")

    def __len__(self) -> int:
        return len(self.phenotype)

    def __getitem__(self, index: int):
        material_row = int(self.material_rows[index])
        return (
            torch.from_numpy(self.dosage[material_row]),
            torch.from_numpy(self.environment[index]),
            torch.tensor(self.phenotype[index], dtype=torch.float32),
            torch.tensor(self.environment_group_ids[index], dtype=torch.long),
        )


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(
    prepared: common.PreparedModelData,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    shuffle_train: bool,
    target_scale: str,
) -> dict[str, DataLoader]:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    generator = torch.Generator().manual_seed(seed)
    loaders: dict[str, DataLoader] = {}
    for partition in common.PARTITIONS:
        shuffle = partition == "train" and shuffle_train
        loaders[partition] = DataLoader(
            FIPRecordDataset(prepared, partition, target_scale),
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=generator if shuffle else None,
            worker_init_fn=seed_worker if num_workers else None,
            persistent_workers=bool(num_workers),
        )
    return loaders


def prepare_model_data(args, task):
    return common.prepare_model_data(
        task,
        input_mode="dosage",
        dosage_npz=args.dosage_npz,
        category_npz=args.strict_category_npz,
        snp_index_csv=args.snp_index_csv,
        environment_csv=args.environment_csv,
        environment_schema_json=args.environment_schema_json,
    )


def values_to_original_scale(values, prepared, target_scale: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if target_scale == "standardized":
        return array * float(prepared.phenotype_std) + float(prepared.phenotype_mean)
    if target_scale == "legacy_qc2400":
        # Exact compatibility with QC2400 rev3: that code loaded raw targets but
        # nevertheless applied this inverse transform during metric export.
        return array * float(prepared.phenotype_std) + float(prepared.phenotype_mean)
    raise ValueError(f"Unsupported target scale: {target_scale}")

