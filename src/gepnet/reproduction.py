"""Portable paths, audited task maps, prior provenance, and subprocess commands."""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys
from typing import Any
import numpy as np
import pandas as pd
from . import fip_common as common
from .paths import package_root

ROOT = package_root()
MANIFEST = ROOT / 'config/fip_task_manifest_with_height_max_growth_rate.csv'
PRIOR_ROOT = ROOT / 'priors'
HISTORICAL_PROFILE = ROOT / 'config/historical_reproduction.json'
TRAINING_PROFILE = ROOT / 'config/training_macro_pcc.json'
SCENARIO_NAMES = {'environment_holdout': 'EnvGen', 'joint_holdout': 'G&EGen'}


def json_read(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(common.json_safe(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def all_tasks() -> list[common.SplitTask]:
    frame = common.load_task_manifest(MANIFEST)
    frame = frame.loc[frame.scenario.isin(['environment_holdout', 'joint_holdout']) & frame.available]
    tasks = [common.task_from_manifest_record(row, MANIFEST) for row in frame.to_dict('records')]
    if len(tasks) != 116:
        raise ValueError(f'Expected 116 available FIP tasks, got {len(tasks)}')
    return tasks


def smoke_tasks() -> list[common.SplitTask]:
    tasks = all_tasks()
    return [next(t for t in tasks if t.trait == trait and t.scenario == scenario)
            for trait in common.FORMAL_TRAITS for scenario in ['environment_holdout', 'joint_holdout']]


def task_by_id(task_id: int) -> common.SplitTask:
    task = common.task_from_manifest(task_id, MANIFEST)
    if task.scenario not in SCENARIO_NAMES or not task.available:
        raise ValueError('Select an available EnvGen or G&EGen task')
    return task


def prior_dir(task: common.SplitTask) -> Path:
    return PRIOR_ROOT / f'task_{task.task_id}'


def input_fingerprint(task: common.SplitTask) -> dict[str, Any]:
    """Cache identity includes actual inputs and implementation, not only task ID."""
    inputs = {name: common.sha256_file(path) for name, path in {
        'dosage': common.DEFAULT_DOSAGE_NPZ, 'snp_index': common.DEFAULT_SNP_INDEX,
        'environment': common.DEFAULT_ENVIRONMENT_CSV, 'environment_schema': common.DEFAULT_ENVIRONMENT_SCHEMA,
    }.items()}
    inputs['split_files'] = {p: common.sha256_file(task.split_dir / (p + '.csv')) for p in common.PARTITIONS}
    inputs['priors'] = {name: common.sha256_file(prior_dir(task) / name)
                        for name in ['g_weight.npy', 'gxe_weight.npy', 'emmax_weight_audit.json']}
    inputs['implementation'] = {p.relative_to(ROOT).as_posix(): common.sha256_file(p)
                               for folder in ['src', 'vendor/architecture', 'scripts']
                               for p in sorted((ROOT / folder).glob('*.py'))}
    return inputs


def validate_prior(task: common.SplitTask, markers: np.ndarray | None = None) -> dict[str, Any]:
    directory = prior_dir(task)
    required = [directory / name for name in ['g_weight.npy', 'gxe_weight.npy', 'emmax_weight_audit.json']]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError('Missing GWAS priors; import them or run gwas_fip.py: ' + ', '.join(missing))
    frames = common.load_split_frames(task)
    audit = json_read(required[2])
    identity = audit.get('task', {})
    for field, expected in [('task_id', task.task_id), ('trait', task.trait), ('scenario', task.scenario)]:
        if str(identity.get(field)) != str(expected):
            raise ValueError(f'Prior task identity mismatch: {task.split_task_id}:{field}')
    if audit.get('train_sample_count') != len(frames['train']) or audit.get('train_material_count') != frames['train'].material_id.nunique():
        raise ValueError(f'Prior training counts mismatch: {task.split_task_id}')
    if audit.get('validation_sample_count_used') != 0 or audit.get('test_sample_count_used') != 0 or audit.get('validation_test_phenotypes_used') is not False:
        raise ValueError(f'Prior audit does not document train-only fitting: {task.split_task_id}')
    hashes = {p: common.sha256_file(task.split_dir / (p + '.csv')) for p in common.PARTITIONS}
    recorded = audit.get('split_file_sha256')
    if recorded is not None and recorded != hashes:
        raise ValueError(f'Prior split hash mismatch: {task.split_task_id}')
    sample_hash = common.sequence_sha256(frames['train'].sample_id.tolist())
    if 'training_sample_ids_sha256' in audit and audit['training_sample_ids_sha256'] != sample_hash:
        raise ValueError(f'Prior training sample hash mismatch: {task.split_task_id}')
    for name in ['g_weight.npy', 'gxe_weight.npy']:
        values = np.load(directory / name, allow_pickle=False)
        if values.shape != (16815,) or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f'Invalid {name} for {task.split_task_id}')
    marker_verified = False
    if markers is not None:
        if 'snp_marker_ids_sha256' in audit:
            if audit['snp_marker_ids_sha256'] != common.sequence_sha256(markers.astype(str).tolist()):
                raise ValueError(f'Prior SNP-order hash mismatch: {task.split_task_id}')
            marker_verified = True
        elif (directory / 'snp_weight_table.csv').is_file():
            table = pd.read_csv(directory / 'snp_weight_table.csv', usecols=['marker_id'], dtype=str)
            if not np.array_equal(table.marker_id.to_numpy(), markers.astype(str)):
                raise ValueError(f'Prior SNP-order mismatch: {task.split_task_id}')
            marker_verified = True
    return {'task_id': task.task_id, 'prior_directory': str(directory),
            'alignment': 'training_sample_and_split_hashes_verified' if recorded is not None and 'training_sample_ids_sha256' in audit else 'legacy_identity_and_counts_only',
            'snp_order_verified': marker_verified,
            'warning': None if recorded is not None and 'training_sample_ids_sha256' in audit else 'Historical audit lacks training-record hashes; exact historical record identity is not independently proven.'}


def command_for(task: common.SplitTask, output: Path, settings: dict[str, Any], *, device: str = 'cuda', tune_only: bool = False) -> list[str]:
    directory = prior_dir(task)
    command = [sys.executable, '-u', '-m', 'gepnet.train_fip', '--task-id', str(task.task_id),
               '--task-manifest', str(MANIFEST), '--g-weight-npy', str(directory / 'g_weight.npy'),
               '--gxe-weight-npy', str(directory / 'gxe_weight.npy'), '--output-dir', str(output), '--device', device]
    for name, value in settings.items():
        command.extend(['--' + name.replace('_', '-'), str(value)])
    if device == 'cuda':
        command.append('--amp')
    if tune_only:
        command.append('--tune-only')
    return command
