#!/usr/bin/env python3
"""Copy only the named FIP inputs and selected legacy priors; never alter sources."""
from __future__ import annotations
import argparse
from pathlib import Path
import shutil
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gepnet import fip_common as common
from gepnet.reproduction import all_tasks, json_read, json_write, prior_dir, validate_prior

REQUIRED_INPUTS = ['genotype_mapped_only/genotype_allele2_count.npz', 'genotype_mapped_only/snp_index.csv',
                   'environment_features_raw.csv', 'environment_feature_schema.json']
OPTIONAL_INPUTS = ['genotype_mapped_only/material_id_index.csv', 'training_master_long.csv']


def source_preparation_directory(source_root: Path) -> Path:
    """Resolve the public layout or the historical server-side layout."""
    public_layout = source_root / 'wheat_preparation'
    historical_layout = source_root / ('wheat_' + 'v15' + '_preparation')
    if public_layout.is_dir():
        return public_layout
    if historical_layout.is_dir():
        return historical_layout
    return public_layout


def copy_identical_or_new(source: Path, destination: Path):
    if destination.exists():
        if common.sha256_file(source) != common.sha256_file(destination):
            raise FileExistsError(f'Refusing to replace a different file: {destination}')
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True, help='Existing g+e project root')
    parser.add_argument('--include-legacy-priors', action='store_true')
    parser.add_argument('--weight-job-id', default='20985')
    parser.add_argument('--task-ids', type=int, nargs='+', default=None,
                        help='Import priors only for these available task IDs; default is all formal tasks')
    parser.add_argument('--inspect-only', action='store_true',
                        help='Read-only inspection of explicitly selected prior directories; copy nothing')
    parser.add_argument('--allow-identical-fallback', action='store_true',
                        help='If the preferred job is absent, permit only byte-identical completed prior pairs, following the original resolver')
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    source_preparation = source_preparation_directory(source_root)
    selected_tasks = all_tasks()
    if args.task_ids is not None:
        if len(set(args.task_ids)) != len(args.task_ids):
            parser.error('--task-ids must not contain duplicate IDs')
        by_id = {task.task_id: task for task in selected_tasks}
        unknown = sorted(set(args.task_ids) - set(by_id))
        if unknown:
            parser.error('Unavailable task IDs: ' + ', '.join(map(str, unknown)))
        selected_tasks = [by_id[task_id] for task_id in args.task_ids]
    source_priors = source_preparation / 'nucleotide_baselines/outputs/trainonly_emmax_weights'
    if args.inspect_only:
        if not args.include_legacy_priors or args.task_ids is None:
            parser.error('--inspect-only requires --include-legacy-priors and explicit --task-ids')
        required = ['g_weight.npy', 'gxe_weight.npy', 'emmax_weight_audit.json']
        inspection = []
        for task in selected_tasks:
            parent = source_priors / f'task_{task.task_id}'
            directories = []
            for child in sorted(parent.iterdir()) if parent.is_dir() else []:
                if not child.is_dir():
                    continue
                present = {name: (child / name).is_file()
                           for name in required + ['snp_weight_table.csv']}
                entry = {'directory': str(child), 'files_present': present,
                         'completed': all(present[name] for name in required),
                         'preferred_job_match': f'job{args.weight_job_id}_' in child.name}
                if present['emmax_weight_audit.json']:
                    try:
                        audit = json_read(child / 'emmax_weight_audit.json')
                        entry['audit_task'] = audit.get('task', {})
                        for name in ['train_sample_count', 'train_material_count',
                                     'validation_sample_count_used', 'test_sample_count_used',
                                     'validation_test_phenotypes_used']:
                            entry[name] = audit.get(name)
                        entry['historical_record_hashes_present'] = (
                            'split_file_sha256' in audit and 'training_sample_ids_sha256' in audit)
                    except (ValueError, OSError, AttributeError) as error:
                        entry['audit_read_error'] = str(error)
                directories.append(entry)
            inspection.append({'task_id': task.task_id, 'trait': task.trait,
                               'setting': {'environment_holdout': 'EnvGen', 'joint_holdout': 'G&EGen'}[task.scenario],
                               'target_environment': task.target_environment,
                               'parent_directory': str(parent), 'parent_exists': parent.is_dir(),
                               'directories': directories})
        import json
        print(json.dumps({'status': 'INSPECTION_ONLY', 'task_ids': args.task_ids,
                          'preferred_weight_job_id': str(args.weight_job_id),
                          'files_copied': 0, 'source_files_modified': False,
                          'model_computation_performed': False, 'tasks': inspection}, indent=2))
        return
    source_ready = source_preparation / 'server_ready'
    target_ready = common.PROJECT_ROOT / 'wheat_preparation/server_ready'
    missing = [str(source_ready / p) for p in REQUIRED_INPUTS if not (source_ready / p).is_file()]
    if missing:
        raise FileNotFoundError('Missing exact input files: ' + ', '.join(missing))
    selected_priors = []
    if args.include_legacy_priors:
        source_priors = source_preparation / 'nucleotide_baselines/outputs/trainonly_emmax_weights'
        for task in selected_tasks:
            parent = source_priors / f'task_{task.task_id}'
            completed = [p for p in parent.iterdir() if p.is_dir()
                         and all((p / name).is_file() for name in ['g_weight.npy', 'gxe_weight.npy', 'emmax_weight_audit.json'])] if parent.is_dir() else []
            candidates = [p for p in completed if f'job{args.weight_job_id}_' in p.name]
            if not candidates and args.allow_identical_fallback and completed:
                pairs = {(common.sha256_file(p / 'g_weight.npy'), common.sha256_file(p / 'gxe_weight.npy')) for p in completed}
                if len(pairs) != 1:
                    raise ValueError(f'Nonidentical alternative priors for task {task.task_id}; no fallback is permitted')
                candidates = [max(completed, key=lambda p: p.stat().st_mtime)]
            if len(candidates) != 1:
                raise ValueError(f'Expected one completed job{args.weight_job_id} prior directory for task {task.task_id}, found {len(candidates)}. Use --allow-identical-fallback only to permit the original byte-identical fallback policy.')
            selected_priors.append((task, candidates[0]))
    copied = []
    for relative in REQUIRED_INPUTS + OPTIONAL_INPUTS:
        source = source_ready / relative
        if source.is_file():
            destination = target_ready / relative
            copy_identical_or_new(source, destination)
            copied.append({'file': str(destination.relative_to(ROOT)), 'source': str(source), 'sha256': common.sha256_file(destination)})
    dosage = common.load_dosage_npz()
    common.verify_genotype_axes(dosage, None, common.DEFAULT_SNP_INDEX)
    prior_audits = []
    for task, source in selected_priors:
        destination = prior_dir(task)
        for name in ['g_weight.npy', 'gxe_weight.npy', 'emmax_weight_audit.json', 'snp_weight_table.csv', 'preprocessing_summary.json']:
            if (source / name).is_file():
                copy_identical_or_new(source / name, destination / name)
        # Do not retrofit current hashes into historical evidence.
        json_write(destination / 'import_provenance.json', {'source_directory': str(source),
                   'source_g_weight_sha256': common.sha256_file(source / 'g_weight.npy'),
                   'source_gxe_weight_sha256': common.sha256_file(source / 'gxe_weight.npy'),
                   'historical_audit_copied_without_modification': True})
        prior_audits.append(validate_prior(task, dosage.marker_ids))
    json_write(ROOT / 'provenance/data_import.json', {'status': 'PASS', 'inputs': copied, 'prior_pairs': prior_audits,
               'requested_prior_task_ids': [t.task_id for t in selected_tasks] if args.include_legacy_priors else [],
               'source_files_modified': False, 'new_splits_generated': False})
    print(f'INPUT_IMPORT=PASS; INPUT_FILES={len(copied)}; LEGACY_PRIOR_PAIRS={len(prior_audits)}')
    if any(a['warning'] for a in prior_audits):
        print('NOTE: historical audits document task identity/counts, but do not independently prove training-record identity without original record hashes.')


if __name__ == '__main__':
    main()
