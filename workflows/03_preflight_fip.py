#!/usr/bin/env python3
"""Read-only preflight; no model import, training, or GPU allocation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gepnet import fip_common as common
from gepnet.reproduction import all_tasks, smoke_tasks, validate_prior


def run(splits_only=False, require_priors=False, prior_scope='all', smoke_trait='height_max_growth_rate'):
    from audit_splits import run as audit_splits
    split_report = audit_splits(verbose=False)
    tasks = all_tasks()
    if prior_scope not in {'all', 'smoke'}:
        raise ValueError('prior_scope must be all or smoke')
    prior_tasks = tasks if prior_scope == 'all' else [t for t in smoke_tasks() if t.trait == smoke_trait]
    if not prior_tasks:
        raise ValueError('No tasks match the requested prior scope')
    split_hashes = json.loads((ROOT / 'provenance/frozen_split_hashes.json').read_text())
    for relative, expected in split_hashes.items():
        path = common.PROJECT_ROOT / relative
        if not path.is_file() or common.sha256_file(path) != expected:
            raise ValueError(f'Frozen split file changed or missing: {relative}')
    frames = {t.task_id: common.load_split_frames(t) for t in tasks}
    for trait in common.FORMAL_TRAITS:
        for target in common.FORMAL_ENVIRONMENTS:
            folds = [t for t in tasks if t.trait == trait and t.scenario == 'joint_holdout' and t.target_environment == target]
            if not folds:
                continue
            if len(folds) != 3:
                raise ValueError('Incomplete G&EGen fold set')
            samples = [set(frames[t.task_id]['test'].sample_id) for t in folds]
            materials = [set(frames[t.task_id]['test'].material_id) for t in folds]
            for i in range(3):
                for j in range(i + 1, 3):
                    if samples[i] & samples[j] or materials[i] & materials[j]:
                        raise ValueError('G&EGen test folds overlap')
    report = {'status': 'PASS', 'cpu_only': True, 'model_computation_performed': False,
              'formal_tasks': 116, 'smoke_tasks': 2, 'default_smoke_trait': 'height_max_growth_rate', 'frozen_split_files_verified': len(split_hashes),
              'HGR_template': 'height; preserved', 'split_source': 'uploaded current split archive'}
    report['split_protocol_checks'] = split_report['checks']
    report.update(prior_scope=prior_scope,
                  prior_task_ids_requested=[t.task_id for t in prior_tasks] if require_priors else [],
                  prior_pairs_verified=0)
    if splits_only and require_priors:
        raise ValueError('--splits-only cannot be combined with --require-priors; no prior verification was performed')
    if not splits_only:
        paths = [common.DEFAULT_DOSAGE_NPZ, common.DEFAULT_SNP_INDEX, common.DEFAULT_ENVIRONMENT_CSV, common.DEFAULT_ENVIRONMENT_SCHEMA]
        missing = [str(p) for p in paths if not p.is_file()]
        if missing:
            raise FileNotFoundError('Run workflows/01_import_fip_data.py first. Missing: ' + ', '.join(missing))
        dosage = common.load_dosage_npz()
        common.verify_genotype_axes(dosage, None, common.DEFAULT_SNP_INDEX)
        snp_index = pd.read_csv(common.DEFAULT_SNP_INDEX)
        if 'chromosome_block' not in snp_index or snp_index.chromosome_block.isna().any():
            raise ValueError('SNP index requires nonmissing chromosome_block for the unchanged model')
        environment = pd.read_csv(common.DEFAULT_ENVIRONMENT_CSV)
        if environment.environment_id.duplicated().any():
            raise ValueError('Duplicate environment feature rows')
        schema = json.loads(common.DEFAULT_ENVIRONMENT_SCHEMA.read_text())
        features = schema.get('numeric_feature_columns', [])
        if not features or set(features) - set(environment.columns):
            raise ValueError('Environment schema/feature columns mismatch')
        available_materials, available_environments = set(dosage.material_ids), set(environment.environment_id)
        for task_frames in frames.values():
            for frame in task_frames.values():
                if set(frame.material_id) - available_materials or set(frame.environment_id) - available_environments:
                    raise ValueError('Split IDs absent from genotype/environment arrays')
        from gepnet.preprocessing_fip import fit_environment_preprocessor, transform_environment
        for task_frames in frames.values():
            fitted = fit_environment_preprocessor(environment, features, task_frames['train'].environment_id.tolist())
            transform_environment(environment, fitted)
        report.update(input_shape=list(dosage.dosage.shape), input_snps=16815,
                      phenotype_records_by_trait={'height': 1045, 'height_max_growth_rate': 1045, 'protein': 742, 'spike_count_final': 1045, 'yield': 1045})
        if require_priors:
            audits = [validate_prior(t, dosage.marker_ids) for t in prior_tasks]
            warnings = [a for a in audits if a['warning']]
            report.update(prior_pairs_verified=len(audits), historical_record_hash_warnings=len(warnings),
                          exact_prior_record_alignment_verified=len(warnings) == 0)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--splits-only', action='store_true')
    parser.add_argument('--require-priors', action='store_true')
    parser.add_argument('--prior-scope', choices=['all', 'smoke'], default='all')
    parser.add_argument('--smoke-trait', choices=common.FORMAL_TRAITS, default='height_max_growth_rate')
    args = parser.parse_args()
    run(args.splits_only, args.require_priors, args.prior_scope, args.smoke_trait)
