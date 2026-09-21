#!/usr/bin/env python3
"""Audit all 120 current tasks, including four unavailable protein tasks."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gepnet import fip_common as common


def run(verbose=True):
    manifest = common.load_task_manifest(common.DEFAULT_TASK_MANIFEST)
    manifest = manifest.loc[manifest.scenario.isin(['environment_holdout', 'joint_holdout'])]
    if len(manifest) != 120 or int(manifest.available.sum()) != 116:
        raise ValueError('Current task manifest counts differ')
    records = {}
    checks = 0

    def require(condition, context):
        nonlocal checks
        checks += 1
        if not condition:
            raise ValueError('Split audit failed: ' + context)

    for row in manifest.to_dict('records'):
        task = common.task_from_manifest_record(row, common.DEFAULT_TASK_MANIFEST)
        frames = {}
        parts = list(common.PARTITIONS) + (['excluded_unseen_genotypes'] if task.scenario == 'environment_holdout' else [])
        for part in parts:
            path = task.split_dir / (part + '.csv')
            frame = pd.read_csv(path, dtype={'sample_id': str, 'material_id': str, 'environment_id': str})
            require(not frame.sample_id.duplicated().any(), task.split_task_id + ':' + part + ':duplicate sample')
            require(not frame.duplicated(['material_id', 'environment_id', 'trait']).any(), task.split_task_id + ':duplicate material/environment')
            require(np.isfinite(pd.to_numeric(frame.phenotype, errors='coerce')).all(), task.split_task_id + ':phenotype')
            require(set(frame.environment_id) <= set(common.FORMAL_ENVIRONMENTS), task.split_task_id + ':environment set')
            require(frame.trait.eq(task.trait).all() and frame.scenario.eq(task.scenario).all() and frame.seed.eq(3407).all(), task.split_task_id + ':row metadata')
            if part in common.PARTITIONS:
                require(len(frame) == int(row[part + '_records']), task.split_task_id + ':manifest count')
            frames[part] = frame
        train, val, test = [frames[p] for p in common.PARTITIONS]
        materials = {p: set(f.material_id) for p, f in frames.items()}
        for i, p in enumerate(parts):
            for q in parts[i + 1:]:
                require(not set(frames[p].sample_id) & set(frames[q].sample_id), task.split_task_id + ':record overlap')
        require(not materials['train'] & materials['validation'], task.split_task_id + ':train/validation materials')
        require(task.target_environment not in set(train.environment_id) | set(val.environment_id), task.split_task_id + ':held-out environment')
        require(set(test.environment_id) <= {task.target_environment}, task.split_task_id + ':test environment')
        require(bool(task.available) == (len(test) >= 12), task.split_task_id + ':availability')
        if task.scenario == 'environment_holdout':
            require(materials['test'] <= materials['train'], task.split_task_id + ':EnvGen unseen test material')
        else:
            require(not materials['test'] & (materials['train'] | materials['validation']), task.split_task_id + ':G&EGen material leakage')
        records[(task.trait, task.scenario, task.target_environment, task.fold)] = frames
    pools = {}
    for trait in common.FORMAL_TRAITS:
        envgen = [f for (tr, scenario, _, _), f in records.items() if tr == trait and scenario == 'environment_holdout']
        pool = pd.concat(list(envgen[0].values()), ignore_index=True).set_index('sample_id')
        expected_records = 742 if trait == 'protein' else 1045
        require(len(pool) == expected_records and pool.material_id.nunique() == 308, trait + ':pool size')
        pools[trait] = {'records': len(pool), 'materials': int(pool.material_id.nunique()), 'environments': int(pool.environment_id.nunique())}
        for frames in envgen:
            other = pd.concat([f for f in frames.values() if len(f)], ignore_index=True).set_index('sample_id')
            require(set(other.index) == set(pool.index), trait + ':EnvGen pool coverage')
            require(other.phenotype.sort_index().equals(pool.phenotype.sort_index()), trait + ':phenotype consistency')
        for target in common.FORMAL_ENVIRONMENTS:
            folds = [f['test'] for (tr, scenario, env, _), f in records.items() if tr == trait and scenario == 'joint_holdout' and env == target]
            require(len(folds) == 3, trait + ':three G&EGen folds')
            combined = pd.concat(folds, ignore_index=True)
            require(not combined.sample_id.duplicated().any() and not combined.material_id.duplicated().any(), trait + ':overlapping G&EGen folds')
            require(set(combined.sample_id) == set(pool.index[pool.environment_id.eq(target)]), trait + ':G&EGen test coverage')
    for (trait, scenario, target, fold), frames in records.items():
        if trait != 'height_max_growth_rate':
            continue
        height = records[('height', scenario, target, fold)]
        for part in frames:
            keys = lambda f: set(zip(f.material_id, f.environment_id))
            require(keys(frames[part]) == keys(height[part]), 'HGR height-template membership')
    report = {'status': 'PASS', 'tasks': 120, 'available_tasks': 116, 'partition_csv_files': 390,
              'checks': checks, 'current_split_membership_changed': False, 'trait_pools': pools,
              'raw_source_completeness_verified': False}
    if verbose:
        print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    run()
