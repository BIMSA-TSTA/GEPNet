#!/usr/bin/env python3
"""Check predictions and summarize native task results without changing them."""
from __future__ import annotations
import argparse
import math
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gepnet import fip_common as common
from gepnet.reproduction import all_tasks, smoke_tasks, json_read, json_write, SCENARIO_NAMES


def check_results(mode, require_complete=False, summarize=False, trait=None):
    tasks = smoke_tasks() if mode == 'smoke' else all_tasks()
    if trait is not None:
        if mode != 'smoke':
            raise ValueError('Trait restriction is only supported for smoke checks')
        tasks = [t for t in tasks if t.trait == trait]
        if not tasks:
            raise ValueError('No smoke tasks match the requested trait')
    completed, invalid, missing = [], [], []
    for task in tasks:
        directory = ROOT / 'results' / mode / f'task_{task.task_id}'
        names = ['COMPLETE', 'metrics.json', 'predictions_test.csv', 'preprocessing_summary.json', 'workflow_provenance.json']
        if not all((directory / n).is_file() for n in names):
            missing.append(task.task_id)
            continue
        try:
            metrics = json_read(directory / 'metrics.json')
            if metrics['task_id'] != task.task_id or metrics['trait'] != task.trait or metrics['scenario'] != task.scenario:
                raise ValueError('Result task identity mismatch')
            pcc = float(metrics['test_metrics']['pearson'])
            if not math.isfinite(pcc):
                raise ValueError('Nonfinite test PCC')
            predictions = pd.read_csv(directory / 'predictions_test.csv', dtype={'sample_id': str})
            expected = common.load_split_frames(task)['test']
            if len(predictions) != len(expected) or predictions.sample_id.tolist() != expected.sample_id.tolist():
                raise ValueError('Test prediction records/order differ from the frozen test set')
            if not np.isfinite(predictions[['observed', 'predicted']].to_numpy(dtype=float)).all():
                raise ValueError('Nonfinite test predictions')
            if not np.allclose(predictions.observed.to_numpy(dtype=float), expected.phenotype.to_numpy(dtype=float), rtol=1e-6, atol=1e-7):
                raise ValueError('Reported observed phenotypes differ from the frozen test set')
            recalculated = common.regression_metrics(predictions.observed, predictions.predicted)['pearson']
            if not math.isfinite(recalculated) or abs(recalculated - pcc) > 1e-6:
                raise ValueError('Reported PCC differs from the prediction table')
            prep = json_read(directory / 'preprocessing_summary.json')
            if prep['validation_used_for_preprocessing'] is not False or prep['test_used_for_preprocessing'] is not False:
                raise ValueError('Preprocessing leakage flags')
            completed.append({'task_id': task.task_id, 'trait': task.trait, 'scenario': SCENARIO_NAMES[task.scenario],
                              'target_environment': task.target_environment, 'fold': task.fold,
                              'test_records': len(expected), 'test_pcc': pcc,
                              'checkpoint_metric': metrics['checkpoint_metric'],
                              'pcc_loss_weight': metrics['loss_weights']['macro_pcc'], 'mse_loss_weight': metrics['loss_weights']['mse']})
        except Exception as exc:
            invalid.append({'task_id': task.task_id, 'error': str(exc)})
    status = 'PASS' if not missing and not invalid else 'INCOMPLETE_OR_INVALID'
    print(f'{"SMOKE_COMPLETE_PASS" if mode == "smoke" else "FORMAL_COMPLETE_PASS"}={len(completed)}\nEXPECTED={len(tasks)}\nINVALID={len(invalid)}\nFINAL_STATUS={status}')
    if invalid:
        print('INVALID_TASKS=' + str(invalid))
    if summarize:
        if not completed:
            raise ValueError('No valid completed tasks to summarize')
        out = ROOT / 'results' / mode
        frame = pd.DataFrame(completed)
        frame.to_csv(out / 'atomic_task_metrics.csv', index=False)
        # Task-level arithmetic means are labeled explicitly; no weighting implied.
        summary = frame.groupby(['trait', 'scenario']).test_pcc.agg(['count', 'mean', 'std']).reset_index()
        summary.to_csv(out / 'trait_scenario_task_mean_PCC.csv', index=False)
        json_write(out / 'result_check.json', {'status': status, 'expected': len(tasks), 'completed': len(completed),
                   'missing_task_ids': missing, 'invalid': invalid, 'summary_definition': 'Unweighted mean/std across available held-out tasks'})
    if require_complete and status != 'PASS':
        raise SystemExit(1)
    return status


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'reproduce', 'search'], default='search')
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--summarize', action='store_true')
    parser.add_argument('--trait', choices=common.FORMAL_TRAITS, default=None)
    args = parser.parse_args()
    check_results(args.mode, args.require_complete, args.summarize, args.trait)
