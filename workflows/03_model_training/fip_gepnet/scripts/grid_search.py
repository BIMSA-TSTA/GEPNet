#!/usr/bin/env python3
"""Search only loss coefficients using validation MacroPCC for selection."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from reproduction import task_by_id, validate_prior, json_read, json_write, command_for, input_fingerprint, TRAINING_PROFILE
from loss_grid import LOSS_FIELDS, loss_grid_parameters, validation_score, select_loss_trial


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task-id', type=int, required=True)
    parser.add_argument('--grid', type=Path, default=ROOT / 'config/grid_search.json')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    task = task_by_id(args.task_id)
    grid = json_read(args.grid)
    base = json_read(TRAINING_PROFILE)
    combinations = loss_grid_parameters(base, grid)
    selection_metric = base['checkpoint_metric']
    selection = ROOT / 'results/search_selection' / f'task_{task.task_id}'
    if args.dry_run:
        print(f'GRID_TASK={task.task_id}; ACTUAL_TRIALS={len(combinations)}; SELECT_BY={selection_metric}; SEARCHED_FIELDS={",".join(LOSS_FIELDS)}; OTHER_SETTINGS_CHANGED=False; TEST_EVALUATION=False')
        return
    validate_prior(task)
    context = {'grid_sha256': __import__('fip_common').sha256_file(args.grid),
               'base_profile_sha256': __import__('fip_common').sha256_file(TRAINING_PROFILE),
               'input_fingerprint': input_fingerprint(task), 'device': args.device}
    if (selection / 'selected_parameters.json').exists():
        existing = json_read(selection / 'selected_parameters.json')
        if existing.get('context') != context:
            raise ValueError('Grid, inputs, priors, device, or implementation changed; use a separate result directory')
        if (existing.get('parameters') not in combinations
                or existing.get('selection_metric') != selection_metric
                or existing.get('test_used_for_selection') is not False):
            raise ValueError('Cached selection is inconsistent with the loss-only search')
        print('EXISTING_SELECTION_REUSED=' + str(selection))
        return
    trials = []
    for index, parameters in enumerate(combinations):
        trial = selection / f'trial_{index:03d}'
        result = trial / 'selection_metrics.json'
        trial_identity = {'context': context, 'parameters': parameters}
        if not result.exists():
            subprocess.run(command_for(task, trial, parameters, device=args.device, tune_only=True), check=True)
            json_write(trial / 'trial_identity.json', trial_identity)
        elif not (trial / 'trial_identity.json').exists() or json_read(trial / 'trial_identity.json') != trial_identity:
            raise ValueError('Cached trial context differs; no stale result is reused')
        summary = json_read(result)
        if any(summary['configuration'].get(name) != value for name, value in parameters.items()):
            raise ValueError('Cached trial configuration differs from the search grid')
        score = validation_score(summary, selection_metric)
        trials.append({'trial': index, 'parameters': parameters,
                       'validation_selection_score': score,
                       'best_validation_rmse': summary['best_validation_rmse'],
                       'validation_macro_pcc': summary.get('validation_macro_pcc'),
                       'best_epoch': summary['best_epoch']})
    best = select_loss_trial(trials, selection_metric)
    common = __import__('fip_common')
    json_write(selection / 'search_results.json', {'status': 'PASS', 'context': context,
               'grid_sha256': common.sha256_file(args.grid), 'trials': trials,
               'selection_metric': selection_metric, 'searched_fields': list(LOSS_FIELDS),
               'other_settings_changed': False, 'test_used_for_selection': False})
    json_write(selection / 'selected_parameters.json', {'status': 'PASS', 'task_id': task.task_id,
               'context': context,
               'parameters': best['parameters'], 'validation_selection_score': best['validation_selection_score'],
               'validation_macro_pcc': best['validation_macro_pcc'], 'best_validation_rmse': best['best_validation_rmse'],
               'selection_metric': selection_metric, 'searched_fields': list(LOSS_FIELDS),
               'other_settings_changed': False, 'grid_sha256': common.sha256_file(args.grid),
               'new_search_performed': True, 'historical_search_reconstructed': False, 'test_used_for_selection': False})
    print('SELECTED_PARAMETERS=' + str(selection / 'selected_parameters.json'))


if __name__ == '__main__':
    main()
