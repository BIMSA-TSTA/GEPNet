#!/usr/bin/env python3
"""One isolated smoke, historical-reproduction, or new-search task."""
from __future__ import annotations
import argparse
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from gepnet import fip_common as common
from gepnet.reproduction import all_tasks, smoke_tasks, task_by_id, json_read, json_write, validate_prior, command_for, HISTORICAL_PROFILE, TRAINING_PROFILE, input_fingerprint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['smoke', 'reproduce', 'search'], default='search')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--index', type=int)
    group.add_argument('--task-id', type=int)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--loss-grid', type=Path, default=ROOT / 'config/grid_search.json')
    args = parser.parse_args()
    choices = smoke_tasks() if args.mode == 'smoke' else all_tasks()
    if args.index is not None:
        if not 0 <= args.index < len(choices):
            raise ValueError('Task index out of range')
        task = choices[args.index]
    else:
        task = task_by_id(args.task_id)
    dosage = common.load_dosage_npz()
    prior_audit = validate_prior(task, dosage.marker_ids)
    output = ROOT / 'results' / args.mode / f'task_{task.task_id}'
    if args.mode == 'search':
        subprocess.run([sys.executable, str(ROOT / 'workflows/05_search_loss_weights.py'), '--task-id', str(task.task_id),
                        '--grid', str(args.loss_grid), '--device', args.device], check=True)
        settings = json_read(ROOT / 'results/search_selection' / f'task_{task.task_id}' / 'selected_parameters.json')['parameters']
    else:
        settings = json_read(HISTORICAL_PROFILE if args.mode == 'reproduce' else TRAINING_PROFILE)
    if args.mode == 'smoke':
        settings.update(epochs=2, patience=2, num_workers=0)
    context = {'mode': args.mode, 'parameters': settings, 'input_fingerprint': input_fingerprint(task), 'device': args.device}
    if args.mode == 'search':
        context['loss_grid_sha256'] = common.sha256_file(args.loss_grid)
    if (output / 'COMPLETE').is_file():
        if json_read(output / 'workflow_provenance.json').get('context') != context:
            raise ValueError('Completed result context changed; it must not be silently reused')
        for name in ['metrics.json', 'predictions_test.csv', 'preprocessing_summary.json']:
            if not (output / name).is_file():
                raise FileNotFoundError(f'Incomplete cached result: {output / name}')
        print(f'ALREADY_COMPLETE={output}; no overwrite or duplicate training')
        return
    command = command_for(task, output, settings, device=args.device)
    print('MODE=' + args.mode + '; ORIGINAL_TASK_ID=' + str(task.task_id), flush=True)
    subprocess.run(command, check=True)
    json_write(output / 'workflow_provenance.json', {'status': 'PASS', 'mode': args.mode,
               'context': context,
               'task': common.task_identity(task), 'prior_alignment': prior_audit, 'parameters': settings,
               'historical_search_reconstructed': False,
               'new_grid_search_performed': args.mode == 'search', 'smoke_not_performance_result': args.mode == 'smoke'})
    (output / 'COMPLETE').write_text('PASS\n')
    print(f'TASK_COMPLETE={output}')


if __name__ == '__main__':
    main()
