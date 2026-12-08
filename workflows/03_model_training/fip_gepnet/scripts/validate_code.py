#!/usr/bin/env python3
"""Syntax, unit tests, and optional real model forward/backward checks."""
from __future__ import annotations
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[1]


def checked(command):
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    if result.returncode:
        print(result.stdout + result.stderr, file=sys.stderr)
        raise SystemExit(result.returncode)
    return result.stdout + result.stderr


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-torch', action='store_true')
    args = parser.parse_args()
    python_files = list(ROOT.rglob('*.py'))
    for path in python_files:
        ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    shell_files = list((ROOT / 'scripts').glob('*.sh')) + list((ROOT / 'slurm').glob('*.slurm'))
    for path in shell_files:
        checked(['bash', '-n', str(path)])
    unit_output = checked([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_*.py'])
    if 'OK' not in unit_output:
        raise ValueError('Unit tests did not report OK')
    grid_output = checked([sys.executable, 'scripts/grid_search.py', '--task-id', '10', '--dry-run'])
    torch_available = importlib.util.find_spec('torch') is not None
    if torch_available:
        checked([sys.executable, 'tests/architecture_check.py'])
        model_check = 'PASS_CPU_FORWARD_BACKWARD'
    else:
        model_check = 'NOT_RUN_MISSING_PYTORCH'
    report = {'syntax_and_cpu_tests': 'PASS', 'python_files_parsed': len(python_files),
              'shell_files_parsed': len(shell_files), 'unit_tests': 'PASS',
              'grid_dry_run': grid_output.strip(), 'model_check': model_check,
              'real_FIP_training_performed': False,
              'next_step': 'Normal training entry is train.py; these checks do not perform a real grid search'}
    print(json.dumps(report, indent=2))
    if args.require_torch and not torch_available:
        raise SystemExit('PyTorch is required for the requested model check')


if __name__ == '__main__':
    main()
