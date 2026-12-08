#!/usr/bin/env python3
"""Count GABI training, validation and test records from the frozen partitions."""

import argparse
import csv
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path


MANIFESTS = ('gabi_temporal_tasks.csv', 'gabi_fig23_tasks.csv')
HOLDOUTS = {'temporal': 'T', 'spatial': 'S', 'spatiotemporal': 'ST'}
PARTITIONS = ('train', 'validation', 'test')
MATERIAL_FIELDS = ('material_id', 'material', 'genotype_id', 'cultivar_id',
                   'cultivar', 'line', 'variety', 'hybrid', 'genotype')
ENVIRONMENT_FIELDS = ('environment_id', 'environment', 'env_id', 'env',
                      'yearsite_uid', 'location_year')


def resolve_file(value, roots):
    path = Path(value).expanduser()
    for directory in roots:
        for candidate in (directory / path, directory / path.name):
            if candidate.is_file():
                return candidate.resolve()
    raise FileNotFoundError(value)


def find_column(headers, candidates, path):
    fields = {field.strip().lower(): field for field in headers}
    for candidate in candidates:
        if candidate in fields:
            return fields[candidate]
    raise ValueError(f'{path}: expected one of {candidates}, found {headers}')


@lru_cache(maxsize=None)
def partition_counts(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = csv.DictReader(handle)
        if not rows.fieldnames:
            raise ValueError(f'{path}: missing CSV header')
        material = find_column(rows.fieldnames, MATERIAL_FIELDS, path)
        environment = find_column(rows.fieldnames, ENVIRONMENT_FIELDS, path)
        n_records = 0
        materials, environments = set(), set()
        for row in rows:
            if not row.get(material) or not row.get(environment):
                raise ValueError(f'{path}: missing material or environment at row {rows.line_num}')
            n_records += 1
            materials.add(row[material].strip())
            environments.add(row[environment].strip())
    return n_records, len(materials), len(environments)


def collect_counts(root):
    roots = (root, root.parent / 'fig2_fig3_gabi_v15_temporal_seed3407',
             root.parent / 'fig2_fig3_abc_exgepstylebase_7models_seed3407')
    seen, output = set(), []
    for manifest in MANIFESTS:
        with (root / 'manifests' / manifest).open(encoding='utf-8-sig', newline='') as handle:
            for row in csv.DictReader(handle):
                available = row.get('available', 'true').strip().lower()
                if available not in {'true', 'yes', '1'}:
                    continue
                paths = [resolve_file(row[f'{part}_csv'], roots) for part in PARTITIONS]
                if tuple(paths) in seen:
                    continue
                seen.add(tuple(paths))
                task = row['scenario'].strip().lower()
                suffix = f'_{task}'
                family_label = row['scenario_family'].strip().lower()
                if not family_label.endswith(suffix):
                    raise ValueError(f'Inconsistent scenario family: {family_label}')
                family = family_label.removesuffix(suffix)
                holdout = HOLDOUTS[family]
                split_id = paths[2].parent.name
                counts = [value for path in paths for value in partition_counts(path)]
                output.append([holdout, task.upper(), row['trait'], split_id, *counts])
    return sorted(output, key=lambda row: (('S', 'T', 'ST').index(row[0]), *row[1:4]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gabi-root', type=Path,
                        default=Path.home() / 'g+e/fig2_fig3_gabi_v21_temporal_seed3407')
    parser.add_argument('--output', type=Path, default=Path('GABI_S_T_ST_fold_sizes.csv'))
    args = parser.parse_args()
    counts = collect_counts(args.gabi_root.expanduser().resolve())
    if not counts:
        parser.error('No available GABI folds were found.')
    fields = ['holdout', 'task', 'trait', 'fold_id']
    fields.extend(f'{part}_{metric}' for part in PARTITIONS
                  for metric in ('records', 'materials', 'environments'))
    with args.output.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(counts)
    print(f'{len(counts)} trait-fold rows saved to {args.output}')
    print(dict(Counter((row[0], row[1]) for row in counts)))
    if len(counts) != 260:
        print('The audited study inventory listed 260 trait-fold rows. Check the manifest version.', file=sys.stderr)


if __name__ == '__main__':
    main()
