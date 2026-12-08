#!/usr/bin/env python3
"""Complete cell-level Friedman and Holm-adjusted Wilcoxon tests for every baseline."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

ROOT = Path('/Users/zhangyuchen/Desktop/GEPnet/010_011')
SOURCE = ROOT / 'all_baselines_cell_results.csv'
OUT = ROOT / 'reviewer13_statistics'
OUT.mkdir(exist_ok=True)
MODEL_ORDER = ['GEPNet', 'LightGBM', 'XGBoost', 'RF', 'HistGB', 'EXGEP', 'GEFormer', 'GBLUP', 'Reaction norm', 'Genotype mean']
COMMON_MODELS = MODEL_ORDER[:-1]
BASELINES = MODEL_ORDER[1:]


def rank_biserial(delta):
    d = np.asarray(delta, float)
    d = d[np.isfinite(d) & (d != 0)]
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def holm(rows):
    order = np.argsort([r['p_raw'] for r in rows])
    running = 0.0
    m = len(rows)
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * rows[idx]['p_raw'])
        running = max(running, value)
        rows[idx]['p_holm'] = running
    return rows


d = pd.read_csv(SOURCE)
assert list(d.columns) == ['dataset', 'scenario', 'trait', 'cell', 'model', 'group', 'macro_pcc', 'se', 'n_units', 'source']
assert not d.duplicated(['cell', 'model']).any()
assert d['cell'].nunique() == 20
assert set(d['model']) == set(MODEL_ORDER)
assert np.isfinite(d['macro_pcc']).all()
wide = d.pivot(index='cell', columns='model', values='macro_pcc')
assert wide[COMMON_MODELS].notna().all().all()
assert wide.loc[:, COMMON_MODELS].shape == (20, 9)
assert wide['Genotype mean'].notna().sum() == 10
meta = d.drop_duplicates('cell').set_index('cell')[['dataset', 'scenario', 'trait']]
assert (meta.loc[wide['Genotype mean'].notna(), 'scenario'] == 'ENV').all()
assert wide.loc[meta['scenario'].eq('ENV'), 'Genotype mean'].notna().all()

# Check consistency with the earlier three-baseline analysis before replacing it.
previous = pd.read_csv(ROOT / 'Fig23_with_new_baselines_package_20261126_extracted/Fig23_with_new_baselines_20261126/data/Fig23_vs_new_baselines_check.csv')
previous_cells = previous['dataset'] + '-' + previous['scenario'] + '-' + previous['trait']
aligned = wide.reindex(previous_cells)
for old, new in [('gepnet', 'GEPNet'), ('gblup', 'GBLUP'), ('reaction_norm', 'Reaction norm')]:
    difference = np.nanmax(np.abs(previous[old].to_numpy(float) - aligned[new].to_numpy(float)))
    assert difference < 1e-3, (old, difference)
    print(f'Maximum source-precision difference for {new}: {difference:.9g}')
print('Consistency with previous GEPNet/GBLUP/reaction-norm values: PASS; the new complete CSV is authoritative')

rows = []
paired_rows = []
for baseline in BASELINES:
    q = wide[['GEPNet', baseline]].dropna()
    delta = (q['GEPNet'] - q[baseline]).to_numpy(float)
    test = stats.wilcoxon(delta, alternative='two-sided', zero_method='wilcox', method='auto')
    row = {
        'comparison': f'GEPNet - {baseline}',
        'baseline': baseline,
        'n_pairs': len(delta),
        'mean_delta': float(delta.mean()),
        'median_delta': float(np.median(delta)),
        'wilcoxon_w': float(test.statistic),
        'p_raw': float(test.pvalue),
        'rank_biserial': rank_biserial(delta),
        'wins': int((delta > 0).sum()),
        'losses': int((delta < 0).sum()),
        'ties': int((delta == 0).sum()),
        'analysis_unit': 'dataset x trait x scenario cell mean',
        'multiple_testing': 'Holm across 9 GEPNet-baseline comparisons',
    }
    rows.append(row)
    for cell in q.index:
        paired_rows.append({
            'cell': cell,
            'dataset': meta.loc[cell, 'dataset'],
            'scenario': meta.loc[cell, 'scenario'],
            'trait': meta.loc[cell, 'trait'],
            'baseline': baseline,
            'gepnet': q.loc[cell, 'GEPNet'],
            'baseline_value': q.loc[cell, baseline],
            'delta': q.loc[cell, 'GEPNet'] - q.loc[cell, baseline],
        })
rows = holm(rows)
summary = pd.DataFrame(rows)
summary.to_csv(OUT / 'all_baseline_wilcoxon_holm.csv', index=False)
paired_cells = pd.DataFrame(paired_rows)
paired_cells.to_csv(OUT / 'all_baseline_paired_cells.csv', index=False)

friedman_rows = []
f_all = stats.friedmanchisquare(*(wide[m].to_numpy(float) for m in COMMON_MODELS))
friedman_rows.append({
    'test': 'Nine models across all 20 cells',
    'models': ', '.join(COMMON_MODELS),
    'n_cells': 20,
    'statistic': float(f_all.statistic),
    'df': 8,
    'p_value': float(f_all.pvalue),
})
env = wide.loc[meta['scenario'].eq('ENV'), MODEL_ORDER]
f_env = stats.friedmanchisquare(*(env[m].to_numpy(float) for m in MODEL_ORDER))
friedman_rows.append({
    'test': 'Ten models across 10 EnvGen cells, including genotype mean',
    'models': ', '.join(MODEL_ORDER),
    'n_cells': 10,
    'statistic': float(f_env.statistic),
    'df': 9,
    'p_value': float(f_env.pvalue),
})
friedman = pd.DataFrame(friedman_rows)
friedman.to_csv(OUT / 'all_baseline_friedman.csv', index=False)

# Deliver a self-contained workbook with inputs, paired deltas and test outputs.
wb = Workbook()
wb.remove(wb.active)
sheets = [
    ('Summary', summary),
    ('Friedman', friedman),
    ('Paired cells', paired_cells),
    ('Source cell results', d),
    ('Analysis notes', pd.DataFrame([
        {'item': 'Source file', 'value': SOURCE.name},
        {'item': 'Primary unit', 'value': 'dataset x trait x scenario cell mean; 20 cells'},
        {'item': 'Primary omnibus', 'value': 'Friedman across GEPNet and 8 baselines available in all 20 cells'},
        {'item': 'EnvGen omnibus', 'value': 'Friedman across 10 models in 10 EnvGen cells, including genotype mean'},
        {'item': 'Pairwise tests', 'value': 'Two-sided Wilcoxon signed-rank; zero_method=wilcox; method=auto'},
        {'item': 'Multiplicity', 'value': 'Holm correction across all 9 GEPNet-baseline comparisons'},
        {'item': 'Interpretation', 'value': 'Cell-level tests; individual test environments are not treated as independent replicates'},
    ])),
]
for sheet_name, frame in sheets:
    ws = wb.create_sheet(sheet_name)
    ws.sheet_view.showGridLines = False
    for row in [list(frame.columns)] + frame.itertuples(index=False, name=None):
        ws.append(list(row))
    for cell in ws[1]:
        cell.font = Font(bold=True, color='FFFFFF')
        cell.fill = PatternFill('solid', fgColor='31546A')
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    ws.freeze_panes = 'A2'
    ws.auto_filter.ref = ws.dimensions
    for col_idx, column in enumerate(frame.columns, 1):
        values = [str(column)] + [str(v) for v in frame[column].head(200) if pd.notna(v)]
        width = min(65, max(11, max(map(len, values), default=10) + 2))
        ws.column_dimensions[get_column_letter(col_idx)].width = width
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            if isinstance(cell.value, float):
                cell.number_format = '0.000000'
            cell.alignment = Alignment(vertical='top', wrap_text=sheet_name in ('Analysis notes', 'Friedman'))

xlsx_path = ROOT / 'reviewer13_all_baselines_statistics.xlsx'
wb.save(xlsx_path)

print('\nFRIEDMAN TESTS')
print(friedman[['test', 'n_cells', 'statistic', 'df', 'p_value']].to_string(index=False))
print('\nALL PAIRWISE TESTS; HOLM ACROSS 9 COMPARISONS')
print(summary[['baseline', 'n_pairs', 'mean_delta', 'wins', 'losses', 'rank_biserial', 'p_raw', 'p_holm']].to_string(index=False))
print('\nWROTE', xlsx_path)
