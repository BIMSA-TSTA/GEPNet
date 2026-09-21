"""Methods-locked loss search; all other settings come from the existing profile."""
from __future__ import annotations
import math

LOSS_FIELDS = ('pcc_loss_weight', 'mse_loss_weight')
GRID_FIELD = 'loss_lambda'
METHODS_LOSS_LAMBDAS = (0.50, 0.60, 0.70, 0.75, 0.80, 0.90)
SCORE_FIELDS = {
    'validation_rmse': 'best_validation_rmse',
    'validation_macro_pcc': 'validation_macro_pcc',
}


def loss_weights(loss_lambda):
    """Return the paired weights defined by the Methods section."""
    value = float(loss_lambda)
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError('loss_lambda must be finite and strictly between zero and one')
    return {
        GRID_FIELD: value,
        'pcc_loss_weight': 2.0 * value,
        'mse_loss_weight': 2.0 * (1.0 - value),
    }


def methods_loss_candidates():
    """Return the six paired candidates; this is not a Cartesian product."""
    return [loss_weights(value) for value in METHODS_LOSS_LAMBDAS]


def loss_grid_parameters(base, grid):
    dimensions = grid.get('parameters', {})
    if set(dimensions) != {GRID_FIELD}:
        raise ValueError('Only the Methods balance parameter loss_lambda may be searched')
    if set(grid) - {'description', 'parameters'}:
        raise ValueError('Other training settings must stay in the existing profile')
    if base.get('checkpoint_metric') not in SCORE_FIELDS:
        raise ValueError('Unsupported existing checkpoint metric')
    values = dimensions[GRID_FIELD]
    if not isinstance(values, list) or not values:
        raise ValueError(f'Empty or invalid grid for {GRID_FIELD}')
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not math.isfinite(value) or not 0.0 < value < 1.0 for value in values):
        raise ValueError('loss_lambda values must be finite numbers strictly between zero and one')
    if len(set(values)) != len(values):
        raise ValueError(f'Duplicate candidates: {GRID_FIELD}')
    return [{**base, **loss_weights(loss_lambda)} for loss_lambda in values]


def validation_score(summary, checkpoint_metric):
    if summary.get('test_evaluation_performed') is not False:
        raise ValueError('Search trials must not evaluate the test set')
    if summary.get('checkpoint_metric') != checkpoint_metric:
        raise ValueError('Trial changed the existing checkpoint rule')
    score = float(summary[SCORE_FIELDS[checkpoint_metric]])
    if not math.isfinite(score):
        raise ValueError('Nonfinite validation selection score')
    return score


def select_loss_trial(trials, checkpoint_metric):
    if not trials or checkpoint_metric not in SCORE_FIELDS:
        raise ValueError('No trials or unsupported checkpoint rule')
    for trial in trials:
        if not math.isfinite(float(trial['validation_selection_score'])):
            raise ValueError('Nonfinite trial score')
    if checkpoint_metric == 'validation_rmse':
        return min(trials, key=lambda t: (t['validation_selection_score'], t['trial']))
    return max(trials, key=lambda t: (t['validation_selection_score'], -t['trial']))
