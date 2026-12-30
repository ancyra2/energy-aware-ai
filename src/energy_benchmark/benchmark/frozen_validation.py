"""Pure arithmetic for one preserved prospective comparison, without fitting."""
from __future__ import annotations

import math
import statistics

from energy_benchmark.benchmark.saved_results import TARGETS

METHODS = ('v4_joint_selection', 'expanded_v3_reference', 'training_median', 'frozen_old_data_v3')


def require(condition: bool, reason: str) -> None:
    if not condition: raise ValueError(reason)


def finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def compare(conditions: list[dict], forecasts: list[dict]) -> list[dict]:
    by_id = {r['condition_id']: r for r in conditions}
    require(len(conditions) == len(by_id) == 9, 'Exactly nine distinct prospective conditions required')
    expected = {(key, target, method) for key in by_id for target in TARGETS for method in METHODS}
    require(len(forecasts) == 72 and {(r['condition_id'], r['target'], r['method']) for r in forecasts} == expected,
        'Missing/extra/duplicate sealed forecasts')
    rows = []
    for forecast in forecasts:
        observed = by_id[forecast['condition_id']]
        require(all(forecast[k] == observed[k] and type(forecast[k]) is type(observed[k])
            for k in ('model', 'batch_size', 'checkpoint_sha256')), 'Forecast/observation identity differs')
        require(forecast['actual'] is None and finite(forecast['predicted']), 'Forecast must be unchanged and finite with actual null')
        require(forecast['nonpositive_prediction'] is (forecast['predicted'] <= 0), 'Nonpositive reference flag changed')
        target = observed[forecast['target']]
        actual = target['mean']
        require(finite(actual) and actual > 0 and observed['repeat_count'] == 3 and len(target['values']) == 3, 'Invalid observed repeat mean')
        residual = forecast['predicted'] - actual
        rows.append({**forecast, 'actual': actual, 'repeat_values': list(target['values']),
            'repeat_sample_sd': target['sample_stddev'], 'repeat_cv_percent': target['cv_percent'],
            'run_ids': list(observed['run_ids']), 'residual_predicted_minus_actual': residual,
            'absolute_error': abs(residual), 'signed_percentage_error': 100 * residual / actual})
    require(len({r['model'] for r in rows}) == len({r['family_group'] for r in rows}) == 3, 'Three test architecture/family groups required')
    for model in {r['model'] for r in rows}:
        require(len({r['family_group'] for r in rows if r['model'] == model}) == 1, 'Test family assignment differs between forecasts')
    return rows


def scores(rows: list[dict]) -> dict:
    require(bool(rows) and all(finite(r['actual']) and r['actual'] > 0 and finite(r['predicted']) for r in rows), 'Invalid held-out score values')
    actual = [r['actual'] for r in rows]
    errors = [r['predicted'] - r['actual'] for r in rows]
    mean = statistics.mean(actual)
    variance_sum = math.fsum((v - mean) ** 2 for v in actual)
    return {'n': len(rows), 'mae': statistics.mean(abs(v) for v in errors),
        'rmse': math.sqrt(statistics.mean(v * v for v in errors)),
        'mape_percent': 100 * statistics.mean(abs(e) / a for e, a in zip(errors, actual)),
        'r2': 1 - math.fsum(v * v for v in errors) / variance_sum if variance_sum > 0 else None,
        'r2_unavailable_reason': None if variance_sum > 0 else 'Constant target',
        'mean_signed_error': statistics.mean(errors), 'nonpositive_prediction_count': sum(r['predicted'] <= 0 for r in rows)}


def metrics(rows: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in rows if r['target'] == target and r['method'] == method]
            require(len(subset) == 9 and len({r['condition_id'] for r in subset}) == 9, 'Score coverage differs')
            groups = [('family', k, [r for r in subset if r['family_group'] == k]) for k in sorted({r['family_group'] for r in subset})]
            family_mae = statistics.mean(scores(group)['mae'] for _, _, group in groups)
            groups += [('architecture', k, [r for r in subset if r['model'] == k]) for k in sorted({r['model'] for r in subset})]
            groups += [('batch', str(k), [r for r in subset if r['batch_size'] == k]) for k in (1, 2, 4)]
            groups.append(('pooled', 'pooled', subset))
            for scope, name, group in groups:
                result.append({'target': target, 'method': method, 'scope': scope, 'group': name,
                    **scores(group), 'equal_family_mae': family_mae if scope == 'pooled' else None})
    return result


def batch_selection(rows: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in rows if r['target'] == target and r['method'] == method]
            for model in sorted({r['model'] for r in subset}):
                group = [r for r in subset if r['model'] == model]
                require(len(group) == 3 and {r['batch_size'] for r in group} == {1, 2, 4}, 'Batch comparison coverage differs')
                observed = min(group, key=lambda r: (r['actual'], r['batch_size']))
                predicted = min(group, key=lambda r: (r['predicted'], r['batch_size']))
                result.append({'target': target, 'method': method, 'model': model,
                    'observed_minimum_batch': observed['batch_size'], 'predicted_minimum_batch': predicted['batch_size'],
                    'match': observed['batch_size'] == predicted['batch_size'],
                    'observed_exact_tie': sum(r['actual'] == observed['actual'] for r in group) > 1,
                    'predicted_exact_tie': sum(r['predicted'] == predicted['predicted'] for r in group) > 1,
                    'observed_cost_at_predicted_batch': predicted['actual'], 'observed_minimum_mean': observed['actual'],
                    'tie_rule': 'smallest batch for exact equal minima; descriptive only'})
    return result
