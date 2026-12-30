"""Registered static V4 mathematics on saved condition means, never CNNs.

Features are already transformed by the sealed static audit. NumPy operates on
at most 51 by seven float64 values; no sklearn or inference runtime is needed.
"""
from __future__ import annotations

import math
import statistics

import numpy as np

from energy_benchmark.benchmark.saved_results import TARGETS

ALPHAS = (0.1, 1.0, 10.0, 100.0)
CANDIDATES = {
    'expanded_v3_reference': ('original', ('ln_macs', 'ln_conv_linear_io', 'ln_batch')),
    'positive_core': ('log', ('ln_macs', 'ln_conv_linear_io', 'batch_is_2', 'batch_is_4')),
    'positive_operation_proxy': ('log', ('ln_macs', 'ln_conv_linear_io', 'batch_is_2', 'batch_is_4',
        'depthwise_mac_fraction', 'other_grouped_mac_fraction', 'ln1p_other_tensor_visits')),
}
POSITIVE = ('positive_core', 'positive_operation_proxy')
METHODS = ('training_median', *CANDIDATES, 'v4_joint_selection')


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def finite(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def context(rows: list[dict]) -> dict:
    ids = [r['condition_id'] for r in rows]
    require(len(ids) > 1 and len(set(ids)) == len(ids), 'Invalid training identities')
    return {'training_condition_ids': ids, 'training_model_names': sorted({r['model'] for r in rows}),
        'training_group_names': sorted({r['family_group'] for r in rows}), 'training_condition_count': len(rows),
        'training_architecture_count': len({r['model'] for r in rows}),
        'training_group_count': len({r['family_group'] for r in rows})}


def fit(rows: list[dict], candidate: str, target: str, alpha: float) -> dict:
    require(candidate in CANDIDATES and target in TARGETS and finite(alpha) and alpha in ALPHAS, 'Unregistered fit setting')
    mode, features = CANDIDATES[candidate]
    info = context(rows)
    require(all(finite(r[target]) and r[target] > 0 for r in rows), 'Targets must be finite positive means')
    require(all(finite(r[k]) for r in rows for k in features), 'Invalid transformed descriptor')
    x = np.asarray([[r[k] for k in features] for r in rows], dtype=np.float64)
    means = [statistics.mean(r[k] for r in rows) for k in features]
    raw_scales = [statistics.pstdev(r[k] for r in rows) for k in features]
    scales = [s or 1.0 for s in raw_scales]
    z = (x - means) / scales
    y = np.asarray([math.log(r[target]) if mode == 'log' else r[target] for r in rows], dtype=np.float64)
    intercept = statistics.mean(y.tolist())
    # Sum squared residuals + alpha * squared coefficients. Intercept unpenalized.
    coefficients = np.linalg.solve(z.T @ z + alpha * np.eye(len(features)), z.T @ (y - intercept))
    require(np.isfinite(coefficients).all(), 'Nonfinite Ridge coefficients')
    design = np.column_stack((np.ones(len(rows)), z))
    singular = np.linalg.svd(design, compute_uv=False)
    tolerance = float(singular[0] * max(design.shape) * np.finfo(np.float64).eps)
    return {'candidate': candidate, 'target': target, 'target_scale': mode, 'alpha': alpha, 'features': list(features),
        'means': means, 'scales': scales, 'intercept': intercept, 'coefficients': coefficients.tolist(),
        'diagnostics': {**info, 'constant_columns': [k for k, s in zip(features, raw_scales) if s == 0],
            'standardized_design_rank_including_intercept': int(np.sum(singular > tolerance)),
            'standardized_design_column_count_including_intercept': len(features) + 1,
            'rank_tolerance': tolerance, 'rank_rule': 'float64 SVD: s_max * max(n,p) * machine epsilon',
            'singular_values': singular.tolist(),
            'feature_ranges': {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in features}}}


def predict(fitted: dict, row: dict) -> float:
    require(all(finite(row[k]) for k in fitted['features']), 'Invalid prediction descriptor')
    value = fitted['intercept'] + math.fsum(c * (row[k] - m) / s for k, c, m, s in zip(
        fitted['features'], fitted['coefficients'], fitted['means'], fitted['scales'], strict=True))
    if fitted['target_scale'] == 'log':
        try:
            value = math.exp(value)
        except OverflowError as error:
            raise ValueError('Log-target prediction overflow') from error
        require(value > 0, 'Log-target prediction underflow')
    require(finite(value), 'Nonfinite prediction')
    return value  # Original-target references retain negative values.


def outside_ranges(fitted: dict, row: dict) -> dict:
    return {k: {'value': row[k], 'training_range': bounds}
            for k, bounds in fitted['diagnostics']['feature_ranges'].items() if not bounds[0] <= row[k] <= bounds[1]}


def scores(rows: list[dict]) -> dict:
    require(bool(rows) and all(finite(r['actual']) and r['actual'] > 0 and finite(r['predicted']) for r in rows), 'Invalid score rows')
    actual = [r['actual'] for r in rows]
    errors = [r['predicted'] - r['actual'] for r in rows]
    variance = math.fsum((a - statistics.mean(actual)) ** 2 for a in actual)
    return {'n': len(rows), 'mae': statistics.mean(abs(e) for e in errors),
        'rmse': math.sqrt(statistics.mean(e * e for e in errors)),
        'mape_percent': 100 * statistics.mean(abs(e) / a for e, a in zip(errors, actual)),
        'r2': 1 - math.fsum(e * e for e in errors) / variance if variance > 0 else None,
        'r2_unavailable_reason': None if variance > 0 else 'Constant target',
        'nonpositive_prediction_count': sum(r['predicted'] <= 0 for r in rows)}


def split_manifest(rows: list[dict]) -> list[dict]:
    context(rows)
    return [{'held_out_family': group,
        'training_condition_ids': [r['condition_id'] for r in rows if r['family_group'] != group],
        'held_out_condition_ids': [r['condition_id'] for r in rows if r['family_group'] == group]}
        for group in sorted({r['family_group'] for r in rows})]


def select(trials: list[dict], candidates: tuple[str, ...]) -> dict:
    allowed = [t for t in trials if t['candidate'] in candidates]
    require(bool(allowed), 'Missing registered selection trials')
    return min(allowed, key=lambda t: (t['equal_family_mae'], len(CANDIDATES[t['candidate']][1]), -t['alpha']))


def tune(rows: list[dict], target: str) -> list[dict]:
    folds = split_manifest(rows)
    require(len(folds) >= 3, 'Insufficient inner groups')
    trials = []
    for candidate in CANDIDATES:
        for alpha in ALPHAS:
            inner = []
            for fold in folds:
                train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
                validation = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
                fitted = fit(train, candidate, target, alpha)
                predictions = [predict(fitted, r) for r in validation]
                inner.append({**fold, 'fit': fitted,
                    'validation_predictions': [{'condition_id': r['condition_id'], 'actual': r[target],
                        'predicted': p, 'outside_training_range': outside_ranges(fitted, r)}
                        for r, p in zip(validation, predictions, strict=True)],
                    'mae': statistics.mean(abs(p - r[target]) for r, p in zip(validation, predictions, strict=True))})
            trials.append({'candidate': candidate, 'alpha': alpha,
                'equal_family_mae': statistics.mean(f['mae'] for f in inner), 'inner_folds': inner})
    return trials


def metrics(predictions: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            groups = [('family', k, [r for r in subset if r['family_group'] == k]) for k in sorted({r['family_group'] for r in subset})]
            groups += [('architecture', k, [r for r in subset if r['model'] == k]) for k in sorted({r['model'] for r in subset})]
            groups += [('batch', str(k), [r for r in subset if r['batch_size'] == k]) for k in (1, 2, 4)]
            family_mae = statistics.mean(scores(group)['mae'] for scope, _, group in groups if scope == 'family')
            groups.append(('pooled', 'pooled', subset))
            for scope, name, group in groups:
                result.append({'target': target, 'method': method, 'scope': scope, 'group': name, **scores(group),
                    'equal_family_mae': family_mae if scope == 'pooled' else None})
    return result


def batch_selection(predictions: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            for model in sorted({r['model'] for r in subset}):
                group = [r for r in subset if r['model'] == model]
                observed = min(group, key=lambda r: (r['actual'], r['batch_size']))
                forecast = min(group, key=lambda r: (r['predicted'], r['batch_size']))
                result.append({'target': target, 'method': method, 'model': model,
                    'observed_minimum_batch': observed['batch_size'], 'predicted_minimum_batch': forecast['batch_size'],
                    'match': observed['batch_size'] == forecast['batch_size'],
                    'predicted_tie': len({r['predicted'] for r in group}) < len(group),
                    'tie_rule': 'smallest batch for exact equal predictions; descriptive only'})
    return result


def evaluate(rows: list[dict]) -> dict:
    folds = split_manifest(rows)
    require(len(folds) == 6, 'V4 requires six outer groups')
    predictions, fits = [], []
    for fold in folds:
        train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
        test = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
        for target in TARGETS:
            trials = tune(train, target)
            joint = select(trials, POSITIVE)
            selected = {name: select(trials, (name,)) for name in CANDIDATES}
            fitted = {name: fit(train, name, target, choice['alpha']) for name, choice in selected.items()}
            median = statistics.median(r[target] for r in train)
            fits.append({**fold, 'target': target, 'inner_trials': trials,
                'joint_selection': {k: joint[k] for k in ('candidate', 'alpha', 'equal_family_mae')},
                'individual_selected_fits': fitted, 'training_target_median': median, 'training_context': context(train)})
            for row in test:
                for method in METHODS:
                    chosen = joint['candidate'] if method == 'v4_joint_selection' else method
                    value = median if method == 'training_median' else predict(fitted[chosen], row)
                    residual = value - row[target]
                    predictions.append({'condition_id': row['condition_id'], 'model': row['model'],
                        'batch_size': row['batch_size'], 'family_group': row['family_group'], 'target': target, 'method': method,
                        'selected_candidate': chosen, 'selected_alpha': None if method == 'training_median' else fitted[chosen]['alpha'],
                        'actual': row[target], 'predicted': value, 'residual': residual, 'absolute_error': abs(residual),
                        'observed_repeat_sample_sd': row[target + '_sample_sd'], 'observed_repeat_cv_percent': row[target + '_cv_percent'],
                        'outside_training_range': {} if method == 'training_median' else outside_ranges(fitted[chosen], row)})
    return {'folds': folds, 'fits': fits, 'predictions': predictions, 'metrics': metrics(predictions),
        'batch_selection': batch_selection(predictions)}


def final_fit(rows: list[dict]) -> dict:
    """Select only by six-group inner MAE, never by the reported outer scores."""
    targets = {}
    for target in TARGETS:
        trials = tune(rows, target)
        choice = select(trials, POSITIVE)
        reference = select(trials, ('expanded_v3_reference',))
        targets[target] = {'joint_selection': {k: choice[k] for k in ('candidate', 'alpha', 'equal_family_mae')},
            'fit': fit(rows, choice['candidate'], target, choice['alpha']),
            'expanded_v3_reference': fit(rows, reference['candidate'], target, reference['alpha']),
            'training_target_median': statistics.median(r[target] for r in rows), 'selection_trials': trials}
    return {'training_context': context(rows), 'targets': targets}
