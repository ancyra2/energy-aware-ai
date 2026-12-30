"""Bounded exploratory mathematical methods on saved Pi data, no hardware."""
from __future__ import annotations

import math
import statistics
from collections.abc import Callable

import numpy as np

from energy_benchmark.benchmark import static_prediction_v5 as v5

TARGETS, CORE, require = v5.TARGETS, v5.CORE, v5.require
RAW = ('conv_gmacs', 'linear_gmacs', 'parameter_storage_mib', 'io_million_elements', 'batch_is_2', 'batch_is_4')
GRIDS = {
    'training_median': [{}], 'ols_original': [{}],
    'ridge_original': [{'alpha': a} for a in (.1, 1., 10., 100.)],
    'ridge_log': [{'alpha': a} for a in (.1, 1., 10., 100.)],
    'raw_additive_ridge': [{'alpha': a} for a in (.1, 1., 10., 100.)],
    'huber_log': [{'alpha': a} for a in (.1, 1., 10., 100.)],
    'quadratic_log': [{'alpha': a} for a in (1., 10., 100., 1000.)],
    'rbf_log': [{'alpha': a, 'gamma': g} for g in (1 / 24, 1 / 6) for a in (.1, 1., 10.)],
    'knn_log': [{'k': k} for k in (3, 9)],
}
METHODS = (*GRIDS, 'nested_method_selection')
HUBER = {'threshold_multiplier': 1.35, 'threshold_scale': 'training_log_target_population_sd_or_one',
         'max_iterations': 500, 'relative_coefficient_tolerance': 1e-9}
Audit = Callable[[dict], dict]


def validate_config(config: dict) -> None:
    require(config['schema_version'] == '1.0' and config['protocol_id'] == 'pi5-static-method-comparison-v1'
            and config['status'] == 'exploratory_known_outcomes'
            and config['hardware_execution_enabled'] is False and config['thesis_editing_enabled'] is False,
            'Comparison must be exploratory/offline without thesis editing')
    require(config['rows'] == 60 and config['architectures'] == 20 and config['retained_runs'] == 180
            and config['targets'] == list(TARGETS) and config['grouping'] == 'unchanged_v5_eight_groups',
            'Unregistered evidence boundary')
    require(config['methods'] == GRIDS and list(config['methods']) == list(GRIDS), 'Method/grid expansion prohibited')
    require(config['huber'] == HUBER and config['quadratic']['columns'] == 24, 'Unregistered basis/robust settings')
    require(config['limits'] == {'all_labels_previously_observed': True, 'local_physical_validation': False,
            'no_post_score_search_expansion': True, 'no_word_or_formal_thesis_report': True,
            'no_new_benchmark_or_runtime_features': True}, 'Unregistered scope limits')
    require(config['evaluation'] == {
        'outer': 'leave_one_v5_group_out', 'inner': 'leave_one_remaining_v5_group_out',
        'selection': 'original_unit_equal_group_mae',
        'exact_ties': 'fixed_method_order_then_larger_alpha_then_smaller_gamma_then_larger_k',
        'standardization': 'training_only_population_sd_constant_scale_one',
        'fit_row_weights': 'equal_condition_rows', 'report_joint_selection': True,
        'target_backtransform': 'exp_only_for_log_methods', 'negative_original_target_predictions': 'retain_and_count',
        'failure_policy': 'stop_and_preserve_error_no_silent_candidate_drop'}, 'Unregistered evaluation rule')


def build_rows(dataset: dict, v5_config: dict, config: dict) -> list[dict]:
    validate_config(config)
    rows = v5.build_rows(dataset, v5_config)
    models = {r['model']: r for r in dataset['models']}
    for row in rows:
        model = models[row['model']]
        io = model['activation_io_elements_per_image']
        require(v5.historical.finite(io) and io > 0 and math.isclose(math.log(io), row['ln_conv_linear_io'],
                rel_tol=1e-12, abs_tol=1e-12), 'Saved logical IO reconciliation differs')
        row.update(conv_gmacs=model['conv_macs'] / 1e9, linear_gmacs=model['linear_macs'] / 1e9,
                   parameter_storage_mib=model['fp32_parameter_storage_bytes'] / 2 ** 20,
                   io_million_elements=io / 1e6)
    return rows


def representation(row: dict, method: str) -> dict[str, float]:
    require(method in GRIDS, 'Unregistered mathematical method')
    if method == 'training_median':
        return {}
    result = {k: row[k] for k in (RAW if method == 'raw_additive_ridge' else CORE)}
    if method == 'quadratic_log':
        result.update({k + '^2': row[k] ** 2 for k in CORE[:4]})
        result.update({a + '*' + b: row[a] * row[b] for i, a in enumerate(CORE[:4]) for b in CORE[i + 1:4]})
        result.update({a + '*' + b: row[a] * row[b] for a in CORE[:4] for b in CORE[4:]})
        require(len(result) == 24, 'Quadratic basis differs')
    require(all(v5.historical.finite(v) for v in result.values()), 'Invalid representation')
    return result


def kernel(a: np.ndarray, b: np.ndarray, gamma: float) -> np.ndarray:
    # Direct differences avoid negative roundoff squared distances and clipping.
    return np.exp(-gamma * np.sum((a[:, None, :] - b[None, :, :]) ** 2, axis=2))


def fit(rows: list[dict], method: str, target: str, params: dict) -> dict:
    require(method in GRIDS and params in GRIDS[method] and target in TARGETS, 'Unregistered method/parameters/target')
    rows = sorted(rows, key=lambda r: r['condition_id'])
    context = v5.historical.context(rows)
    require(all(v5.historical.finite(r[target]) and r[target] > 0 for r in rows), 'Finite positive training labels required')
    fitted = {'method': method, 'target': target, 'params': dict(params), 'diagnostics': context}
    if method == 'training_median':
        return {**fitted, 'target_scale': 'original', 'value': statistics.median(r[target] for r in rows), 'features': []}
    mapped = [representation(r, method) for r in rows]
    features = list(mapped[0])
    means = [statistics.mean(r[k] for r in mapped) for k in features]
    raw_scales = [statistics.pstdev(r[k] for r in mapped) for k in features]
    scales = [s or 1. for s in raw_scales]
    z = (np.asarray([[r[k] for k in features] for r in mapped]) - means) / scales
    mode = 'log' if method.endswith('_log') or method == 'ridge_log' else 'original'
    # quadratic_log / huber_log / rbf_log / knn_log use log targets too.
    y = np.asarray([math.log(r[target]) if mode == 'log' else r[target] for r in rows])
    intercept = statistics.mean(y.tolist())
    singular = np.linalg.svd(np.column_stack((np.ones(len(rows)), z)), compute_uv=False)
    tolerance = float(singular[0] * max(len(rows), len(features) + 1) * np.finfo(float).eps)
    fitted.update(target_scale=mode, features=features, means=means, scales=scales, intercept=intercept)
    fitted['diagnostics'].update(constant_columns=[k for k, s in zip(features, raw_scales) if s == 0],
        feature_ranges={k: [min(r[k] for r in mapped), max(r[k] for r in mapped)] for k in features},
        design_rank_including_intercept=int(np.sum(singular > tolerance)),
        design_column_count_including_intercept=len(features) + 1, rank_tolerance=tolerance,
        rank_rule='float64 SVD s_max * max(n,p) * epsilon', singular_values=singular.tolist())
    if method == 'rbf_log':
        matrix = kernel(z, z, params['gamma'])
        column_means = matrix.mean(axis=0)
        grand_mean = float(matrix.mean())
        centered = matrix - column_means[None, :] - column_means[:, None] + grand_mean
        dual = np.linalg.solve(centered + params['alpha'] * np.eye(len(rows)), y - intercept)
        fitted.update(training_z=z.tolist(), kernel_column_means=column_means.tolist(),
                      kernel_grand_mean=grand_mean, dual_coefficients=dual.tolist())
    elif method == 'knn_log':
        require(params['k'] <= len(rows), 'k exceeds training-condition count')
        fitted.update(training_z=z.tolist(), training_transformed_targets=y.tolist())
    else:
        if method == 'ols_original':
            coefficients = np.linalg.lstsq(z, y - intercept, rcond=None)[0]
            fitted['diagnostics']['ols_rank_rule'] = 'numpy lstsq rcond=None; minimum-norm solution'
        else:
            coefficients = np.linalg.solve(z.T @ z + params['alpha'] * np.eye(len(features)), z.T @ (y - intercept))
        if method == 'huber_log':
            design = np.column_stack((np.ones(len(rows)), z))
            penalty = np.diag([0., *([params['alpha']] * len(features))])
            threshold = HUBER['threshold_multiplier'] * (statistics.pstdev(y.tolist()) or 1.)
            beta = np.concatenate(([intercept], coefficients))
            for iteration in range(1, HUBER['max_iterations'] + 1):
                residual = y - design @ beta
                weights = np.asarray([min(1., threshold / abs(r)) if r else 1. for r in residual])
                updated = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                                          design.T @ (weights * y))
                delta = float(np.linalg.norm(updated - beta) / (1 + np.linalg.norm(beta)))
                beta = updated
                if delta <= HUBER['relative_coefficient_tolerance']:
                    break
            else:
                raise ValueError('Huber IRLS did not converge within registered iteration ceiling')
            residual = y - design @ beta
            weights = np.asarray([min(1., threshold / abs(r)) if r else 1. for r in residual])
            gradient = design.T @ (weights * residual) - penalty @ beta
            fitted.update(intercept=float(beta[0]), huber_threshold=threshold,
                          huber_final_weights=weights.tolist(), huber_iterations=iteration,
                          huber_relative_coefficient_change=delta, huber_converged=True,
                          huber_normal_equation_max_abs=float(np.max(np.abs(gradient))))
            coefficients = beta[1:]
        fitted['coefficients'] = coefficients.tolist()
    vectors = [fitted.get('coefficients', []), fitted.get('dual_coefficients', [])]
    require(all(v5.historical.finite(v) for vector in vectors for v in vector), 'Nonfinite coefficients')
    return fitted


def transformed_value(fitted: dict, row: dict) -> float:
    method = fitted['method']
    if method == 'training_median':
        return fitted['value']
    mapped = representation(row, method)
    z = np.asarray([(mapped[k] - mean) / scale for k, mean, scale in
                    zip(fitted['features'], fitted['means'], fitted['scales'], strict=True)])
    if method == 'rbf_log':
        cross = kernel(z[None, :], np.asarray(fitted['training_z']), fitted['params']['gamma'])[0]
        centered = cross - fitted['kernel_column_means'] - cross.mean() + fitted['kernel_grand_mean']
        return fitted['intercept'] + float(centered @ np.asarray(fitted['dual_coefficients']))
    if method == 'knn_log':
        distances = [math.fsum((float(a) - b) ** 2 for a, b in zip(z, other)) for other in fitted['training_z']]
        # Accurate summation avoids column-order roundoff breaking equal distances.
        # Training is sorted by condition ID, so index is the registered tie rule.
        nearest = sorted(range(len(distances)), key=lambda i: (distances[i], i))[:fitted['params']['k']]
        return statistics.mean(fitted['training_transformed_targets'][int(i)] for i in nearest)
    return fitted['intercept'] + math.fsum(c * float(v) for c, v in zip(fitted['coefficients'], z, strict=True))


def predict(fitted: dict, row: dict) -> float:
    value = transformed_value(fitted, row)
    if fitted['target_scale'] == 'log':
        try:
            value = math.exp(value)
        except OverflowError as error:
            raise ValueError('Log-target overflow; no clipping permitted') from error
        require(value > 0, 'Log-target underflow; no clipping permitted')
    require(v5.historical.finite(value), 'Nonfinite prediction')
    return value


def outside_ranges(fitted: dict, row: dict) -> dict:
    mapped = representation(row, fitted['method'])
    return {k: {'value': mapped[k], 'training_range': bounds}
            for k, bounds in fitted['diagnostics'].get('feature_ranges', {}).items()
            if not bounds[0] <= mapped[k] <= bounds[1]}


def selection_key(trial: dict) -> tuple:
    params = trial['params']
    return (trial['equal_group_mae'], list(GRIDS).index(trial['method']),
            -params.get('alpha', 0), params.get('gamma', 0), -params.get('k', 0))


def select(trials: list[dict]) -> dict:
    require(bool(trials), 'Missing selection trials')
    return min(trials, key=selection_key)


def saved_predictions(fitted: dict, rows: list[dict]) -> list[dict]:
    return [{'condition_id': r['condition_id'], 'actual': r[fitted['target']],
             'predicted': predict(fitted, r), 'outside_training_range': outside_ranges(fitted, r)} for r in rows]


def tune(rows: list[dict], target: str, audit: Audit, outer_group: str) -> list[dict]:
    folds = v5.historical.split_manifest(rows)
    require(len(folds) == 7, 'Expected seven inner registered groups')
    trials = []
    for method, grid in GRIDS.items():
        for params in grid:
            inner = []
            for fold in folds:
                train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
                test = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
                fitted = fit(train, method, target, params)
                predictions = saved_predictions(fitted, test)
                mae = v5.historical.scores(predictions)['mae']
                reference = audit({'stage': 'inner', 'outer_held_group': outer_group, 'inner_held_group': fold['held_out_family'],
                                   'fit': fitted, 'validation_predictions': predictions})
                inner.append({'held_out_family': fold['held_out_family'], 'mae': mae, 'fit_reference': reference,
                              'training_condition_count': len(train), 'validation_condition_count': len(test)})
            trials.append({'method': method, 'params': dict(params),
                           'equal_group_mae': statistics.mean(f['mae'] for f in inner), 'inner_folds': inner})
    return trials


def metrics(predictions: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            groups = [('family', k, [r for r in subset if r['family_group'] == k]) for k in sorted({r['family_group'] for r in subset})]
            balanced = statistics.mean(v5.historical.scores(g)['mae'] for _, _, g in groups)
            groups += [('architecture', k, [r for r in subset if r['model'] == k]) for k in sorted({r['model'] for r in subset})]
            groups += [('batch', str(b), [r for r in subset if r['batch_size'] == b]) for b in (1, 2, 4)]
            groups.append(('pooled', 'pooled', subset))
            result.extend({'target': target, 'method': method, 'scope': scope, 'group': group,
                **v5.historical.scores(values), 'mean_signed_error': statistics.mean(r['residual'] for r in values),
                'equal_group_mae': balanced if scope == 'pooled' else None} for scope, group, values in groups)
    return result


def batch_selection(predictions: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            for name in sorted({r['model'] for r in subset}):
                group = [r for r in subset if r['model'] == name]
                actual, predicted = min(r['actual'] for r in group), min(r['predicted'] for r in group)
                a = sorted(r['batch_size'] for r in group if r['actual'] == actual)
                p = sorted(r['batch_size'] for r in group if r['predicted'] == predicted)
                result.append({'target': target, 'method': method, 'model': name, 'observed_minimum_batches': a,
                               'predicted_minimum_batches': p, 'match': a[0] == p[0],
                               'predicted_tie': len(p) > 1, 'tie_rule': 'smallest exact tied minimum; descriptive only'})
    return result


def evaluate(rows: list[dict], audit: Audit) -> dict:
    folds = v5.historical.split_manifest(rows)
    require(len(folds) == 8, 'Expected unchanged eight outer groups')
    predictions, selections = [], []
    for fold in folds:
        train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
        test = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
        for target in TARGETS:
            trials = tune(train, target, audit, fold['held_out_family'])
            choices = {method: select([t for t in trials if t['method'] == method]) for method in GRIDS}
            joint = select(trials)
            outer = {}
            for method, choice in choices.items():
                fitted = fit(train, method, target, choice['params'])
                values = saved_predictions(fitted, test)
                reference = audit({'stage': 'outer', 'outer_held_group': fold['held_out_family'],
                                   'fit': fitted, 'validation_predictions': values})
                outer[method] = {'fit_reference': reference, 'params': choice['params'],
                                 'equal_group_inner_mae': choice['equal_group_mae']}
                for r, saved in zip(test, values, strict=True):
                    residual = saved['predicted'] - saved['actual']
                    record = {'condition_id': r['condition_id'], 'model': r['model'], 'family_group': r['family_group'],
                        'batch_size': r['batch_size'], 'target': target, 'method': method, 'selected_method': method,
                        'selected_params': choice['params'], 'fit_reference': reference, **saved,
                        'residual': residual, 'absolute_error': abs(residual),
                        'observed_repeat_sample_sd': r[target + '_sample_sd'],
                        'observed_repeat_cv_percent': r[target + '_cv_percent']}
                    predictions.append(record)
                    if method == joint['method']:
                        predictions.append({**record, 'method': 'nested_method_selection'})
            selections.append({**fold, 'target': target, 'trials': trials, 'selected_by_method': outer,
                               'joint_selection': {k: joint[k] for k in ('method', 'params', 'equal_group_mae')}})
    return {'folds': folds, 'selections': selections, 'predictions': predictions,
            'metrics': metrics(predictions), 'batch_selection': batch_selection(predictions)}
