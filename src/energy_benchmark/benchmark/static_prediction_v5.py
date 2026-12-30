"""Exploratory static V5 on saved condition means; no inference or acquisition.

Outer results never select features, methods, or final coefficients. The common
data reference reuses V4 mathematics, not its historical fitted model identity.
"""
from __future__ import annotations

import math
import statistics

import numpy as np

from energy_benchmark.benchmark import static_prediction_v4 as historical

TARGETS = historical.TARGETS
ALPHAS = historical.ALPHAS
CORE = ('ln1p_conv_macs', 'ln1p_linear_macs', 'ln_fp32_parameter_storage_bytes',
        'ln_conv_linear_io', 'batch_is_2', 'batch_is_4')
RIDGE_METHODS = ('common_data_v4_reference', 'v5_compute_weights')
METHODS = ('training_median', *RIDGE_METHODS)
require = historical.require


def build_rows(dataset: dict, config: dict) -> list[dict]:
    """Validate the registered package and transform only saved static inputs."""
    require(dataset['schema_version'] == '1.0' and dataset['source_kind'] == 'model_estimate'
            and dataset['local_physical_validation'] is False and dataset['refitting_performed'] is False,
            'Unqualified/unverified reusable data boundary')
    require(config['status'] == 'exploratory_known_outcomes' and
            config['hardware_execution_enabled'] is False, 'V5 must remain exploratory/offline')
    require(config['training_targets'] == list(TARGETS) and
            list(config['features']) == list(CORE), 'Unregistered targets/features')
    evaluation = config['evaluation']
    expected = {
        'outer': 'leave_one_registered_group_out',
        'inner': 'leave_one_remaining_registered_group_out',
        'alpha_grid': list(ALPHAS), 'alpha_selection': 'original_unit_equal_family_mae',
        'exact_tie': 'larger_alpha', 'target_scale': 'log',
        'backtransform': 'exp_only_no_smearing_or_clipping',
        'scaler': 'training_only_population_sd_constant_scale_one',
        'intercept': 'unpenalized', 'fit_row_weights': 'equal_condition_rows',
        'methods': list(METHODS),
    }
    require(evaluation == expected, 'Unregistered evaluation setting')
    require(config['dataset']['architectures'] == 20 and config['dataset']['condition_means'] == 60
            and config['dataset']['retained_main_runs'] == 180
            and config['dataset']['batches'] == [1, 2, 4] and config['dataset']['repeats'] == 3
            and config['dataset']['diagnostic_bridge_rows_allowed'] is False
            and config['dataset']['all_outcomes_previously_observed'] is True, 'Invalid data boundary')
    names = [name for values in config['groups'].values() for name in values]
    require(len(config['groups']) == 8 and len(names) == len(set(names)) == 20,
            'Exactly 20 unique architectures in eight groups required')
    groups = {name: group for group, values in config['groups'].items() for name in values}
    require(groups.get('alexnet') == groups.get('vgg11_bn') == 'plain_conv_large_classifier',
            'AlexNet and VGG must be held out together')
    models = {row['model']: row for row in dataset['models']}
    require(len(dataset['models']) == len(models) == 20 and set(models) == set(groups), 'Model coverage differs')
    source = dataset['conditions']
    require(len(source) == 60 and len({r['condition_id'] for r in source}) == 60 and
            {(r['model'], r['batch_size']) for r in source} == {(m, b) for m in models for b in (1, 2, 4)},
            'Condition coverage differs')
    runs = {r['run_id']: r for r in dataset['runs']}
    require(len(dataset['runs']) == len(runs) == 180, 'Main run coverage differs')
    rows, linked = [], []
    for original in source:
        row = dict(original)
        static = models[row['model']]
        require(row['status'] == 'verified', 'Unverified condition')
        require(type(row['batch_size']) is int and row['condition_id'] == f"{row['model']}:batch={row['batch_size']}",
                'Invalid condition identity')
        require(row['repeat_count'] == len(row['run_ids']) == 3, 'Exactly three retained repeats required')
        linked.extend(row['run_ids'])
        require(all(runs[r]['condition_id'] == row['condition_id'] for r in row['run_ids']), 'Run links differ')
        require(row['checkpoint_sha256'] == static['checkpoint_sha256'], 'Static checkpoint differs')
        for target in TARGETS:
            values = row[target + '_repeat_values']
            require(len(values) == 3 and all(historical.finite(v) and v > 0 for v in values), 'Invalid repeat targets')
            require(row[target] == statistics.mean(values) and
                    row[target + '_sample_sd'] == statistics.stdev(values) and
                    math.isclose(row[target + '_cv_percent'], 100 * statistics.stdev(values) / statistics.mean(values),
                                 rel_tol=1e-12, abs_tol=1e-12), 'Repeat means/SD/CV differ')
            require(sorted(values) == sorted(runs[r][target] for r in row['run_ids']), 'Saved run labels differ')
        conv, linear, storage = (static[k] for k in ('conv_macs', 'linear_macs', 'fp32_parameter_storage_bytes'))
        require(all(historical.finite(v) and v >= 0 for v in (conv, linear)) and conv + linear > 0,
                'Invalid saved Conv/Linear counts')
        require(conv + linear == static['conv_linear_macs_per_image'], 'MAC counts fail reconciliation')
        require(historical.finite(storage) and storage > 0 and storage == 4 * static['parameter_count'],
                'FP32 storage must equal four bytes per parameter')
        row.update(ln1p_conv_macs=math.log1p(conv), ln1p_linear_macs=math.log1p(linear),
                   ln_fp32_parameter_storage_bytes=math.log(storage),
                   family_group_v4=row['family_group'], family_group=groups[row['model']])
        require(row['batch_is_2'] == int(row['batch_size'] == 2) and row['batch_is_4'] == int(row['batch_size'] == 4),
                'Saved batch indicators differ')
        require(all(historical.finite(row[k]) for k in (*CORE, *historical.CANDIDATES['positive_operation_proxy'][1])),
                'Nonfinite static features')
        rows.append(row)
    require(len(linked) == len(set(linked)) == 180 and set(linked) == set(runs), 'Run identity overlap/omission')
    bridge = {r['run_id'] for r in dataset['diagnostic_bridge_runs']}
    require(not bridge.intersection(linked), 'Diagnostic bridge overlaps main labels')
    return rows


def fit(rows: list[dict], method: str, target: str, alpha: float) -> dict:
    require(method in RIDGE_METHODS and target in TARGETS and alpha in ALPHAS and historical.finite(alpha),
            'Unregistered V5 fit')
    if method == 'common_data_v4_reference':
        return {**historical.fit(rows, 'positive_operation_proxy', target, alpha), 'method': method,
                'identity': 'new common-data refit; not frozen V4'}
    info = historical.context(rows)
    require(all(historical.finite(r[target]) and r[target] > 0 for r in rows) and
            all(historical.finite(r[k]) for r in rows for k in CORE), 'Invalid fit data')
    means = [statistics.mean(r[k] for r in rows) for k in CORE]
    raw_scales = [statistics.pstdev(r[k] for r in rows) for k in CORE]
    scales = [s or 1.0 for s in raw_scales]
    z = (np.asarray([[r[k] for k in CORE] for r in rows], dtype=np.float64) - means) / scales
    y = np.asarray([math.log(r[target]) for r in rows], dtype=np.float64)
    intercept = statistics.mean(y.tolist())
    coefficients = np.linalg.solve(z.T @ z + alpha * np.eye(len(CORE)), z.T @ (y - intercept))
    require(np.isfinite(coefficients).all(), 'Nonfinite Ridge coefficients')
    design = np.column_stack((np.ones(len(rows)), z))
    singular = np.linalg.svd(design, compute_uv=False)
    tolerance = float(singular[0] * max(design.shape) * np.finfo(np.float64).eps)
    return {'method': method, 'candidate': method, 'target': target, 'target_scale': 'log',
            'alpha': alpha, 'features': list(CORE), 'means': means, 'scales': scales,
            'intercept': intercept, 'coefficients': coefficients.tolist(),
            'diagnostics': {**info, 'constant_columns': [k for k, s in zip(CORE, raw_scales) if s == 0],
                'standardized_design_rank_including_intercept': int(np.sum(singular > tolerance)),
                'standardized_design_column_count_including_intercept': len(CORE) + 1,
                'rank_tolerance': tolerance, 'rank_rule': 'float64 SVD: s_max * max(n,p) * machine epsilon',
                'singular_values': singular.tolist(),
                'feature_ranges': {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in CORE}}}


def select(trials: list[dict]) -> dict:
    require(bool(trials) and len({t['method'] for t in trials}) == 1, 'Select one method independently')
    return min(trials, key=lambda t: (t['equal_family_mae'], -t['alpha']))


def tune(rows: list[dict], method: str, target: str) -> list[dict]:
    folds = historical.split_manifest(rows)
    require(len(folds) >= 3, 'Insufficient inner groups')
    trials = []
    for alpha in ALPHAS:
        inner = []
        for fold in folds:
            train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
            test = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
            fitted = fit(train, method, target, alpha)
            predictions = [{'condition_id': r['condition_id'], 'actual': r[target],
                            'predicted': historical.predict(fitted, r),
                            'outside_training_range': historical.outside_ranges(fitted, r)} for r in test]
            inner.append({**fold, 'fit': fitted, 'validation_predictions': predictions,
                          'mae': historical.scores(predictions)['mae']})
        trials.append({'method': method, 'alpha': alpha, 'equal_family_mae': statistics.mean(f['mae'] for f in inner),
                       'inner_folds': inner})
    return trials


def metrics(predictions: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            groups = [('family', k, [r for r in subset if r['family_group'] == k])
                      for k in sorted({r['family_group'] for r in subset})]
            equal_mae = statistics.mean(historical.scores(group)['mae'] for _, _, group in groups)
            groups += [('architecture', k, [r for r in subset if r['model'] == k]) for k in sorted({r['model'] for r in subset})]
            groups += [('batch', str(b), [r for r in subset if r['batch_size'] == b]) for b in (1, 2, 4)]
            groups.append(('pooled', 'pooled', subset))
            result.extend({'target': target, 'method': method, 'scope': scope, 'group': name,
                           **historical.scores(group), 'equal_family_mae': equal_mae if scope == 'pooled' else None}
                          for scope, name, group in groups)
    return result


def batch_selection(predictions: list[dict]) -> list[dict]:
    result = []
    for target in TARGETS:
        for method in METHODS:
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            for name in sorted({r['model'] for r in subset}):
                rows = [r for r in subset if r['model'] == name]
                actual = min(r['actual'] for r in rows)
                predicted = min(r['predicted'] for r in rows)
                actual_batches = sorted(r['batch_size'] for r in rows if r['actual'] == actual)
                predicted_batches = sorted(r['batch_size'] for r in rows if r['predicted'] == predicted)
                result.append({'target': target, 'method': method, 'model': name,
                               'observed_minimum_batches': actual_batches, 'predicted_minimum_batches': predicted_batches,
                               'observed_minimum_batch': actual_batches[0], 'predicted_minimum_batch': predicted_batches[0],
                               'match': actual_batches[0] == predicted_batches[0], 'predicted_tie': len(predicted_batches) > 1,
                               'tie_rule': 'smallest batch for exact tied minima; descriptive only'})
    return result


def evaluate(rows: list[dict]) -> dict:
    folds = historical.split_manifest(rows)
    require(len(folds) == 8, 'V5 requires eight registered outer groups')
    predictions, fits = [], []
    for fold in folds:
        train = [r for r in rows if r['condition_id'] in fold['training_condition_ids']]
        test = [r for r in rows if r['condition_id'] in fold['held_out_condition_ids']]
        for target in TARGETS:
            trials = {method: tune(train, method, target) for method in RIDGE_METHODS}
            fitted = {method: fit(train, method, target, select(trials[method])['alpha']) for method in RIDGE_METHODS}
            median = statistics.median(r[target] for r in train)
            fits.append({**fold, 'target': target, 'inner_trials': trials, 'selected_fits': fitted,
                         'training_target_median': median, 'training_context': historical.context(train)})
            for row in test:
                for method in METHODS:
                    predicted = median if method == 'training_median' else historical.predict(fitted[method], row)
                    residual = predicted - row[target]
                    predictions.append({'condition_id': row['condition_id'], 'model': row['model'],
                        'family_group': row['family_group'], 'family_group_v4': row.get('family_group_v4'),
                        'historical_v4_role': row.get('v4_role'), 'batch_size': row['batch_size'], 'target': target,
                        'method': method, 'selected_alpha': None if method == 'training_median' else fitted[method]['alpha'],
                        'actual': row[target], 'predicted': predicted, 'residual': residual, 'absolute_error': abs(residual),
                        'observed_repeat_sample_sd': row[target + '_sample_sd'],
                        'observed_repeat_cv_percent': row[target + '_cv_percent'],
                        'outside_training_range': {} if method == 'training_median' else historical.outside_ranges(fitted[method], row)})
    return {'folds': folds, 'fits': fits, 'predictions': predictions, 'metrics': metrics(predictions),
            'batch_selection': batch_selection(predictions)}


def final_fit(rows: list[dict]) -> dict:
    targets = {}
    for target in TARGETS:
        trials = {method: tune(rows, method, target) for method in RIDGE_METHODS}
        targets[target] = {'fits': {method: fit(rows, method, target, select(trials[method])['alpha']) for method in RIDGE_METHODS},
                           'selection_trials': trials, 'training_target_median': statistics.median(r[target] for r in rows)}
    return {'status': 'exploratory_all_known_labels_fit', 'primary_method': 'v5_compute_weights',
            'prospective_validation': False, 'training_context': historical.context(rows), 'targets': targets}
