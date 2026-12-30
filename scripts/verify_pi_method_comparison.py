"""Check saved comparison equations, splits, predictions and selections independently."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

from energy_benchmark.results.reusable import digest
from verify_pi_prediction_v5 import cholesky_solve

ROOT = Path(__file__).resolve().parents[1]


def close(a: float, b: float, tolerance: float = 1e-8) -> None:
    if not math.isclose(a, b, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f'Independent numerical check differs: {a} != {b}')


def mapped(row: dict, names: list[str]) -> list[float]:
    result = []
    for name in names:
        if name.endswith('^2'): value = row[name[:-2]] ** 2
        elif '*' in name:
            left, right = name.split('*'); value = row[left] * row[right]
        else: value = row[name]
        result.append(value)
    return result


def predict(fit: dict, row: dict) -> float:
    method = fit['method']
    if method == 'training_median': return fit['value']
    z = [(value - mean) / scale for value, mean, scale in zip(mapped(row, fit['features']), fit['means'], fit['scales'])]
    if method == 'knn_log':
        distances = [math.fsum((a - b) ** 2 for a, b in zip(z, other)) for other in fit['training_z']]
        nearest = sorted(range(len(distances)), key=lambda i: (distances[i], i))[:fit['params']['k']]
        value = statistics.mean(fit['training_transformed_targets'][i] for i in nearest)
    elif method == 'rbf_log':
        cross = [math.exp(-fit['params']['gamma'] * math.fsum((a - b) ** 2 for a, b in zip(z, other)))
                 for other in fit['training_z']]
        average = statistics.mean(cross)
        value = fit['intercept'] + math.fsum((k - mean - average + fit['kernel_grand_mean']) * c
                    for k, mean, c in zip(cross, fit['kernel_column_means'], fit['dual_coefficients']))
    else:
        value = fit['intercept'] + math.fsum(c * value for c, value in zip(fit['coefficients'], z))
    return math.exp(value) if fit['target_scale'] == 'log' else value


def check_fit(fit: dict, rows: dict[str, dict]) -> dict:
    train = [rows[c] for c in fit['diagnostics']['training_condition_ids']]
    if [r['condition_id'] for r in train] != sorted(r['condition_id'] for r in train):
        raise ValueError('Registered training order differs')
    method = fit['method']; target = fit['target']
    if method == 'training_median':
        close(fit['value'], statistics.median(r[target] for r in train)); return {'equation_residual': 0.}
    vectors = [mapped(r, fit['features']) for r in train]
    columns = list(zip(*vectors))
    means = [statistics.mean(c) for c in columns]
    scales = [statistics.pstdev(c) or 1. for c in columns]
    for a, b in zip(fit['means'] + fit['scales'], means + scales): close(a, b, 1e-12)
    z = [[(a - mean) / scale for a, mean, scale in zip(r, means, scales)] for r in vectors]
    log_mode = method.endswith('_log')
    if fit['target_scale'] != ('log' if log_mode else 'original'): raise ValueError('Target transform differs')
    y = [math.log(r[target]) if log_mode else r[target] for r in train]
    if method == 'knn_log':
        for old, new in zip(fit['training_z'], z):
            for a, b in zip(old, new): close(a, b)
        for a, b in zip(fit['training_transformed_targets'], y): close(a, b)
        return {'equation_residual': 0.}
    if method == 'rbf_log':
        for old, new in zip(fit['training_z'], z):
            for a, b in zip(old, new): close(a, b)
        matrix = [[math.exp(-fit['params']['gamma'] * math.fsum((a - b) ** 2 for a, b in zip(x, other)))
                   for other in z] for x in z]
        means_k = [statistics.mean(c) for c in zip(*matrix)]; grand = statistics.mean(means_k)
        for a, b in zip(fit['kernel_column_means'], means_k): close(a, b)
        close(fit['kernel_grand_mean'], grand); close(fit['intercept'], statistics.mean(y))
        dual = fit['dual_coefficients']; errors = []
        for i, row in enumerate(matrix):
            lhs = math.fsum((v - means_k[i] - means_k[j] + grand) * dual[j] for j, v in enumerate(row))
            lhs += fit['params']['alpha'] * dual[i]
            rhs = y[i] - fit['intercept']; close(lhs, rhs)
            errors.append(abs(lhs - rhs))
        return {'equation_residual': max(errors)}
    p = len(fit['features']); beta = fit['coefficients']
    alpha = fit['params'].get('alpha', 0.)
    if method == 'huber_log':
        threshold = 1.35 * (statistics.pstdev(y) or 1.)
        close(fit['huber_threshold'], threshold)
        residuals = [label - fit['intercept'] - math.fsum(a * b for a, b in zip(row, beta)) for row, label in zip(z, y)]
        weights = [min(1., threshold / abs(r)) if r else 1. for r in residuals]
        for a, b in zip(weights, fit['huber_final_weights']): close(a, b)
        if not fit['huber_converged'] or fit['huber_iterations'] > 500 or fit['huber_relative_coefficient_change'] > 1e-9:
            raise ValueError('Huber convergence differs')
        x = [[1., *r] for r in z]; n = p + 1
        a = [[math.fsum(w * r[i] * r[j] for w, r in zip(weights, x)) + (alpha if i == j and i else 0.)
              for j in range(n)] for i in range(n)]
        b = [math.fsum(w * r[i] * label for w, r, label in zip(weights, x, y)) for i in range(n)]
        solved = cholesky_solve(a, b)
        for old, new in zip([fit['intercept'], *beta], solved): close(old, new, 1e-7)
        return {'equation_residual': max(abs(a - b) for a, b in zip([fit['intercept'], *beta], solved))}
    close(fit['intercept'], statistics.mean(y))
    a = [[math.fsum(r[i] * r[j] for r in z) + (alpha if i == j else 0.) for j in range(p)] for i in range(p)]
    b = [math.fsum(r[i] * (label - fit['intercept']) for r, label in zip(z, y)) for i in range(p)]
    if alpha:
        solved = cholesky_solve(a, b)
        for old, new in zip(beta, solved): close(old, new)
        error = max(abs(a - b) for a, b in zip(beta, solved))
    else:
        # Minimum-norm least squares can have a singular Gram matrix. Check its
        # normal equations without imposing a different rank/tolerance choice.
        errors = [abs(math.fsum(value * coefficient for value, coefficient in zip(row, beta)) - rhs) for row, rhs in zip(a, b)]
        for error in errors:
            if error > 1e-7 * (1 + max(abs(v) for v in b)): raise ValueError('OLS normal equations differ')
        error = max(errors)
    return {'equation_residual': error}


def selection_key(trial: dict, names: list[str]) -> tuple:
    p = trial['params']
    return (trial['equal_group_mae'], names.index(trial['method']), -p.get('alpha', 0), p.get('gamma', 0), -p.get('k', 0))


def verify(directory: Path, root: Path = ROOT) -> dict:
    seal = json.loads((directory / 'seal.json').read_text())
    for group in ('source_hashes', 'protected_hashes', 'files'):
        for name, expected in seal[group].items():
            if digest(root / name) != expected: raise ValueError('Saved source/output changed: ' + name)
    register = json.loads((directory / 'registration.json').read_text())
    evaluation = json.loads((directory / 'evaluation.json').read_text())
    config = register['config']; methods = list(config['methods'])
    if datetime.fromisoformat(register['created_at_utc']) >= datetime.fromisoformat(evaluation['completed_at_utc']):
        raise ValueError('Register must precede new evaluation')
    dataset = json.loads((root / config['source_dataset'] / 'dataset.json').read_text())
    import yaml
    old_config = yaml.safe_load((root / config['source_v5_config']).read_text())
    groups = {n: g for g, names in old_config['groups'].items() for n in names}
    models = {r['model']: r for r in dataset['models']}
    rows = {}
    for original in dataset['conditions']:
        r = dict(original); static = models[r['model']]
        r.update(ln1p_conv_macs=math.log1p(static['conv_macs']), ln1p_linear_macs=math.log1p(static['linear_macs']),
                 ln_fp32_parameter_storage_bytes=math.log(static['fp32_parameter_storage_bytes']),
                 conv_gmacs=static['conv_macs'] / 1e9, linear_gmacs=static['linear_macs'] / 1e9,
                 parameter_storage_mib=static['fp32_parameter_storage_bytes'] / 2 ** 20,
                 io_million_elements=static['activation_io_elements_per_image'] / 1e6,
                 family_group=groups[r['model']])
        rows[r['condition_id']] = r
    references = {}; inner_maes = {}; outer_fits = {}; count = 0; equation_max = 0.; seen = set()
    for record in evaluation['selections']:
        for trial in record['trials']:
            for fold in trial['inner_folds']: references[fold['fit_reference']['fit_id']] = fold['fit_reference']
        for choice in record['selected_by_method'].values(): references[choice['fit_reference']['fit_id']] = choice['fit_reference']
    if len(references) != 3504: raise ValueError('Fit reference count differs')
    archive_path = root / evaluation['archive_path']
    with gzip.open(archive_path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            encoded = line.rstrip('\n').encode('utf-8'); record = json.loads(line); fid = record['fit_id']
            if fid not in references or hashlib.sha256(encoded).hexdigest() != references[fid]['payload_sha256']:
                raise ValueError('Lossless fit payload identity differs')
            if fid in seen: raise ValueError('Duplicate archived fit ID')
            seen.add(fid)
            count += 1; fitted = record['fit']; target = fitted['target']
            if fitted['method'] not in methods or fitted['params'] not in config['methods'][fitted['method']]:
                raise ValueError('Method/grid expansion differs')
            excluded = {record['outer_held_group']}
            if record['stage'] == 'inner': excluded.add(record['inner_held_group'])
            expected_train = {cid for cid, r in rows.items() if r['family_group'] not in excluded}
            if set(fitted['diagnostics']['training_condition_ids']) != expected_train:
                raise ValueError('Fit leaks held-out group')
            checked = check_fit(fitted, rows); equation_max = max(equation_max, checked['equation_residual'])
            predictions = record['validation_predictions']
            held_group = record.get('inner_held_group', record['outer_held_group'])
            expected_test = {cid for cid, r in rows.items() if r['family_group'] == held_group}
            if {p['condition_id'] for p in predictions} != expected_test or len(predictions) != len(expected_test):
                raise ValueError('Fit validation coverage differs')
            for p in predictions:
                r = rows[p['condition_id']]; close(p['actual'], r[target]); close(p['predicted'], predict(fitted, r))
            inner_maes[fid] = statistics.mean(abs(p['actual'] - p['predicted']) for p in predictions)
            if record['stage'] == 'outer': outer_fits[fid] = fitted
    if count != 3504 or seen != set(references): raise ValueError('Archive fit coverage differs')
    selected_references = {}
    for record in evaluation['selections']:
        outer = record['held_out_family']
        if {rows[c]['family_group'] for c in record['held_out_condition_ids']} != {outer}:
            raise ValueError('Outer held-out identity differs')
        if len(record['trials']) != 30: raise ValueError('Trial coverage differs')
        for trial in record['trials']:
            if {fold['held_out_family'] for fold in trial['inner_folds']} != set(groups.values()) - {outer}:
                raise ValueError('Inner registered group coverage differs')
            values = []
            for fold in trial['inner_folds']:
                mae = inner_maes[fold['fit_reference']['fit_id']]; close(mae, fold['mae']); values.append(mae)
            close(statistics.mean(values), trial['equal_group_mae'])
        joint = min(record['trials'], key=lambda t: selection_key(t, methods))
        if record['joint_selection'] != {k: joint[k] for k in ('method', 'params', 'equal_group_mae')}:
            raise ValueError('Joint selection is not inner-only')
        for method, choice in record['selected_by_method'].items():
            expected = min((t for t in record['trials'] if t['method'] == method), key=lambda t: selection_key(t, methods))
            if choice['params'] != expected['params']: raise ValueError('Within-method parameter selection differs')
            selected_references[(outer, record['target'], method)] = (method, choice['fit_reference'])
        selected_references[(outer, record['target'], 'nested_method_selection')] = (
            joint['method'], record['selected_by_method'][joint['method']]['fit_reference'])
    predictions = evaluation['predictions']
    if len(predictions) != 1200 or len({(p['condition_id'], p['target'], p['method']) for p in predictions}) != 1200:
        raise ValueError('OOF prediction coverage differs')
    for p in predictions:
        fitted = outer_fits[p['fit_reference']['fit_id']]; r = rows[p['condition_id']]
        selected_method, expected_reference = selected_references[(r['family_group'], p['target'], p['method'])]
        if p['selected_method'] != selected_method or p['fit_reference'] != expected_reference:
            raise ValueError('OOF selection linkage differs')
        if p['family_group'] != r['family_group'] or p['selected_params'] != fitted['params']:
            raise ValueError('OOF group/parameter context differs')
        close(p['actual'], r[p['target']]); close(p['predicted'], predict(fitted, r)); close(p['residual'], p['predicted'] - p['actual'])
    for metric in evaluation['metrics']:
        subset = [p for p in predictions if p['target'] == metric['target'] and p['method'] == metric['method']]
        if metric['scope'] != 'pooled':
            key = {'family': 'family_group', 'architecture': 'model', 'batch': 'batch_size'}[metric['scope']]
            subset = [p for p in subset if str(p[key]) == metric['group']]
        errors = [p['predicted'] - p['actual'] for p in subset]
        close(metric['mae'], statistics.mean(abs(e) for e in errors))
        close(metric['rmse'], math.sqrt(statistics.mean(e * e for e in errors)))
        close(metric['mape_percent'], 100 * statistics.mean(abs(e) / p['actual'] for e, p in zip(errors, subset)))
        close(metric['mean_signed_error'], statistics.mean(errors))
        if metric['nonpositive_prediction_count'] != sum(p['predicted'] <= 0 for p in subset):
            raise ValueError('Negative predictions must remain counted')
        variance = math.fsum((p['actual'] - statistics.mean(r['actual'] for r in subset)) ** 2 for p in subset)
        if variance: close(metric['r2'], 1 - math.fsum(e * e for e in errors) / variance)
        elif metric['r2'] is not None: raise ValueError('Constant-target R2 must be null')
        if metric['scope'] == 'pooled':
            balanced = statistics.mean(statistics.mean(abs(p['predicted'] - p['actual']) for p in subset if p['family_group'] == g)
                                       for g in sorted(set(groups.values())))
            close(metric['equal_group_mae'], balanced)
    for record in evaluation['batch_selection']:
        subset = [p for p in predictions if p['target'] == record['target'] and p['method'] == record['method'] and p['model'] == record['model']]
        actual, predicted = min(p['actual'] for p in subset), min(p['predicted'] for p in subset)
        a = sorted(p['batch_size'] for p in subset if p['actual'] == actual)
        b = sorted(p['batch_size'] for p in subset if p['predicted'] == predicted)
        if record['observed_minimum_batches'] != a or record['predicted_minimum_batches'] != b or record['match'] != (a[0] == b[0]):
            raise ValueError('Descriptive batch matching differs')
    with (directory / 'features.csv').open(newline='') as stream: features = list(csv.DictReader(stream))
    if len(features) != 60: raise ValueError('Feature export coverage differs')
    for r in features:
        source = rows[r['condition_id']]
        for name in ('conv_gmacs', 'linear_gmacs', 'parameter_storage_mib', 'io_million_elements',
                     'ln1p_conv_macs', 'ln1p_linear_macs', 'ln_fp32_parameter_storage_bytes'):
            close(float(r[name]), source[name])
    for name, expected in (('predictions', 1200), ('metrics', 640), ('batch_selection', 400), ('selections', 160)):
        with (directory / (name + '.csv')).open(newline='') as stream:
            if sum(1 for _ in csv.DictReader(stream)) != expected: raise ValueError('Export count differs: ' + name)
    return {'status': 'verified', 'independent_fit_equation_checks': count,
            'maximum_checked_equation_or_coefficient_residual': equation_max,
            'prediction_checks': 1200, 'metric_checks': len(evaluation['metrics']),
            'group_and_nested_selection_verified': True, 'all_recorded_hashes_verified': True,
            'frozen_v5_crosscheck': evaluation['frozen_v5_crosscheck'],
            'local_physical_validation': False, 'fresh_prospective_validation': False,
            'word_or_formal_thesis_report': False}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, default=ROOT / 'docs/analysis/pi5-method-comparison-v1-20261014')
    args = p.parse_args(); print(json.dumps(verify(args.directory), indent=2))
