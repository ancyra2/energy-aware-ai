"""Independent scalar Cholesky check of saved V5 fits and exported evidence."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics

from energy_benchmark.results.reusable import digest

ROOT = Path(__file__).resolve().parents[1]


def close(actual: float, expected: float) -> None:
    if not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f'Independent arithmetic differs: {actual} != {expected}')


def cholesky_solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Independent of NumPy's solve used by the fitting implementation."""
    n = len(b)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            value = a[i][j] - math.fsum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(value) if i == j else value / lower[j][j]
    intermediate = []
    for i in range(n):
        intermediate.append((b[i] - math.fsum(lower[i][j] * intermediate[j] for j in range(i))) / lower[i][i])
    answer = [0.0] * n
    for i in reversed(range(n)):
        answer[i] = (intermediate[i] - math.fsum(lower[j][i] * answer[j] for j in range(i + 1, n))) / lower[i][i]
    return answer


def all_fits(document: object):
    if isinstance(document, dict):
        if {'features', 'coefficients', 'diagnostics', 'target_scale'}.issubset(document):
            yield document
        else:
            for value in document.values():
                yield from all_fits(value)
    elif isinstance(document, list):
        for value in document:
            yield from all_fits(value)


def verify_fit(fitted: dict, rows: dict[str, dict]) -> float:
    training = [rows[c] for c in fitted['diagnostics']['training_condition_ids']]
    features = fitted['features']
    means = [statistics.mean(r[k] for r in training) for k in features]
    scales = [statistics.pstdev(r[k] for r in training) or 1.0 for k in features]
    for actual, expected in zip(fitted['means'] + fitted['scales'], means + scales, strict=True):
        close(actual, expected)
    x = [[(r[k] - means[j]) / scales[j] for j, k in enumerate(features)] for r in training]
    y = [math.log(r[fitted['target']]) for r in training]
    intercept = statistics.mean(y)
    close(intercept, fitted['intercept'])
    n = len(features)
    a = [[math.fsum(r[i] * r[j] for r in x) + (fitted['alpha'] if i == j else 0.0)
          for j in range(n)] for i in range(n)]
    b = [math.fsum(r[i] * (label - intercept) for r, label in zip(x, y)) for i in range(n)]
    coefficients = cholesky_solve(a, b)
    for actual, expected in zip(fitted['coefficients'], coefficients, strict=True):
        close(actual, expected)
    return max(abs(a - b) for a, b in zip(fitted['coefficients'], coefficients))


def check_trials(trials: list[dict], rows: dict[str, dict], target: str, allowed: set[str]) -> dict:
    """Recompute inner predictions, original-unit means and alpha selection."""
    if [trial['alpha'] for trial in trials] != [.1, 1., 10., 100.]:
        raise ValueError('Registered alpha grid differs')
    groups = {rows[c]['family_group'] for c in allowed}
    for trial in trials:
        maes, tested = [], []
        for fold in trial['inner_folds']:
            train, test = set(fold['training_condition_ids']), set(fold['held_out_condition_ids'])
            expected_test = {c for c in allowed if rows[c]['family_group'] == fold['held_out_family']}
            if train & test or train | test != allowed or test != expected_test:
                raise ValueError('Inner split leaks a registered group')
            tested.extend(test)
            f = fold['fit']
            if set(f['diagnostics']['training_condition_ids']) != train or f['alpha'] != trial['alpha']:
                raise ValueError('Inner fit context differs')
            validation = fold['validation_predictions']
            if {r['condition_id'] for r in validation} != test or len(validation) != len(test):
                raise ValueError('Inner prediction identities differ')
            for r in validation:
                row = rows[r['condition_id']]
                close(r['actual'], row[target])
                prediction = math.exp(f['intercept'] + math.fsum(c * (row[k] - m) / s for k, c, m, s in
                    zip(f['features'], f['coefficients'], f['means'], f['scales'], strict=True)))
                close(r['predicted'], prediction)
            mae = statistics.mean(abs(r['actual'] - r['predicted']) for r in validation)
            close(mae, fold['mae']); maes.append(mae)
        if len(maes) != len(groups) or len(tested) != len(allowed) or set(tested) != allowed:
            raise ValueError('Inner coverage differs')
        close(statistics.mean(maes), trial['equal_family_mae'])
    return min(trials, key=lambda t: (t['equal_family_mae'], -t['alpha']))


def verify(path: Path, root: Path = ROOT) -> dict:
    seal = json.loads((path / 'seal.json').read_text())
    for group in ('source_hashes', 'protected_hashes', 'files'):
        for name, expected in seal[group].items():
            if digest(root / name) != expected:
                raise ValueError('Saved hash differs: ' + name)
    registration = json.loads((path / 'implementation_registration.json').read_text())
    evaluation = json.loads((path / 'evaluation.json').read_text())
    final = json.loads((path / 'final_model.json').read_text())
    config = registration['config']
    dataset = json.loads((root / config['dataset']['directory'] / 'dataset.json').read_text())
    by_model = {r['model']: r for r in dataset['models']}
    groups = {name: group for group, names in config['groups'].items() for name in names}
    rows = {}
    for source in dataset['conditions']:
        row = dict(source); static = by_model[row['model']]
        row.update(ln1p_conv_macs=math.log1p(static['conv_macs']),
                   ln1p_linear_macs=math.log1p(static['linear_macs']),
                   ln_fp32_parameter_storage_bytes=math.log(static['fp32_parameter_storage_bytes']),
                   family_group_v4=row['family_group'], family_group=groups[row['model']])
        rows[row['condition_id']] = row
    if registration['folds'] != evaluation['folds'] or len(rows) != 60:
        raise ValueError('Fold register/count differs')
    if datetime.fromisoformat(registration['created_at_utc']) >= datetime.fromisoformat(evaluation['completed_at_utc']):
        raise ValueError('Register must precede evaluation')
    checked, delta = 0, 0.0
    for document in (evaluation, final):
        for fitted in all_fits(document):
            delta = max(delta, verify_fit(fitted, rows)); checked += 1
    if checked != 1060:
        raise ValueError('Expected 1060 independently checked inner/outer/final fits')
    selected = {}
    for record in evaluation['fits']:
        outer_train = set(record['training_condition_ids'])
        outer_test = set(record['held_out_condition_ids'])
        if outer_train & outer_test or outer_train | outer_test != set(rows) or outer_test != {
                c for c in rows if rows[c]['family_group'] == record['held_out_family']}:
            raise ValueError('Outer fold coverage/leakage differs')
        for method, trials in record['inner_trials'].items():
            choice = check_trials(trials, rows, record['target'], outer_train)
            f = record['selected_fits'][method]
            if f['alpha'] != choice['alpha']: raise ValueError('Alpha selection differs')
            selected[(record['held_out_family'], record['target'], method)] = f
    for target, record in final['targets'].items():
        for method, trials in record['selection_trials'].items():
            choice = check_trials(trials, rows, target, set(rows))
            if record['fits'][method]['alpha'] != choice['alpha']:
                raise ValueError('Final exploratory alpha selection differs')
    predictions = evaluation['predictions']
    if len(predictions) != 360 or len({(r['condition_id'], r['target'], r['method']) for r in predictions}) != 360:
        raise ValueError('Held-out prediction coverage differs')
    for p in predictions:
        row = rows[p['condition_id']]
        close(p['actual'], row[p['target']])
        if p['method'] == 'training_median':
            value = statistics.median(r[p['target']] for r in rows.values() if r['family_group'] != row['family_group'])
        else:
            f = selected[(row['family_group'], p['target'], p['method'])]
            value = math.exp(f['intercept'] + math.fsum(c * (row[k] - m) / s for k, c, m, s in
                zip(f['features'], f['coefficients'], f['means'], f['scales'], strict=True)))
        close(p['predicted'], value); close(p['residual'], value - p['actual'])
    for metric in evaluation['metrics']:
        subset = [p for p in predictions if p['target'] == metric['target'] and p['method'] == metric['method']]
        scope, group = metric['scope'], metric['group']
        if scope != 'pooled':
            key = {'family': 'family_group', 'architecture': 'model', 'batch': 'batch_size'}[scope]
            subset = [p for p in subset if str(p[key]) == group]
        errors = [p['predicted'] - p['actual'] for p in subset]
        close(metric['mae'], statistics.mean(abs(e) for e in errors))
        close(metric['rmse'], math.sqrt(statistics.mean(e * e for e in errors)))
        close(metric['mape_percent'], 100 * statistics.mean(abs(e) / p['actual'] for e, p in zip(errors, subset)))
        variance = math.fsum((p['actual'] - statistics.mean(r['actual'] for r in subset)) ** 2 for p in subset)
        if variance: close(metric['r2'], 1 - math.fsum(e * e for e in errors) / variance)
        elif metric['r2'] is not None: raise ValueError('Constant R2 must be unavailable')
        if scope == 'pooled':
            family_maes = [statistics.mean(abs(p['predicted'] - p['actual']) for p in subset if p['family_group'] == family)
                           for family in sorted({p['family_group'] for p in subset})]
            close(metric['equal_family_mae'], statistics.mean(family_maes))
    for record in evaluation['batch_selection']:
        subset = [p for p in predictions if p['model'] == record['model'] and p['method'] == record['method'] and p['target'] == record['target']]
        minimum_actual = min(p['actual'] for p in subset); minimum_predicted = min(p['predicted'] for p in subset)
        actual = sorted(p['batch_size'] for p in subset if p['actual'] == minimum_actual)
        predicted = sorted(p['batch_size'] for p in subset if p['predicted'] == minimum_predicted)
        if record['observed_minimum_batches'] != actual or record['predicted_minimum_batches'] != predicted or record['match'] != (actual[0] == predicted[0]):
            raise ValueError('Descriptive batch result differs')
    for name in ('predictions', 'metrics', 'batch_selection'):
        with (path / (name + '.csv')).open(newline='') as stream:
            exported = list(csv.DictReader(stream))
        if len(exported) != len(evaluation[name]): raise ValueError('Export count differs: ' + name)
    return {'status': 'verified', 'independent_solver': 'stdlib scalar Cholesky; no numpy.solve',
            'independent_fit_checks': checked, 'maximum_coefficient_absolute_difference': delta,
            'prediction_checks': len(predictions), 'metric_checks': len(evaluation['metrics']),
            'group_disjointness_verified': True, 'pre_fit_register_verified': True,
            'all_source_protection_and_output_hashes_verified': True,
            'fresh_prospective_validation': False, 'local_physical_validation': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'docs/analysis/pi5-prediction-v5-20261014')
    args = parser.parse_args()
    print(json.dumps(verify(args.directory), indent=2))
