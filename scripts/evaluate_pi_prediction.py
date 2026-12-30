"""Frozen two-feature Pi prediction baselines; offline, standard library only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import platform

from prepare_pi_prediction import FAMILIES, FEATURES, TARGETS, folds, positive, require


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit_ridge(x: list[list[float]], y: list[float]) -> dict:
    """Minimize sum squared log residuals + sum beta^2; intercept unpenalized.

    Exactly two features, alpha=1. Training population SD matches StandardScaler.
    Solve the positive-definite 2x2 normal equations analytically.
    """
    require(len(x) == len(y) and len(y) > 1, 'Invalid training sample count')
    require(all(len(row) == 2 and all(positive(v) for v in row) for row in x)
            and all(positive(v) for v in y), 'Features and targets must be finite and positive')
    logged = [[math.log(v) for v in row] for row in x]
    means = [statistics.mean(row[j] for row in logged) for j in range(2)]
    scales = [statistics.pstdev(row[j] for row in logged) or 1.0 for j in range(2)]
    z = [[(row[j] - means[j]) / scales[j] for j in range(2)] for row in logged]
    log_y = [math.log(v) for v in y]
    intercept = statistics.mean(log_y)
    a = math.fsum(row[0] ** 2 for row in z) + 1.0
    b = math.fsum(row[0] * row[1] for row in z)
    c = math.fsum(row[1] ** 2 for row in z) + 1.0
    d, e = [math.fsum(row[j] * (value - intercept) for row, value in zip(z, log_y))
            for j in range(2)]
    det = a * c - b * b
    require(det > 0 and math.isfinite(det), 'Invalid ridge system')
    return {'alpha': 1.0, 'log_feature_means': means, 'log_feature_scales': scales,
            'log_target_intercept': intercept, 'coefficients': [(d*c-b*e)/det, (a*e-b*d)/det]}


def predict_ridge(fit: dict, x: list[float]) -> float:
    require(len(x) == 2 and all(positive(v) for v in x), 'Invalid prediction features')
    value = fit['log_target_intercept'] + math.fsum(
        fit['coefficients'][j] * (math.log(x[j]) - fit['log_feature_means'][j]) /
        fit['log_feature_scales'][j] for j in range(2))
    return math.exp(value)


def scores(rows: list[dict]) -> dict:
    actual = [r['actual'] for r in rows]
    errors = [r['predicted'] - r['actual'] for r in rows]
    mse = statistics.mean(e*e for e in errors)
    variance_sum = math.fsum((a - statistics.mean(actual)) ** 2 for a in actual)
    return {'n': len(rows), 'mae': statistics.mean(abs(e) for e in errors),
            'rmse': math.sqrt(mse),
            'r2': 1 - math.fsum(e*e for e in errors) / variance_sum if variance_sum > 0 else None,
            'r2_unavailable_reason': None if variance_sum > 0 else 'Constant target'}


def evaluate(rows: list[dict], fold_manifest: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    ids = [r['condition_id'] for r in rows]
    require(len(rows) == 24 and len(set(ids)) == 24, 'Expected 24 unique conditions')
    expected = {f'{model}:b{batch}' for model in FAMILIES for batch in (1, 2, 4)}
    require(set(ids) == expected, 'Unexpected condition identities')
    for r in rows:
        require(r['family'] == FAMILIES[r['model']] and
                r['condition_id'] == f"{r['model']}:b{r['batch_size']}", 'Family/condition mismatch')
        require(all(positive(r[k]) for k in FEATURES + list(TARGETS)), 'Invalid input value')
    require(fold_manifest == folds(rows), 'Fold manifest differs from frozen family grouping')
    predictions, fitted = [], []
    for fold in fold_manifest:
        train = [r for r in rows if r['condition_id'] in fold['train_condition_ids']]
        test = [r for r in rows if r['condition_id'] in fold['test_condition_ids']]
        for target in TARGETS:
            fit = fit_ridge([[r[k] for k in FEATURES] for r in train], [r[target] for r in train])
            median = statistics.median(r[target] for r in train)
            fitted.append({'held_out_family': fold['held_out_family'], 'target': target,
                           'train_condition_ids': fold['train_condition_ids'],
                           'test_condition_ids': fold['test_condition_ids'],
                           'training_target_median': median, 'ridge': fit})
            for r in test:
                for method, value in [('training_median', median),
                                      ('log_ridge_alpha1', predict_ridge(fit, [r[k] for k in FEATURES]))]:
                    require(positive(value), 'Invalid prediction')
                    predictions.append({'condition_id': r['condition_id'], 'model': r['model'],
                                        'batch_size': r['batch_size'], 'held_out_family': r['family'],
                                        'target': target, 'method': method, 'actual': r[target],
                                        'predicted': value, 'absolute_error': abs(value-r[target])})
    metrics = []
    for target in TARGETS:
        for method in ('training_median', 'log_ridge_alpha1'):
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            family_scores = []
            for family in dict.fromkeys(FAMILIES.values()):
                result = scores([r for r in subset if r['held_out_family'] == family])
                family_scores.append(result)
                metrics.append({'target': target, 'method': method, 'scope': family, **result})
            metrics.append({'target': target, 'method': method, 'scope': 'pooled', **scores(subset),
                            'equal_family_mean_mae': statistics.mean(r['mae'] for r in family_scores)})
    return predictions, fitted, metrics


def run(dataset: Path, spec: Path, output: Path) -> dict:
    require(not output.exists(), 'Output directory exists; choose a new directory')
    manifest_path = dataset / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    require(manifest['schema_version'] == '1.0' and manifest['status'] == 'audited_not_fitted',
            'Expected audited dataset v1')
    require(manifest['spec_sha256'] == digest(spec), 'Prediction specification hash changed')
    require(manifest['feature_columns'] == FEATURES and manifest['target_columns'] == list(TARGETS),
            'Feature/target schema mismatch')
    for name in ('runs.csv', 'conditions.csv'):
        require(digest(dataset / name) == manifest['output_hashes'][name], f'Input hash mismatch: {name}')
    with (dataset / 'conditions.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in FEATURES:
            r[k] = int(r[k])
        for k in TARGETS:
            r[k] = float(r[k])
    predictions, fitted, metrics = evaluate(rows, manifest['folds'])
    result = {'schema_version': '1.0', 'result_type': 'pi_static_prediction_evaluation',
              'status': 'completed', 'python_version': platform.python_version(), 'feature_columns': FEATURES, 'target_columns': list(TARGETS),
              'condition_count': len(rows), 'fold_count': 5, 'prediction_count': len(predictions),
              'source_kind': 'model_estimate', 'local_physical_validation': False,
              'spec_sha256': digest(spec), 'dataset_manifest_sha256': digest(manifest_path),
              'input_hashes': manifest['output_hashes'], 'script_sha256': digest(Path(__file__)),
              'helper_sha256': digest(Path(__file__).with_name('prepare_pi_prediction.py')),
              'metrics': metrics, 'fits': fitted,
              'limitations': ['Exploratory, previously inspected campaign; not a blind preregistration.',
                              '24 condition means from eight CNNs on one board/campaign.',
                              'Energy is prediction of PowerJoular labels, not physical validation.',
                              'No hyperparameter selection, bias correction or feature search.',
                              'Family groups do not remove all structural similarity.']}
    output.mkdir(parents=True)
    with (output / 'predictions.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    result['predictions_sha256'] = digest(output / 'predictions.csv')
    (output / 'evaluation.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--spec', type=Path, default=Path('docs/PI5_PREDICTION_SPEC.md'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.dataset, args.spec, args.output)
    print(json.dumps([r for r in result['metrics'] if r['scope'] == 'pooled'], indent=2))


if __name__ == '__main__':
    main()
