"""Fixed exploratory MAC/depthwise extensions; no benchmark or feature selection."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import evaluate_pi_prediction as v1
from extract_pi_static_features import digest

VARIANTS = {
    'baseline': ['parameter_count', 'batch_size'],
    'plus_macs': ['parameter_count', 'batch_size', 'conv_linear_macs_per_image'],
    'plus_depthwise': ['parameter_count', 'batch_size', 'conv_linear_macs_per_image',
                       'depthwise_conv_mac_fraction'],
}


def transform(row: dict, features: list[str]) -> list[float]:
    values = []
    for key in features:
        value = row[key]
        if key == 'depthwise_conv_mac_fraction':
            v1.require(math.isfinite(value) and 0 <= value <= 1, 'Invalid depthwise ratio')
            values.append(value)
        else:
            v1.require(v1.positive(value), 'Invalid positive feature')
            values.append(math.log(value))
    return values


def solve_spd(a: list[list[float]], b: list[float]) -> list[float]:
    """Cholesky solve for the tiny positive-definite Ridge system."""
    n = len(b)
    lower = [[0.0]*n for _ in range(n)]
    for i in range(n):
        for j in range(i+1):
            value = a[i][j] - math.fsum(lower[i][k]*lower[j][k] for k in range(j))
            if i == j:
                v1.require(value > 0 and math.isfinite(value), 'Invalid Ridge system')
                lower[i][j] = math.sqrt(value)
            else:
                lower[i][j] = value/lower[j][j]
    y = []
    for i in range(n):
        y.append((b[i]-math.fsum(lower[i][k]*y[k] for k in range(i)))/lower[i][i])
    x = [0.0]*n
    for i in reversed(range(n)):
        x[i] = (y[i]-math.fsum(lower[k][i]*x[k] for k in range(i+1,n)))/lower[i][i]
    return x


def fit(rows: list[dict], features: list[str], target: str) -> dict:
    v1.require(len(rows) > 1 and all(v1.positive(r[target]) for r in rows), 'Invalid training targets')
    x = [transform(r, features) for r in rows]
    n = len(features)
    means = [statistics.mean(r[j] for r in x) for j in range(n)]
    scales = [statistics.pstdev(r[j] for r in x) or 1.0 for j in range(n)]
    z = [[(r[j]-means[j])/scales[j] for j in range(n)] for r in x]
    y = [math.log(r[target]) for r in rows]
    intercept = statistics.mean(y)
    a = [[math.fsum(r[i]*r[j] for r in z)+(1.0 if i == j else 0.0)
          for j in range(n)] for i in range(n)]
    b = [math.fsum(r[j]*(value-intercept) for r,value in zip(z,y)) for j in range(n)]
    return {'features': features, 'alpha': 1.0, 'transformed_feature_means': means,
            'transformed_feature_scales': scales, 'log_target_intercept': intercept,
            'coefficients': solve_spd(a,b)}


def predict(fitted: dict, row: dict) -> float:
    x = transform(row, fitted['features'])
    value = math.exp(fitted['log_target_intercept'] + math.fsum(
        c*(v-m)/s for c,v,m,s in zip(fitted['coefficients'], x,
            fitted['transformed_feature_means'], fitted['transformed_feature_scales'])))
    v1.require(v1.positive(value), 'Invalid prediction')
    return value


def evaluate(rows: list[dict], fold_manifest: list[dict]) -> tuple[list, list, list]:
    original, _, _ = v1.evaluate(rows, fold_manifest)  # retain v1 validation and median
    predictions = [{**r, 'method': 'training_median'} for r in original if r['method'] == 'training_median']
    fitted = []
    for fold in fold_manifest:
        train = [r for r in rows if r['condition_id'] in fold['train_condition_ids']]
        test = [r for r in rows if r['condition_id'] in fold['test_condition_ids']]
        for target in v1.TARGETS:
            for method, features in VARIANTS.items():
                model = fit(train, features, target)
                fitted.append({'held_out_family': fold['held_out_family'], 'target': target,
                               'method': method, 'train_condition_ids': fold['train_condition_ids'],
                               'test_condition_ids': fold['test_condition_ids'], 'fit': model})
                for r in test:
                    value = predict(model,r)
                    predictions.append({'condition_id': r['condition_id'], 'model': r['model'],
                        'batch_size': r['batch_size'], 'held_out_family': r['family'], 'target': target,
                        'method': method, 'actual': r[target], 'predicted': value,
                        'absolute_error': abs(value-r[target])})
    metrics = []
    for target in v1.TARGETS:
        for method in ('training_median', *VARIANTS):
            subset = [r for r in predictions if r['target'] == target and r['method'] == method]
            family = []
            for group in dict.fromkeys(v1.FAMILIES.values()):
                score = v1.scores([r for r in subset if r['held_out_family'] == group])
                family.append(score)
                metrics.append({'target': target, 'method': method, 'scope': group, **score})
            metrics.append({'target': target, 'method': method, 'scope': 'pooled', **v1.scores(subset),
                            'equal_family_mean_mae': statistics.mean(r['mae'] for r in family)})
    return predictions, fitted, metrics


def run(dataset: Path, features_path: Path, spec: Path, v1_spec: Path, output: Path) -> dict:
    v1.require(not output.exists(), 'Output directory exists')
    manifest = json.loads((dataset/'manifest.json').read_text())
    v1.require(manifest['spec_sha256'] == digest(v1_spec), 'V1 specification hash mismatch')
    for name in ('conditions.csv','runs.csv'):
        v1.require(digest(dataset/name) == manifest['output_hashes'][name], 'Dataset hash mismatch')
    features = json.loads(features_path.read_text())
    v1.require(features['spec_sha256'] == digest(spec), 'V2 specification hash mismatch')
    v1.require(features['dataset_manifest_sha256'] == digest(dataset/'manifest.json'), 'Feature dataset mismatch')
    v1.require(features['execution_device'] == 'meta' and features['numeric_inference_performed'] is False,
               'Expected meta-only features')
    by_model = {r['model']: r for r in features['models']}
    v1.require(len(features['models']) == len(by_model) == 8 and set(by_model) == set(v1.FAMILIES),
               'Invalid feature model set')
    with (dataset/'runs.csv').open(newline='') as stream:
        for r in csv.DictReader(stream):
            v1.require(r['checkpoint_sha256'] == by_model[r['model']]['checkpoint_sha256'],
                       'Feature checkpoint mismatch')
    with (dataset/'conditions.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for k in v1.FEATURES:
            r[k] = int(r[k])
        for k in v1.TARGETS:
            r[k] = float(r[k])
        architecture = by_model[r['model']]
        v1.require(r['parameter_count'] == architecture['parameter_count'], 'Parameter count mismatch')
        for k in VARIANTS['plus_depthwise'][2:]:
            r[k] = architecture[k]
    predictions, fitted, metrics = evaluate(rows,manifest['folds'])
    result = {'schema_version': '2.0', 'result_type': 'pi_static_prediction_evaluation',
              'status': 'completed', 'exploratory': True, 'variants': VARIANTS,
              'condition_count': 24, 'architecture_count': 8, 'fold_count': 5,
              'source_kind': 'model_estimate', 'local_physical_validation': False,
              'spec_sha256': digest(spec), 'v1_spec_sha256': digest(v1_spec),
              'features_sha256': digest(features_path),
              'dataset_manifest_sha256': digest(dataset/'manifest.json'),
              'script_hashes': {name: digest(Path(__file__).with_name(name)) for name in
                  ('evaluate_pi_prediction_v2.py','evaluate_pi_prediction.py','prepare_pi_prediction.py',
                   'extract_pi_static_features.py')},
              'metrics': metrics, 'fits': fitted,
              'limitations': ['Prior v1 results inspected; exploratory extension.',
                  'Eight architectures, five families, one campaign/board.',
                  'Energy labels are conditional software estimates, not physical ground truth.',
                  'Conv2d/Linear MAC proxy excludes other operations and memory traffic.',
                  'All variants reported without tuning or selection.']}
    output.mkdir(parents=True)
    for name, table in [('predictions.csv',predictions), ('conditions.csv',rows)]:
        with (output/name).open('w',newline='') as stream:
            writer = csv.DictWriter(stream,fieldnames=list(table[0]))
            writer.writeheader(); writer.writerows(table)
    result['output_hashes'] = {name: digest(output/name) for name in ('predictions.csv','conditions.csv')}
    (output/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('--features',type=Path,required=True)
    parser.add_argument('--spec',type=Path,default=Path('docs/PI5_PREDICTION_V2_SPEC.md'))
    parser.add_argument('--v1-spec',type=Path,default=Path('docs/PI5_PREDICTION_SPEC.md'))
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = run(args.dataset,args.features,args.spec,args.v1_spec,args.output)
    print(json.dumps([r for r in result['metrics'] if r['scope']=='pooled'],indent=2))


if __name__ == '__main__':
    main()
