"""Audit saved full-test accuracy and describe batch-one cost frontiers; no inference."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import yaml
from energy_benchmark.benchmark.accuracy import classification_metrics


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dominators(rows: list[dict], costs: tuple[str, ...]) -> dict[str, list[str]]:
    """Exact descriptive dominance: maximize accuracy, minimize each cost, one strict."""
    require(bool(rows) and bool(costs), 'Empty rows or objectives')
    require(len({r['model'] for r in rows}) == len(rows), 'Duplicate model')
    for r in rows:
        require(all(math.isfinite(r[k]) for k in ('accuracy', *costs)), 'Nonfinite objective')
        require(0 <= r['accuracy'] <= 1 and all(r[k] > 0 for k in costs), 'Invalid objective')
    return {r['model']: [s['model'] for s in rows if
            s['accuracy'] >= r['accuracy'] and all(s[k] <= r[k] for k in costs) and
            (s['accuracy'] > r['accuracy'] or any(s[k] < r[k] for k in costs))]
            for r in rows}


def verify_predictions(result: dict, test: list[dict], classes: list[str]) -> None:
    require(result['class_names'] == classes, 'Class order mismatch')
    predictions = result['predictions']
    require(len(predictions) == len(test), 'Incomplete full test')
    require(len({p['sample_id'] for p in predictions}) == len(test), 'Duplicate prediction')
    matrix = [[0] * len(classes) for _ in classes]
    for i, (p, sample) in enumerate(zip(predictions, test, strict=True)):
        require(p['test_position'] == i and p['sample_id'] == sample['sample_id'] and
                p['target'] == sample['class_index'], 'Test order/target mismatch')
        require(isinstance(p['prediction'], int) and 0 <= p['prediction'] < len(classes),
                'Invalid predicted class')
        matrix[p['target']][p['prediction']] += 1
    require(classification_metrics(matrix, classes) == result['metrics'], 'Metrics mismatch')


def build(inputs: Path, output: Path) -> dict:
    require(not output.exists(), 'Output exists; preserve previous analysis')
    selection = json.loads(inputs.read_text())
    dataset = Path(selection['prediction_dataset'])
    cfgpath = Path(selection['config'])
    cfg = yaml.safe_load(cfgpath.read_text())
    manifestpath = (cfgpath.parent / cfg['manifest']).resolve()
    manifest = json.loads(manifestpath.read_text())
    sources = {str(p): digest(p) for p in (inputs, cfgpath, manifestpath, Path(__file__),
               dataset/'manifest.json', dataset/'conditions.csv', dataset/'runs.csv')}
    frozen = json.loads((dataset/'manifest.json').read_text())
    for name, sha in frozen['output_hashes'].items():
        require(digest(dataset/name) == sha, 'Dataset output changed: ' + name)
    for name, sha in frozen['source_hashes'].items():
        require(digest(Path(name)) == sha, 'Campaign source changed: ' + name)
        sources[name] = sha
    with (dataset/'conditions.csv').open(newline='') as stream:
        conditions = {r['model']: r for r in csv.DictReader(stream) if r['batch_size'] == '1'}
    with (dataset/'runs.csv').open(newline='') as stream:
        runs = list(csv.DictReader(stream))
    classes = [k for k, v in sorted(manifest['class_to_index'].items(), key=lambda x: x[1])]
    test = sorted((s for s in manifest['samples'] if s['split'] == 'test'),
                  key=lambda s: s['split_position'])
    require(len(test) == 4050, 'Unexpected test count')
    rows = []
    for filename in selection['accuracy_files']:
        path = Path(filename); result = json.loads(path.read_text()); meta = result['runtime_metadata']
        sources[str(path)] = digest(path)
        name = meta['model_name']
        require(result['status'] == 'completed' and result['result_type'] == 'checkpoint_accuracy',
                'Accuracy result not completed')
        require(meta['device'] == 'cpu' and meta['dtype'] == 'float32' and meta['autocast'] is False
                and meta['config']['batch_size'] == 1 and meta['torch_num_threads'] == 4,
                'Accuracy protocol mismatch')
        for key, value in [('manifest_sha256', digest(manifestpath)),
                           ('split_sha256', manifest['split_sha256']),
                           ('assignment_sha256', manifest['assignment_sha256'])]:
            require(result['dataset'][key] == value, 'Dataset identity mismatch: '+key)
        linked = [r for r in runs if r['model'] == name and r['batch_size'] == '1']
        require(len(linked) == 3, 'Expected three batch-one cost runs')
        for run in linked:
            require(run['checkpoint_sha256'] == meta['checkpoint_sha256'], 'Checkpoint mismatch')
            raw = json.loads(Path(run['inference_file']).read_text())
            for key in ('torch_version', 'torchvision_version', 'pillow_version', 'dtype',
                        'device', 'torch_num_threads'):
                require(meta[key] == raw['runtime_metadata'][key], 'Runtime mismatch: '+key)
            prep = dict(result['preprocessing']); size = prep.pop('image_size'); prep['resize'] = [size, size]
            require(prep == raw['preprocessing'], 'Preprocessing mismatch')
        verify_predictions(result, test, classes)
        c = conditions[name]
        require(int(c['repeat_count']) == 3 and set(json.loads(c['run_ids'])) ==
                {r['run_id'] for r in linked}, 'Condition run identity mismatch')
        row = {'model': name, 'family': c['family'], 'batch_size': 1,
               'accuracy': result['metrics']['accuracy'], 'macro_f1': result['metrics']['macro_f1'],
               'correct_images': result['metrics']['correct_images'], 'evaluated_images': len(test),
               'accuracy_difference_percentage_points': result['colab_comparison']['accuracy_difference_percentage_points'],
               'accuracy_file': str(path), 'accuracy_run_id': result['run_id'],
               'checkpoint_sha256': meta['checkpoint_sha256'], 'cost_run_ids': json.loads(c['run_ids']),
               'cost_repeat_count': 3}
        for key in ('estimated_energy_per_image_j', 'estimated_energy_per_image_j_sample_sd',
                    'pipeline_ms_per_image', 'pipeline_ms_per_image_sample_sd'):
            row[key] = float(c[key])
        rows.append(row)
    require(len(rows) == len(conditions) == 8 and {r['model'] for r in rows} == set(conditions),
            'Expected all eight models exactly once')
    for label, costs in [('accuracy_energy', ('estimated_energy_per_image_j',)),
                         ('accuracy_time', ('pipeline_ms_per_image',)),
                         ('accuracy_energy_time', ('estimated_energy_per_image_j','pipeline_ms_per_image'))]:
        dominated = dominators(rows, costs)
        for row in rows:
            row[label+'_dominators'] = dominated[row['model']]
            row[label+'_frontier'] = not dominated[row['model']]
    summary = {'schema_version': '1.0', 'result_type': 'pi_local_accuracy_pareto',
               'status': 'audited', 'rows': rows, 'source_hashes': sources,
               'qualifications': ['Exact descriptive dominance on three-repeat cost means, not statistical dominance.',
                 'Accuracy: all 4050 test images once; cost: 100 unique images cycled three times per run.',
                 'Accuracy and cost collected separately on different dates, not jointly measured.',
                 'Energy is conditional PowerJoular software estimation; local physical validation false.',
                 'No batch-two/four accuracy conclusion, fitting or prediction change.',
                 'Boundary frequency/utilization observations are not measured-interval averages.']}
    output.mkdir(parents=True)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    with (output/'models.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, list) else v for k,v in r.items()} for r in rows)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = build(args.inputs, args.output)
    print(json.dumps({'status': result['status'], 'models': len(result['rows']),
                      'frontier': [r['model'] for r in result['rows'] if r['accuracy_energy_time_frontier']]}, indent=2))
