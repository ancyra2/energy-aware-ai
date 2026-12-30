"""Recompute the completed nine-model Pi accuracy stage from saved predictions.

Read-only inputs; no checkpoint/model loading, image decoding, inference, timing,
energy target access, training or prediction fitting. Outputs are new or identical.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path
import re
from typing import Any

from energy_benchmark.benchmark.accuracy import classification_metrics
from energy_benchmark.data.manifest import canonical_hash, validate_no_leakage
from energy_benchmark.models.checkpoint import validate_metadata

import run_pi_v4_validation as runner

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = Path('artifacts/results/v4-accuracy-v1/accuracy_stage_060cc2adfc7849f5a567685fa8675567/summary.json')
OUTPUT = Path('docs/analysis/pi5-v4-local-accuracy-20261013')
REGISTRATION = runner.OUTPUT / 'registration.json'
UUID_PATTERN = re.compile(r'^[0-9a-f]{32}$')
CSV_FIELDS = ['schema_version', 'result_type', 'run_id', 'model_name', 'device', 'dtype',
              'autocast', 'checkpoint_sha256', 'manifest_sha256', 'batch_size', 'threads',
              'environment_label', 'evaluated_images', 'correct_images', 'accuracy',
              'macro_f1', 'accuracy_difference_percentage_points', 'macro_f1_difference']


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def read_json(path: Path) -> Any:
    def invalid(token: str) -> None:
        raise ValueError(f'Nonfinite JSON value {token}: {path}')
    return json.loads(path.read_text(), parse_constant=invalid)


def same_values(actual: Any, expected: Any, label: str) -> None:
    """Compare every metric/metadata leaf; integers and booleans stay distinct."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), label + ': fields differ')
        for key, value in expected.items():
            same_values(actual[key], value, f'{label}.{key}')
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), label + ': list coverage differs')
        for index, value in enumerate(expected):
            same_values(actual[index], value, f'{label}[{index}]')
    elif type(expected) is float:
        require(type(actual) in (float, int) and math.isfinite(actual) and
                math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), label + ': numeric value differs')
    else:
        require(type(actual) is type(expected) and actual == expected, label + ': value/type differs')


def validate_stage(summary: dict, registration: dict, registration_hash: str) -> None:
    same_values(registration['accuracy_protocol'], {
        'models': list(runner.MODELS), 'images_per_model': 4050, 'batch_size': 1, 'threads': 4,
        'device': 'cpu', 'dtype': 'float32', 'autocast': False, 'warmup': None, 'test_traversals': 1,
    }, 'registration accuracy protocol')
    require(registration['schema_version'] == '1.0' and
            registration['result_type'] == 'pi_v4_accuracy_registration' and
            registration['status'] == 'registered_before_local_accuracy' and
            registration['execution_performed'] is False and
            registration['cost_execution_enabled'] is False, 'Unrecognized accuracy registration')
    require(summary['schema_version'] == '1.0' and summary['result_type'] == 'pi_v4_local_accuracy_stage'
            and summary['status'] == 'completed' and summary['registration_sha256'] == registration_hash,
            'Stage status/registration mismatch')
    require(isinstance(summary['stage_id'], str) and UUID_PATTERN.fullmatch(summary['stage_id']),
            'Invalid stage ID')
    same_values({key: summary[key] for key in ('completed_count', 'aborted_count', 'not_run_count', 'cost_targets_collected')},
                {'completed_count': 9, 'aborted_count': 0, 'not_run_count': 0, 'cost_targets_collected': False},
                'stage completion counts')
    rows = summary['models']
    require(isinstance(rows, list) and [row['model'] for row in rows] == list(runner.MODELS),
            'Expected all nine models in registered order')
    expected_fields = {'model', 'status', 'run_id', 'result_file', 'result_sha256', 'csv_file',
                       'csv_sha256', 'accuracy', 'macro_f1'}
    require(all(set(row) == expected_fields and row['status'] == 'completed' for row in rows),
            'Incomplete or unexpected stage row')
    require(all(isinstance(row['run_id'], str) and UUID_PATTERN.fullmatch(row['run_id']) for row in rows)
            and len({row['run_id'] for row in rows}) == 9, 'Duplicate/invalid run IDs')
    for key in ('result_file', 'csv_file'):
        require(len({row[key] for row in rows}) == 9, 'Duplicate saved result paths')


def recompute_predictions(document: dict, samples: list[dict], classes: list[str]) -> dict:
    predictions = document['predictions']
    require(len(predictions) == len(samples) and len({row['sample_id'] for row in predictions}) == len(samples),
            'Prediction coverage/duplicate image differs')
    matrix = [[0] * len(classes) for _ in classes]
    for position, (prediction, sample) in enumerate(zip(predictions, samples)):
        require(set(prediction) == {'sample_id', 'test_position', 'target', 'prediction'},
                'Prediction schema differs')
        require(type(prediction['test_position']) is int and prediction['test_position'] == position
                and type(sample['split_position']) is int and sample['split_position'] == position,
                'Prediction test order differs')
        require(prediction['sample_id'] == sample['sample_id'], 'Prediction sample ID/order differs')
        target, label = prediction['target'], prediction['prediction']
        require(type(target) is int and type(label) is int and type(sample['class_index']) is int
                and 0 <= target < len(classes) and 0 <= label < len(classes), 'Invalid target/prediction label')
        require(target == sample['class_index'] and classes[target] == sample['class_name'],
                'True target differs from bound manifest')
        matrix[target][label] += 1
    recomputed = classification_metrics(matrix, classes)
    same_values(document['metrics'], recomputed, 'saved/recomputed metrics')
    return recomputed


def colab_comparison(metrics: dict, reference: dict) -> dict:
    total = metrics['evaluated_images']
    accuracy, f1 = reference['colab_test_accuracy'], reference['colab_test_macro_f1']
    require(type(total) is int and total > 0, 'Invalid evaluated image count')
    require(all(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
                for value in (accuracy, f1)), 'Invalid imported Colab metric')
    raw_correct = accuracy * total
    correct = round(raw_correct)
    require(math.isclose(raw_correct, correct, rel_tol=0, abs_tol=1e-8),
            'Colab accuracy does not represent an integer correct-image count')
    return {'colab_correct_images': correct, 'colab_accuracy': accuracy, 'colab_macro_f1': f1,
            'accuracy_change_percentage_points': 100 * (metrics['accuracy'] - accuracy),
            'net_correct_image_change': metrics['correct_images'] - correct,
            'macro_f1_change': metrics['macro_f1'] - f1}


def expected_csv(document: dict) -> dict:
    runtime, dataset = document['runtime_metadata'], document['dataset']
    return {'schema_version': document['schema_version'], 'result_type': document['result_type'],
            'run_id': document['run_id'], 'model_name': runtime['model_name'],
            'device': runtime['device'], 'dtype': runtime['dtype'], 'autocast': runtime['autocast'],
            'checkpoint_sha256': runtime['checkpoint_sha256'], 'manifest_sha256': dataset['manifest_sha256'],
            'batch_size': runtime['config']['batch_size'], 'threads': runtime['config']['threads'],
            'environment_label': runtime['config']['environment_label'],
            **{key: document['metrics'][key] for key in ('evaluated_images', 'correct_images', 'accuracy', 'macro_f1')},
            **{key: document['colab_comparison'][key] for key in
               ('accuracy_difference_percentage_points', 'macro_f1_difference')}}


def validate_csv(path: Path, document: dict) -> None:
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames == CSV_FIELDS, 'Saved CSV columns differ')
        rows = list(reader)
    require(len(rows) == 1, 'Expected one saved accuracy CSV row')
    expected = expected_csv(document)
    for key, value in expected.items():
        supplied = rows[0][key]
        if type(value) is float:
            number = float(supplied)
            same_values(number, value, 'CSV ' + key)
        else:
            require(supplied == str(value), 'Saved CSV differs: ' + key)


def runtime_signature(runtime: dict) -> dict:
    require(runtime['device'] == runtime['device_name'] == 'cpu' and runtime['dtype'] == 'float32'
            and runtime['autocast'] is False, 'Runtime must be CPU FP32 without autocast')
    require(type(runtime['torch_num_threads']) is int and runtime['torch_num_threads'] == 4,
            'Runtime thread count differs')
    same_values(runtime['config'], {'batch_size': 1, 'threads': 4, 'device': 'cpu',
                'environment_label': 'pi5-v4-local-accuracy-v1'}, 'runtime classification config')
    system = runtime['system']
    require(system['architecture'] == 'aarch64' and system['cpu_model'] == 'Cortex-A76'
            and type(system['logical_cpu_count']) is int and system['logical_cpu_count'] == 4
            and type(system['physical_core_count']) is int and system['physical_core_count'] == 4,
            'Reported system differs from Pi5 CPU target')
    require(all(isinstance(system[key], str) and system[key] for key in ('os', 'os_version', 'kernel', 'python_version')),
            'Incomplete reported system signature')
    require(all(isinstance(runtime[key], str) and runtime[key]
                for key in ('torch_version', 'torchvision_version', 'pillow_version')),
            'Missing runtime dependency versions')
    return {key: value for key, value in runtime.items() if key not in ('model_name', 'checkpoint_sha256')}


def validate_context(document: dict, expected: dict, checkpoint_record: dict,
                     audit: dict, settings: dict, manifest: dict, binding: dict, contract: dict) -> None:
    runner.validate_result(document, expected['model'], audit, settings)
    runtime, training = document['runtime_metadata'], document['training_metadata']
    runtime_signature(runtime)
    validate_metadata(training)  # pure schema/provenance validation; no checkpoint/model load
    for key, value in checkpoint_record['training_metadata'].items():
        same_values(training.get(key), value, 'fixed checkpoint training metadata ' + key)
    same_values(training['training_config'], contract['contract'], 'saved training contract')
    require(training['training_contract_sha256'] == contract['training_contract_sha256'] ==
            audit['training_contract_sha256'] == canonical_hash(contract['contract']), 'Training contract digest differs')
    same_values(document['dataset'], {
        'manifest_sha256': runner.digest(settings['manifest']), 'assignment_sha256': manifest['assignment_sha256'],
        'split_sha256': audit['split']['sha256'], 'test_images': 4050,
        'coverage': 'each test image exactly once; final partial batch retained',
    }, 'dataset provenance/coverage')
    require(manifest['assignment_sha256'] == binding['assignment_sha256'], 'Dataset assignment differs from binding')
    same_values(document['preprocessing'], {
        'image_size': 224, 'interpolation': 'bilinear', 'antialias': True, 'crop': None,
        'input': 'PIL RGB -> float32 CHW / 255', 'mean': [.485, .456, .406], 'std': [.229, .224, .225],
    }, 'common preprocessing')
    evaluation = binding['evaluation']
    require(evaluation['resize'] == [224, 224] and evaluation['interpolation'] == 'bilinear'
            and evaluation['antialias'] is True and evaluation['crop'] is None
            and evaluation['mean'] == [.485, .456, .406] and evaluation['std'] == [.229, .224, .225],
            'Bound preprocessing differs')
    require(runtime['checkpoint_sha256'] == checkpoint_record['sha256'] == expected['checkpoint_sha256'],
            'Fixed checkpoint hash differs')
    require(training['model_specification']['role'] == expected['prediction_role'] and
            training['model_specification']['family_group'] == expected['family_group'], 'Architecture role/group differs')
    require(not any(key in document for key in ('statistics', 'telemetry', 'energy', 'latency', 'throughput')),
            'Unexpected cost fields in classification result')


def analyze(summary_path: Path, *, repo: Path = ROOT) -> dict:
    repo = repo.resolve()
    registration = runner.check(repo)
    audit, settings = runner.verify_inputs(repo)
    summary_path = summary_path.resolve(strict=True)
    require(summary_path.is_relative_to(settings['output_directory']), 'Stage summary outside registered result directory')
    summary = read_json(summary_path)
    registration_hash = runner.digest(repo / REGISTRATION)
    validate_stage(summary, registration, registration_hash)
    require(summary_path.name == 'summary.json' and summary_path.parent.name == f"accuracy_stage_{summary['stage_id']}",
            'Stage summary path/identity mismatch')
    manifest, binding = read_json(settings['manifest']), read_json(settings['binding'])
    require(canonical_hash(manifest['samples']) == manifest['assignment_sha256'] == binding['assignment_sha256'],
            'Bound manifest assignment hash differs')
    validate_no_leakage(manifest['samples'])
    classes = audit['split']['classes']
    samples = sorted((row for row in manifest['samples'] if row['split'] == 'test'),
                     key=lambda row: row['split_position'])
    require(len(samples) == 4050 and len({row['sample_id'] for row in samples}) == 4050,
            'Expected exact 4,050-image bound test panel')
    contract_path = settings['checkpoint_root'] / 'training_contract.json'
    contract = read_json(contract_path)
    source_hashes = dict(registration['input_hashes'])
    source_hashes.update(audit['source_hashes'])
    for path in (repo / REGISTRATION, summary_path, contract_path,
                 repo / 'scripts/analyze_v4_local_accuracy.py', repo / 'tests/test_v4_accuracy_analysis.py'):
        source_hashes[str(path)] = runner.digest(path)
    records, signature, paths = [], None, set()
    for stage in summary['models']:
        name = stage['model']
        expected = next(row for row in audit['models'] if row['model'] == name)
        checkpoint_record = next(row for row in audit['checkpoints'] if row['training_metadata']['model_name'] == name)
        json_path, csv_path = (Path(stage[key]).resolve(strict=True) for key in ('result_file', 'csv_file'))
        require(json_path.is_relative_to(settings['output_directory']) and csv_path.is_relative_to(settings['output_directory'])
                and json_path.suffix == '.json' and csv_path == json_path.with_suffix('.csv')
                and json_path not in paths and csv_path not in paths, 'Unsafe, duplicate or unmatched saved JSON/CSV path')
        paths.update((json_path, csv_path))
        require(runner.digest(json_path) == stage['result_sha256'] and runner.digest(csv_path) == stage['csv_sha256'],
                'Saved result JSON/CSV hash differs')
        document = read_json(json_path)
        require(stage['run_id'] == document['run_id'], 'Stage/result run ID differs')
        validate_context(document, expected, checkpoint_record, audit, settings, manifest, binding, contract)
        current = runtime_signature(document['runtime_metadata'])
        if signature is None:
            signature = current
        else:
            same_values(current, signature, 'cross-model runtime/system consistency')
        recomputed = recompute_predictions(document, samples, classes)
        same_values(stage['accuracy'], recomputed['accuracy'], 'stage accuracy')
        same_values(stage['macro_f1'], recomputed['macro_f1'], 'stage macro-F1')
        comparison = colab_comparison(recomputed, expected)
        same_values(document['colab_comparison'], {
            'accuracy_difference_percentage_points': comparison['accuracy_change_percentage_points'],
            'macro_f1_difference': comparison['macro_f1_change'],
            'reference_precision': 'Colab CUDA FP16 autocast when CUDA available', 'automatic_pass_fail': None,
        }, 'recorded Colab comparison')
        validate_csv(csv_path, document)
        source_hashes[str(json_path)] = stage['result_sha256']
        source_hashes[str(csv_path)] = stage['csv_sha256']
        records.append({'model': name, 'prediction_role': expected['prediction_role'],
            'family_group': expected['family_group'], 'run_id': document['run_id'],
            'result_file': str(json_path), 'result_sha256': stage['result_sha256'],
            'csv_file': str(csv_path), 'csv_sha256': stage['csv_sha256'],
            'checkpoint_sha256': expected['checkpoint_sha256'], 'parameter_count': expected['parameter_count'],
            'pi_evaluated_images': recomputed['evaluated_images'], 'pi_correct_images': recomputed['correct_images'],
            'pi_accuracy': recomputed['accuracy'], 'pi_macro_f1': recomputed['macro_f1'], **comparison,
            'metrics': recomputed, 'all_saved_metrics_verified': True,
            'ordered_predictions_and_manifest_targets_verified': True, 'automatic_pass_fail': None})
    runner.verify_hashes(repo, source_hashes)
    runner.verify_hashes(repo, audit['protected_v3_source_hashes'])
    require(runner.check(repo) == registration, 'Registration changed during analysis')
    return {'schema_version': '1.0', 'result_type': 'v4_local_accuracy_analysis', 'status': 'verified',
        'repository_root': str(repo),
        'source_directories': {'checkpoint_root': str(settings['checkpoint_root']),
                               'dataset_root': str(settings['dataset_root']),
                               'manifest_parent': str(settings['manifest'].parent)},
        'stage_id': summary['stage_id'], 'summary_file': str(summary_path), 'summary_sha256': runner.digest(summary_path),
        'registration_sha256': registration_hash, 'checkpoint_audit_sha256': runner.digest(repo / runner.AUDIT),
        'counts': {'models': 9, 'images_per_model': 4050, 'image_classifications': 36450,
                   'development_models': 6, 'prospective_test_models': 3},
        'training_contract_sha256': audit['training_contract_sha256'], 'dataset': {
            'manifest_sha256': runner.digest(settings['manifest']), 'assignment_sha256': manifest['assignment_sha256'],
            'split_sha256': audit['split']['sha256'], 'class_names': classes,
            'ordered_test_sample_ids_verified': True, 'current_pixel_files_reread_by_analysis': False},
        'runtime_signature': signature, 'accuracy_protocol': registration['accuracy_protocol'],
        'models': records, 'source_hashes': dict(sorted(source_hashes.items())),
        'protected_v3_source_hashes': audit['protected_v3_source_hashes'], 'cost_targets_collected': False,
        'qualifications': [
            'All metrics and per-class values were recomputed from saved ordered predictions and bound manifest targets; no CNN inference, checkpoint load, image decode or new dataset traversal was executed by this analysis.',
            'Pi results use CPU FP32, batch one, four threads and no autocast. Colab references use the delivered CUDA FP16-autocast checkpoints and different framework versions.',
            'Colab correct-image counts are inferred only from accuracy times 4,050 after verifying integer consistency. Net correct-image differences compare totals, not paired image disagreements.',
            'Colab per-image predictions were not supplied. Equal accuracy or correct totals does not establish identical predictions, and observed differences do not identify their cause.',
            'No automatic agreement tolerance or pass/fail threshold was applied. All nine fixed architectures remain selected, including MNASNet1.0 and AlexNet.',
            'Classification accuracy validates the task; it is not a V4 predictor input, checkpoint tuning criterion or architecture exclusion criterion.',
            'No timing, latency, throughput or energy targets were read or generated; no V4 fitting occurred. Prospective architecture costs remain gated by the final V4 lock and sealed forecasts.',
            'This analysis verifies saved records and provenance. It does not physically identify the board or independently reproduce the operator execution; current pixel files were not reread.',
        ]}


def report_text(result: dict) -> str:
    system, runtime = result['runtime_signature']['system'], result['runtime_signature']
    text = ('# Pi V4 full-test local accuracy\n\n'
        'The operator completed all nine registered models on the exact saved 4,050-image test sequence '
        '(36,450 classifications). This read-only analysis verified registration, checkpoint/training/data linkage, '
        'JSON/CSV hashes and all predictions, then recomputed each confusion matrix and all aggregate/per-class metrics. '
        'No numerical CNN execution or new experiment occurred during analysis.\n\n'
        f"All records report {system['os']} {system['os_version']}, kernel {system['kernel']}, "
        f"{system['architecture']} / {system['cpu_model']}, Python {system['python_version']}, "
        f"torch {runtime['torch_version']}, torchvision {runtime['torchvision_version']} and Pillow {runtime['pillow_version']}. "
        'The classification contract was CPU FP32, batch one, four threads and no autocast.\n\n'
        '| Model | V4 role | Pi correct/4050 | Pi accuracy (%) | Pi macro-F1 | Δaccuracy (pp) | Net Δcorrect | Δmacro-F1 |\n'
        '|---|---|---:|---:|---:|---:|---:|---:|\n')
    for row in result['models']:
        text += (f"| {row['model']} | {row['prediction_role']} | {row['pi_correct_images']}/4050 | "
                 f"{100 * row['pi_accuracy']:.4f} | {row['pi_macro_f1']:.6f} | "
                 f"{row['accuracy_change_percentage_points']:+.6f} | {row['net_correct_image_change']:+d} | "
                 f"{row['macro_f1_change']:+.6f} |\n")
    text += ('\nDifferences are Pi minus the imported Colab reference. The correct-image change is a difference '
             'between aggregate totals. Colab per-image predictions are unavailable, so it is not an image-disagreement count. '
             'The table rounds display values; the JSON/CSV preserve the calculated values.\n\n')
    for qualification in result['qualifications']:
        text += qualification + '\n\n'
    text += ('All fixed checkpoints and raw results were preserved, and protected V3 hashes were verified before and after '
             'analysis. No architecture was removed or retrained. Static V4 feature auditing, the environment bridge and '
             'registered development costs remain subsequent gates; prospective test costs still require the final V4 lock.\n\n'
             'Reproduce the saved-record analysis without CNN execution:\n\n'
             '```bash\n.venv/bin/python scripts/analyze_v4_local_accuracy.py\n```\n')
    return text


def write_outputs(result: dict, output: Path) -> None:
    output = output.resolve()
    protected_directories = [Path(result['summary_file']).parent.parent]
    protected_directories += [Path(row['result_file']).parent for row in result['models']]
    protected_directories += [Path(path) for path in result.get('source_directories', {}).values()]
    require(not any(output.is_relative_to(path.resolve()) for path in protected_directories),
            'Analysis outputs must not modify supplied results or source directories')
    repo = Path(result.get('repository_root', ROOT))
    inputs = {(repo / path).resolve() for path in result.get('source_hashes', {})}
    require(not any((output / name).resolve() in inputs for name in ('analysis.json', 'accuracy.csv', 'REPORT.md')),
            'Analysis output would overwrite a known input file')
    fields = ['model', 'prediction_role', 'family_group', 'pi_evaluated_images', 'pi_correct_images',
              'pi_accuracy', 'pi_macro_f1', 'colab_correct_images', 'colab_accuracy', 'colab_macro_f1',
              'accuracy_change_percentage_points', 'net_correct_image_change', 'macro_f1_change',
              'run_id', 'checkpoint_sha256', 'result_sha256', 'csv_sha256']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: row[key] for key in fields} for row in result['models'])
    outputs = {'analysis.json': json.dumps(result, indent=2, allow_nan=False) + '\n',
               'accuracy.csv': stream.getvalue(), 'REPORT.md': report_text(result)}
    for name, text in outputs.items():
        path = output / name
        if path.exists():
            require(path.read_bytes() == text.encode(), 'Previous analysis differs; use a new output/version')
    output.mkdir(parents=True, exist_ok=True)
    for name, text in outputs.items():
        path = output / name
        if not path.exists():
            with path.open('x', newline='') as handle:
                handle.write(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=ROOT / SUMMARY)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    result = analyze(args.summary)
    write_outputs(result, args.output)
    print(json.dumps({'status': result['status'], 'models': len(result['models']),
                      'analysis': str((args.output / 'analysis.json').resolve())}, indent=2))


if __name__ == '__main__':
    main()
