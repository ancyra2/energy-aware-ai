"""Register verified checkpoints, or explicitly run local classification accuracy.

No Pi cost campaign is implemented here. Prospective test costs remain gated by
the separate final V4 lock and sealed forecasts. Default mode only verifies files.
"""
from __future__ import annotations

import argparse
from datetime import UTC, datetime
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
AUDIT = Path('docs/analysis/pi5-v4-checkpoints-20261013/audit.json')
OUTPUT = Path('docs/analysis/pi5-v4-runtime-20261013')
CONFIG = Path('configs/v4_accuracy.yaml')
DESIGN = Path('docs/analysis/pi5-v4-design-20261013/plan.json')
MODELS = ('mobilenet_v2', 'mnasnet1_0', 'efficientnet_v2_s', 'resnext50_32x4d',
          'regnet_x_400mf', 'densenet169', 'alexnet', 'vgg11_bn', 'googlenet')


def digest(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def verify_hashes(root: Path, hashes: dict[str, str]) -> None:
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('Missing source hashes')
    for relative, expected in hashes.items():
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or digest(path) != expected:
            raise ValueError(f'Pinned input changed or unsafe: {relative}')


def write_new_or_identical(path: Path, data: dict) -> None:
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f'Registered file differs; use a new version: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        handle.write(json.dumps(data, indent=2, allow_nan=False) + '\n')


def checkpoint_reference(audit: dict, root: Path = ROOT) -> dict:
    rows = audit['models']
    if (audit['status'] != 'verified_metadata'
            or tuple(row['model'] for row in rows) != MODELS
            or not all(row['state_keys_shapes_dtypes_verified']
                       and row['strict_meta_state_load'] for row in rows)):
        raise ValueError('Expected all nine registered meta-audited checkpoints')
    return {'schema_version': '1.0', 'result_type': 'checkpoint_hash_reference',
            'source_audit': str(AUDIT), 'source_audit_sha256': digest(root / AUDIT),
            'split': {'sha256': audit['split']['sha256']},
            'checkpoints': [
                {'path': str(root / row['checkpoint_path']),
                 'sha256': row['checkpoint_sha256'], 'strict_state_load': None,
                 'strict_meta_state_load': True,
                 'training_metadata': {'model_name': row['model'],
                                       'prediction_role': row['prediction_role']}}
                for row in rows],
            'notice': 'Restricted meta audit only. Numerical strict loading and '
                      'full-test CPU FP32 accuracy remain operator work.'}


def accuracy_settings(root: Path) -> dict:
    values = yaml.safe_load((root / CONFIG).read_text())
    expected = {'model', 'checkpoint_root', 'checkpoint_audit', 'manifest', 'binding',
                'dataset_root', 'output_directory', 'batch_size', 'threads', 'device',
                'environment_label'}
    if (not isinstance(values, dict) or set(values) != expected
            or values['model'] != MODELS[0] or values['batch_size'] != 1
            or values['threads'] != 4 or values['device'] != 'cpu'
            or values['environment_label'] != 'pi5-v4-local-accuracy-v1'):
        raise ValueError('Registered classification protocol differs')
    for key in ('checkpoint_root', 'checkpoint_audit', 'manifest', 'binding',
                'dataset_root', 'output_directory'):
        path = (root / CONFIG.parent / values[key]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Accuracy path outside repository')
        values[key] = path
    if values['checkpoint_audit'] != (root / OUTPUT / 'checkpoint_reference.json').resolve():
        raise ValueError('Unexpected checkpoint reference')
    if values['checkpoint_root'] != (root / 'artifacts/eurosat_thesis_v4_models').resolve():
        raise ValueError('Unexpected fixed checkpoint root')
    for key in ('checkpoint_root', 'dataset_root'):
        if values['output_directory'].is_relative_to(values[key]):
            raise ValueError('Results cannot modify source bundle/dataset')
    return values


def verify_inputs(root: Path) -> tuple[dict, dict]:
    audit = json.loads((root / AUDIT).read_text())
    verify_hashes(root, audit['source_hashes'])
    verify_hashes(root, audit['protected_v3_source_hashes'])
    plan = json.loads((root / DESIGN).read_text())
    verify_hashes(root, plan['source_hashes'])
    if tuple(r['model'] for r in plan['config']['new_models']) != MODELS:
        raise ValueError('Registered model order changed')
    settings = accuracy_settings(root)
    binding = json.loads(settings['binding'].read_text())
    manifest = json.loads(settings['manifest'].read_text())
    if (binding['split_sha256'] != audit['split']['sha256']
            or digest(settings['manifest']) != binding['manifest_sha256']
            or manifest['split_sha256'] != binding['split_sha256']
            or binding['counts']['test'] != 4050 or manifest['counts']['test'] != 4050
            or binding['class_to_index'] != {c: i for i, c in enumerate(audit['split']['classes'])}):
        raise ValueError('Split, class order or full-test binding differs')
    return audit, settings


def register(root: Path = ROOT) -> dict:
    audit, settings = verify_inputs(root)
    reference = root / OUTPUT / 'checkpoint_reference.json'
    write_new_or_identical(reference, checkpoint_reference(audit, root))
    paths = [AUDIT, DESIGN, CONFIG, OUTPUT / 'checkpoint_reference.json',
             Path('scripts/run_pi_v4_validation.py'), Path('pyproject.toml'),
             settings['manifest'].relative_to(root), settings['binding'].relative_to(root)]
    paths += [p.relative_to(root) for p in sorted((root / 'src/energy_benchmark').rglob('*.py'))]
    record = {'schema_version': '1.0', 'result_type': 'pi_v4_accuracy_registration',
              'status': 'registered_before_local_accuracy', 'execution_performed': False,
              'input_hashes': {str(p): digest(root / p) for p in paths},
              'accuracy_protocol': {'models': list(MODELS), 'images_per_model': 4050,
                                    'batch_size': 1, 'threads': 4, 'device': 'cpu',
                                    'dtype': 'float32', 'autocast': False,
                                    'warmup': None, 'test_traversals': 1},
              'accuracy_readiness': 'complete', 'v4_feature_readiness': 'pending',
              'cost_execution_enabled': False,
              'notice': 'Classification accuracy cannot select/exclude architectures or '
                        'tune V4. No performance/energy targets collected by this stage.'}
    write_new_or_identical(root / OUTPUT / 'registration.json', record)
    return record


def check(root: Path = ROOT) -> dict:
    record = json.loads((root / OUTPUT / 'registration.json').read_text())
    verify_hashes(root, record['input_hashes'])
    audit, _ = verify_inputs(root)
    if json.loads((root / OUTPUT / 'checkpoint_reference.json').read_text()) != checkpoint_reference(audit, root):
        raise ValueError('Checkpoint reference differs from accepted audit')
    if record['cost_execution_enabled'] is not False or record['accuracy_protocol']['models'] != list(MODELS):
        raise ValueError('Registration does not authorize this stage')
    return record


def operator_commands(models: tuple[str, ...] = MODELS) -> list[list[str]]:
    if not models or len(set(models)) != len(models) or any(m not in MODELS for m in models):
        raise ValueError('Unregistered accuracy model')
    return [[sys.executable, '-m', 'energy_benchmark.cli', 'evaluate-images',
             '--config', str(CONFIG), '--model', model] for model in models]


def validate_result(document: dict, model: str, audit: dict, settings: dict) -> None:
    expected = next(row for row in audit['models'] if row['model'] == model)
    runtime = document['runtime_metadata']
    config = runtime['config']
    data = document['dataset']
    for key in ('accuracy', 'macro_f1'):
        value = document['metrics'][key]
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f'{model}: {key} must be a finite fraction in [0,1]')
    if not isinstance(document.get('run_id'), str) or not document['run_id']:
        raise ValueError('Missing accuracy run ID')
    if (document['schema_version'] != '1.0' or document['result_type'] != 'checkpoint_accuracy' or document['status'] != 'completed'
            or runtime['model_name'] != model or runtime['checkpoint_sha256'] != expected['checkpoint_sha256']
            or runtime['device'] != 'cpu' or runtime['dtype'] != 'float32' or runtime['autocast'] is not False
            or runtime['torch_num_threads'] != 4 or config['batch_size'] != 1 or config['threads'] != 4
            or config['device'] != 'cpu' or config['environment_label'] != settings['environment_label']
            or data['split_sha256'] != audit['split']['sha256']
            or data['test_images'] != 4050 or document['metrics']['evaluated_images'] != 4050
            or data['manifest_sha256'] != digest(settings['manifest'])
            or document['class_names'] != audit['split']['classes']
            or document['training_metadata']['training_contract_sha256'] != audit['training_contract_sha256']
            or any(k in document for k in ('statistics', 'telemetry', 'energy'))):
        raise ValueError(f'{model}: returned result violates registered accuracy protocol')
    predictions = document['predictions']
    if (len(predictions) != 4050 or len({r['sample_id'] for r in predictions}) != 4050
            or [r['test_position'] for r in predictions] != list(range(4050))):
        raise ValueError('Full-test image coverage differs')
    manifest = json.loads(settings['manifest'].read_text())
    samples = sorted((r for r in manifest['samples'] if r['split'] == 'test'),
                     key=lambda r: r['split_position'])
    if [r['sample_id'] for r in predictions] != [r['sample_id'] for r in samples]:
        raise ValueError('Ordered test image IDs differ from registered manifest')


def run_accuracy(models: tuple[str, ...] = MODELS, root: Path = ROOT) -> dict:
    check(root)
    audit, settings = verify_inputs(root)
    campaign_id = uuid4().hex
    # This is an accuracy provenance summary, with no elapsed/time-per-image cost.
    directory = settings['output_directory'] / f'accuracy_stage_{campaign_id}'
    directory.mkdir(parents=True, exist_ok=False)
    summary_path = directory / 'summary.json'
    rows = [{'model': name, 'status': 'not_run'} for name in models]
    summary = {'schema_version': '1.0', 'result_type': 'pi_v4_local_accuracy_stage',
               'stage_id': campaign_id, 'status': 'running',
               'created_at_utc': datetime.now(UTC).isoformat(),
               'registration_sha256': digest(root / OUTPUT / 'registration.json'),
               'models': rows, 'completed_count': 0, 'aborted_count': 0,
               'not_run_count': len(rows), 'cost_targets_collected': False,
               'notice': 'Classification results only; all architectures retained regardless of accuracy.'}

    def save() -> None:
        # Replace only this newly allocated invocation's progress sidecar.
        pending = directory / '.summary.json.tmp'
        pending.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
        pending.replace(summary_path)

    save()
    for row, command in zip(rows, operator_commands(models)):
        try:
            check(root)  # No changed source/checkpoint between independent workers.
            print(f"Full-test local accuracy: {row['model']}", flush=True)
            process = subprocess.run(command, cwd=root, check=True, capture_output=False,
                                     stdout=subprocess.PIPE, text=True)
            returned = json.loads(process.stdout)
            path = Path(returned['result_file']).resolve(strict=True)
            csv_path = Path(returned['csv_file']).resolve(strict=True)
            if not all(p.is_relative_to(settings['output_directory']) for p in (path, csv_path)):
                raise ValueError('Worker output outside registered result directory')
            document = json.loads(path.read_text())
            validate_result(document, row['model'], audit, settings)
            if returned['run_id'] != document['run_id']:
                raise ValueError('Worker stdout run ID differs from result JSON')
            row.update(status='completed', run_id=document['run_id'], result_file=str(path),
                       result_sha256=digest(path), csv_file=str(csv_path), csv_sha256=digest(csv_path),
                       accuracy=document['metrics']['accuracy'], macro_f1=document['metrics']['macro_f1'])
            summary['completed_count'] += 1
            summary['not_run_count'] -= 1
            print(json.dumps(returned, indent=2), flush=True)
        except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError, KeyboardInterrupt) as error:
            row.update(status='aborted', reason=f'{type(error).__name__}: {error}')
            summary.update(status='aborted', aborted_count=1,
                           not_run_count=summary['not_run_count'] - 1)
            save()
            break
        save()
    else:
        summary['status'] = 'completed'
        save()
    return {'summary_file': str(summary_path), 'status': summary['status'],
            'completed_count': summary['completed_count'], 'aborted_count': summary['aborted_count'],
            'not_run_count': summary['not_run_count']}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--register', action='store_true', help='Hash registration only; no inference')
    modes.add_argument('--stage', choices=('accuracy',), help='Explicit operator-only CPU classification')
    parser.add_argument('--model', choices=MODELS, help='Evaluate only this model; no hidden resume')
    args = parser.parse_args(argv)
    if args.model and args.stage != 'accuracy':
        parser.error('--model requires --stage accuracy')
    try:
        if args.register:
            register()
        record = check()
        if args.stage:
            result = run_accuracy((args.model,) if args.model else MODELS)
            print(json.dumps(result, indent=2))
            return 0 if result['status'] == 'completed' else 2
        print(json.dumps({'status': 'verified_registration_only',
                          'registration': str(ROOT / OUTPUT / 'registration.json'),
                          'accuracy_protocol': record['accuracy_protocol'],
                          'v4_feature_readiness': record['v4_feature_readiness'],
                          'cost_execution_enabled': False}, indent=2))
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as error:
        parser.exit(1, f'V4 accuracy stopped: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
