"""Audit the fixed nine-model V4 Colab bundle without numerical CNN execution.

Supplied artifacts are read-only. Restricted mmap loading maps tensors to meta;
no weight download, numeric tensor scan, inference, training or Pi cost occurs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import yaml

from prepare_pi_v4_design import digest, require, validate_design, verify_protected_v3

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path('artifacts/eurosat_thesis_v4_models')
DESIGN = Path('configs/pi_prediction_v4_design.yaml')
PLAN = Path('docs/analysis/pi5-v4-design-20261013/plan.json')
PREPARATION = Path('docs/analysis/pi5-v4-colab-20261013/provenance.json')
NOTEBOOK = Path('notebooks/eurosat_v4_extension_colab_v1.ipynb')
SUPPORT = Path('notebooks/v4_colab_support.py')
BINDING = Path('docs/analysis/colab-binding-20260921.json')
MANIFEST = Path('artifacts/data-manifests/20260921T110537572387_colab_bound_manifest_ad8f873ad29140aea89ae103b4bb4114.json')
OUTPUT = Path('docs/analysis/pi5-v4-checkpoints-20261013')
PROTOCOL = 'eurosat-v4-extension-colab-v1'
SPLIT_SHA256 = 'c1f50dd023bc089b47d9046dab9aa9eaef78ce48ee5510b634bad0a4c5cbb1c0'
ENUMERATION_SHA256 = '846d4a45ec8cba2706b644e128ecdfc3b5778683155229c66fae74cabdd96411'
TRAIN_TRANSFORM = '''Compose(
    RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0), ratio=(0.75, 1.3333), interpolation=bilinear, antialias=True)
    RandomHorizontalFlip(p=0.5)
    RandomVerticalFlip(p=0.5)
    RandomRotation(degrees=[-20.0, 20.0], interpolation=nearest, expand=False, fill=0)
    ToTensor()
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
)'''
EVAL_TRANSFORM = '''Compose(
    Resize(size=(224, 224), interpolation=bilinear, max_size=None, antialias=True)
    ToTensor()
    Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
)'''
HISTORY_FIELDS = ['phase', 'epoch', 'train_loss', 'train_accuracy', 'train_macro_f1',
                  'val_loss', 'val_accuracy', 'val_macro_f1', 'lr', 'seconds']
RUNTIME_FIELDS = {'python_version', 'torch_version', 'torchvision_version', 'pillow_version',
                  'numpy_version', 'sklearn_version', 'cuda_version', 'gpu', 'device',
                  'amp_enabled', 'reference_precision'}


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(), parse_constant=lambda token: (_ for _ in ()).throw(
        ValueError(f'Nonfinite JSON constant {token}: {path}')))


def local_source(repo: Path, name: str) -> Path:
    path = repo / name
    require(path.resolve().is_relative_to(repo.resolve()), 'Source outside repository')
    require(path.is_file(), f'Missing source: {name}')
    return path


def verify_hashes(repo: Path, hashes: dict[str, str]) -> dict[str, str]:
    require(isinstance(hashes, dict) and bool(hashes), 'Missing source hashes')
    actual = {}
    for name, expected in hashes.items():
        actual[name] = digest(local_source(repo, name))
        require(actual[name] == expected, f'Source hash mismatch: {name}')
    return actual


def expected_contract(specs: dict[str, Any], sources: dict[str, str], classes: list[str]) -> dict[str, Any]:
    return {
        'protocol_id': PROTOCOL, 'source_hashes': sources,
        'model_order': list(specs), 'model_specifications': specs,
        'seed': 42, 'image_size': 224, 'batch_size': 32, 'num_workers': 2,
        'head_epochs': 1, 'finetune_epochs': 8, 'head_lr': 1e-3,
        'finetune_lr': 1e-4, 'weight_decay': 1e-4, 'patience': 3, 'quick_test': False,
        'split_sha256': SPLIT_SHA256, 'enumeration_sha256': ENUMERATION_SHA256,
        'class_names': classes, 'imagenet_mean': [.485, .456, .406],
        'imagenet_std': [.229, .224, .225], 'train_transform': TRAIN_TRANSFORM,
        'eval_transform': EVAL_TRANSFORM, 'optimizer': 'AdamW', 'loss': 'CrossEntropyLoss',
        'scheduler': {'type': 'ReduceLROnPlateau', 'mode': 'max', 'factor': .5, 'patience': 1},
        'selection': 'strict validation macro-F1 improvement across both phases',
        'head_training_mode': 'model.train(); frozen parameters, BN/dropout remain in training mode',
        'persistent_workers': True,
        'worker_rng_note': 'Preview-created persistent workers retained; restart streams need not match',
    }


def validate_contract(document: dict[str, Any], expected: dict[str, Any]) -> str:
    require(set(document) == {'training_contract_sha256', 'contract'}, 'Root contract schema mismatch')
    actual_hash = canonical_hash(document['contract'])
    require(document['training_contract_sha256'] == actual_hash, 'Root contract digest mismatch')
    require(actual_hash == canonical_hash(expected), 'Registered training recipe/partition/source mismatch')
    return actual_hash


def validate_runtime(runtime: dict[str, Any]) -> None:
    require(isinstance(runtime, dict) and set(runtime) == RUNTIME_FIELDS, 'Runtime metadata schema mismatch')
    require(all(isinstance(runtime[key], str) and runtime[key]
                for key in RUNTIME_FIELDS - {'amp_enabled'}), 'Missing runtime version/device information')
    require(runtime['device'] == 'cuda' and runtime['amp_enabled'] is True,
            'Registered Colab CUDA AMP contract mismatch')
    require(runtime['reference_precision'] == 'CUDA FP16 autocast; FP32 parameter storage',
            'Training precision metadata mismatch')


def finite(value: Any, label: str, *, fraction: bool = False) -> float:
    require(type(value) in (int, float, str), f'Invalid numeric value: {label}')
    number = float(value)
    require(math.isfinite(number), f'Nonfinite numeric value: {label}')
    require(not fraction or 0 <= number <= 1, f'Metric outside [0,1]: {label}')
    return number


def same_number(actual: Any, expected: Any, label: str) -> None:
    require(math.isclose(finite(actual, label), finite(expected, label), rel_tol=0, abs_tol=1e-12),
            f'Numeric record mismatch: {label}')


def validate_history(rows: list[dict[str, str]], selected_f1: float) -> dict[str, Any]:
    require(bool(rows) and all(list(row) == HISTORY_FIELDS for row in rows), 'History columns mismatch')
    full = len(rows) - 1
    require(1 <= full <= 8, 'History full-epoch count mismatch')
    expected_order = [('head', 1)] + [('full', epoch) for epoch in range(1, full + 1)]
    require([(row['phase'], int(row['epoch'])) for row in rows] == expected_order,
            'History phase/epoch order mismatch')
    best = -1.0
    stale = 0
    scheduler_best = -math.inf
    bad = 0
    lr = 1e-3
    selection = None
    for index, row in enumerate(rows):
        if row['phase'] == 'full' and row['epoch'] == '1':
            scheduler_best, bad, lr, stale = -math.inf, 0, 1e-4, 0
        for key in HISTORY_FIELDS[2:]:
            value = finite(row[key], f'history {key}', fraction='accuracy' in key or 'f1' in key)
            require(value >= 0 and (key != 'lr' or value > 0), f'Negative history field: {key}')
        score = float(row['val_macro_f1'])
        # Accepted scheduler defaults: relative threshold 1e-4, cooldown=0,
        # min_lr=0 and eps=1e-8; history stores LR after scheduler.step().
        if score > scheduler_best * (1 + 1e-4):
            scheduler_best, bad = score, 0
        else:
            bad += 1
        if bad > 1:
            new_lr = lr * .5
            if lr - new_lr > 1e-8:
                lr = new_lr
            bad = 0
        same_number(row['lr'], lr, 'history post-scheduler LR')
        if score > best:
            best, stale = score, 0
            selection = {'phase': row['phase'], 'epoch': int(row['epoch'])}
        else:
            stale += 1
        require(stale < 3 or index == len(rows) - 1, 'History continues after registered early stopping')
    require(full == 8 or stale >= 3, 'History ended before registered stopping condition')
    same_number(selected_f1, best, 'best validation macro-F1 selection')
    return {'head_epochs_completed': 1, 'full_epochs_completed': full,
            'selected_validation_epoch': selection, 'scheduler_history_consistent': True}


def validate_report(report: dict[str, Any], supports: dict[str, int], accuracy: float,
                    macro_f1: float) -> None:
    require(set(report) == set(supports) | {'accuracy', 'macro avg', 'weighted avg'},
            'Classification report classes/schema mismatch')
    total = sum(supports.values())
    for name, support in supports.items():
        require(set(report[name]) == {'precision', 'recall', 'f1-score', 'support'}, 'Report class fields mismatch')
        same_number(report[name]['support'], support, 'test class support ' + name)
        for metric in ('precision', 'recall', 'f1-score'):
            finite(report[name][metric], name + ' ' + metric, fraction=True)
        precision, recall = report[name]['precision'], report[name]['recall']
        score = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        same_number(report[name]['f1-score'], score, name + ' F1')
    for aggregate in ('macro avg', 'weighted avg'):
        same_number(report[aggregate]['support'], total, aggregate + ' support')
        for metric in ('precision', 'recall', 'f1-score'):
            expected = (sum(report[name][metric] for name in supports) / len(supports)
                        if aggregate == 'macro avg' else
                        sum(report[name][metric] * supports[name] for name in supports) / total)
            same_number(report[aggregate][metric], expected, aggregate + ' ' + metric)
    same_number(report['accuracy'], accuracy, 'report accuracy')
    same_number(report['weighted avg']['recall'], accuracy, 'report accuracy/weighted recall')
    same_number(report['macro avg']['f1-score'], macro_f1, 'report macro-F1')


def meta_model(name: str, specs: dict[str, Any], helpers: Any) -> Any:
    import torch
    from torchvision.models.regnet import BlockParams
    original = BlockParams.from_init_params

    def width_vector_on_cpu(*args: Any, **kwargs: Any) -> Any:
        # Only RegNet's tiny deterministic width vector needs tolist() on CPU.
        with torch.device('cpu'):
            return original(*args, **kwargs)

    with torch.random.fork_rng(devices=[]):
        with patch.object(BlockParams, 'from_init_params', side_effect=width_vector_on_cpu):
            with torch.device('meta'):
                model = helpers.build_model(name, 10, pretrained=False, registry=specs)
    return model.eval()


def verify_meta_state(state: dict[str, Any], model: Any) -> dict[str, Any]:
    import torch
    require(isinstance(state, dict) and bool(state), 'Missing state dictionary')
    expected = model.state_dict()
    require(set(state) == set(expected), 'State key mismatch')
    for key, tensor in state.items():
        require(isinstance(tensor, torch.Tensor) and tensor.device.type == 'meta', 'State is not meta: ' + key)
        require(tensor.shape == expected[key].shape and tensor.dtype == expected[key].dtype,
                'State shape/dtype mismatch: ' + key)
    incompatible = model.load_state_dict(state, strict=True, assign=True)
    require(not incompatible.missing_keys and not incompatible.unexpected_keys, 'Strict meta loading failed')
    require(all(p.device.type == 'meta' and p.dtype == torch.float32 for p in model.parameters()),
            'Parameters must be FP32 meta tensors')
    require(all(b.device.type == 'meta' for b in model.buffers()), 'Non-meta buffer after strict loading')
    count = sum(p.numel() for p in model.parameters())
    storage = sum(p.numel() * p.element_size() for p in model.parameters())
    return {'parameter_count': count, 'fp32_parameter_storage_bytes': storage,
            'fp32_parameter_storage_mib': storage / 1024 ** 2,
            'state_tensor_count': len(state), 'state_keys_shapes_dtypes_verified': True,
            'strict_meta_state_load': True, 'numeric_tensor_contents_verified': False}


def audit(bundle: Path, *, repo: Path = ROOT) -> dict[str, Any]:
    import torch
    import torchvision
    from energy_benchmark.models.checkpoint import inspect_split, validate_metadata

    bundle, repo = bundle.resolve(), repo.resolve()
    design = yaml.safe_load((repo / DESIGN).read_text())
    validate_design(design)
    specs = {row['model']: row for row in design['new_models']}
    plan, preparation = load_json(repo / PLAN), load_json(repo / PREPARATION)
    require(plan['config'] == design, 'Design differs from registered plan')
    source_hashes = verify_hashes(repo, plan['source_hashes'])
    prepared_hashes = verify_hashes(repo, preparation['source_hashes'])
    source_hashes.update(prepared_hashes)
    require(set(prepared_hashes) == {'notebooks/eurosat_unseen_families_colab_v1.ipynb',
            str(SUPPORT), str(DESIGN), str(PLAN), 'scripts/prepare_v4_colab_notebook.py'},
            'Preparation source set mismatch')
    require(preparation['status'] == 'prepared_not_executed' and preparation['training_or_download_executed'] is False,
            'Unknown preparation record')
    require(digest(repo / NOTEBOOK) == preparation['output_sha256'], 'Prepared notebook changed')
    notebook = load_json(repo / NOTEBOOK)
    require(notebook['metadata']['thesis_preparation']['source_hashes'] == prepared_hashes,
            'Notebook source registration mismatch')
    require(notebook['metadata']['thesis_preparation']['protocol_id'] == PROTOCOL,
            'Notebook protocol mismatch')
    protected = verify_protected_v3(repo)
    require(protected == plan['protected_v3_source_hashes'], 'Protected V3 register mismatch')
    for path in (PREPARATION, NOTEBOOK, BINDING, MANIFEST, Path('scripts/audit_v4_checkpoints.py'),
                 Path('tests/test_v4_checkpoint_audit.py'),
                 Path('src/energy_benchmark/models/checkpoint.py')):
        source_hashes[str(path)] = digest(repo / path)
    binding, manifest = load_json(repo / BINDING), load_json(repo / MANIFEST)
    require(source_hashes[str(MANIFEST)] == binding['manifest_sha256'], 'Bound manifest changed')
    split = inspect_split(bundle / 'split_seed_42.json')
    require(split['sha256'] == SPLIT_SHA256 == binding['split_sha256'] == manifest['split_sha256'],
            'Original split hash mismatch')
    require(split['seed'] == 42 and split['counts'] == {'train': 18900, 'val': 4050, 'test': 4050},
            'Split membership/count mismatch')
    classes = [name for name, index in sorted(manifest['class_to_index'].items(), key=lambda row: row[1])]
    require(split['classes'] == classes and len(classes) == 10, 'Class mapping mismatch')
    samples = sorted(manifest['samples'], key=lambda row: row['dataset_index'])
    require([row['dataset_index'] for row in samples] == list(range(27000)), 'Manifest enumeration indices mismatch')
    enumeration = [[row['relative_path'], row['class_index']] for row in samples]
    enumeration_hash = hashlib.sha256(json.dumps(enumeration, separators=(',', ':')).encode()).hexdigest()
    require(enumeration_hash == ENUMERATION_SHA256, 'Bound enumeration mismatch')
    supports = {name: sum(row['split'] == 'test' and row['class_name'] == name for row in samples) for name in classes}
    require(sum(supports.values()) == 4050, 'Bound test support mismatch')
    split.update({'enumeration_sha256': enumeration_hash, 'bound_enumeration_verified': True,
                  'index_to_file_mapping_verified': True, 'pixel_identity_verified': False,
                  'reason': 'Exact split and registered ordered enumeration match the retained bound manifest; source images were not reread.'})
    contract_doc = load_json(bundle / 'training_contract.json')
    contract = contract_doc['contract']
    contract_hash = validate_contract(contract_doc, expected_contract(specs, prepared_hashes, classes))
    support_spec = importlib.util.spec_from_file_location('v4_colab_audit_helpers', repo / SUPPORT)
    helpers = importlib.util.module_from_spec(support_spec)
    support_spec.loader.exec_module(helpers)
    require({path.name for path in bundle.iterdir() if path.is_dir()} == set(specs),
            'Bundle model directories differ from registered nine')
    with (bundle / 'results_summary.csv').open(newline='') as stream:
        summary = list(csv.DictReader(stream))
    require(len(summary) == 9 and {row['model'] for row in summary} == set(specs),
            'Missing, extra or duplicate summary models')
    sessions = {}
    for path in sorted(bundle.glob('session_*.json')):
        session = load_json(path)
        require(path.name == f"session_{session['session_id']}.json", 'Session filename identity mismatch')
        require(session['training_contract_sha256'] == contract_hash and session['model_order'] == list(specs),
                'Session contract/order mismatch')
        before = session['completed_before_session']
        require(isinstance(before, list) and before == [name for name in specs if name in before],
                'Session completed-model registration mismatch')
        validate_runtime(session['runtime_metadata'])
        require(session['session_id'] not in sessions, 'Duplicate session ID')
        sessions[session['session_id']] = session
    require(bool(sessions), 'Missing training session record')
    supplied_paths = [path for path in bundle.rglob('*') if path.is_file()]
    supplied_hashes = {str(path): digest(path) for path in sorted(supplied_paths)}
    source_hashes.update(supplied_hashes)
    records, checkpoints = [], []
    for name, spec in specs.items():
        folder, path = bundle / name, bundle / name / 'best_checkpoint.pt'
        require({item.name for item in folder.iterdir()} == helpers.ARTIFACT_NAMES | {'completed.json', 'status.json'},
                'Unexpected/missing model artifact: ' + name)
        completed = helpers.validated_completion(folder, name, contract_hash)
        require(completed is not None, 'Missing verified completion: ' + name)
        provenance = load_json(folder / 'training_provenance.json')
        require(provenance['source_hashes'] == prepared_hashes and provenance['model_specification'] == spec,
                'Training provenance source/spec mismatch: ' + name)
        require(provenance['split_sha256'] == SPLIT_SHA256 and
                provenance['dataset_enumeration_sha256'] == ENUMERATION_SHA256 and
                provenance['original_colab_pixel_identity'] == 'not_verified',
                'Training data provenance mismatch: ' + name)
        require(provenance['session_id'] in sessions, 'Missing linked training session: ' + name)
        session = sessions[provenance['session_id']]
        require(provenance['runtime_metadata'] == session['runtime_metadata'] and
                provenance['completed_before_session'] == session['completed_before_session'],
                'Training provenance/session mismatch: ' + name)
        require(name not in session['completed_before_session'], 'Model retrained after declared completion: ' + name)
        validate_runtime(provenance['runtime_metadata'])
        checkpoint = torch.load(path, weights_only=True, map_location='meta', mmap=True)
        require(isinstance(checkpoint, dict), 'Checkpoint must be a dictionary')
        validate_metadata(checkpoint)
        expected_meta = {
            'model_name': name, 'num_classes': 10, 'class_names': classes, 'image_size': 224,
            'imagenet_mean': [.485, .456, .406], 'imagenet_std': [.229, .224, .225], 'seed': 42,
            'split_file': 'split_seed_42.json', 'split_sha256': SPLIT_SHA256,
            'dataset_enumeration_sha256': ENUMERATION_SHA256, 'checkpoint_schema_version': '1.1',
            'training_protocol_id': PROTOCOL, 'training_contract_sha256': contract_hash,
            'training_config': contract, 'model_specification': spec, 'head_path': spec['head'],
            'model_builder_kwargs': spec.get('checkpoint_builder_kwargs', {}),
            'initial_weights_enum': spec['weights'], 'initial_weights': spec['weights'].split('.')[1],
            'runtime_metadata': provenance['runtime_metadata'],
            'torch_version': provenance['runtime_metadata']['torch_version'],
            'torchvision_version': provenance['runtime_metadata']['torchvision_version'],
        }
        require(all(checkpoint.get(key) == value for key, value in expected_meta.items()),
                'Checkpoint metadata/contract mismatch: ' + name)
        helpers.resolve_weights(name, specs)  # enum identity only; no state download
        model = meta_model(name, specs, helpers)
        shape = verify_meta_state(checkpoint['state_dict'], model)
        require(model.get_submodule(spec['head']).out_features == 10, 'Ten-class head mismatch')
        if name == 'googlenet':
            require(model.aux1 is None and model.aux2 is None and not model.aux_logits and
                    not model.transform_input, 'GoogLeNet output/input adapter mismatch')
        result = completed['result']
        listed = next(row for row in summary if row['model'] == name)
        require(result['prediction_role'] == listed['prediction_role'] == spec['role'] and
                result['family_group'] == listed['family_group'] == spec['family_group'], 'Result role/group mismatch')
        require(result['total_params'] == int(listed['total_params']) == shape['parameter_count'], 'Parameter count mismatch')
        for key in ('best_val_macro_f1', 'test_accuracy', 'test_macro_f1'):
            finite(checkpoint[key], key, fraction=True)
            same_number(checkpoint[key], result[key], 'checkpoint/completion ' + key)
            same_number(checkpoint[key], listed[key], 'checkpoint/summary ' + key)
        size_mib = path.stat().st_size / 1024 ** 2
        same_number(result['checkpoint_size_mb'], size_mib, 'completed checkpoint file size')
        same_number(listed['checkpoint_size_mb'], size_mib, 'summary checkpoint file size')
        with (folder / 'training_history.csv').open(newline='') as stream:
            history = validate_history(list(csv.DictReader(stream)), checkpoint['best_val_macro_f1'])
        validate_report(load_json(folder / 'classification_report.json'), supports,
                        checkpoint['test_accuracy'], checkpoint['test_macro_f1'])
        records.append({'model': name, 'prediction_role': spec['role'], 'family_group': spec['family_group'],
            'subgroup': spec['subgroup'], 'checkpoint_path': str(path), 'checkpoint_sha256': digest(path),
            'checkpoint_file_mib': size_mib, 'head_path': spec['head'],
            'model_builder_kwargs': spec.get('checkpoint_builder_kwargs', {}),
            'initial_weights_enum': spec['weights'], 'training_protocol_id': PROTOCOL,
            'training_contract_sha256': contract_hash, **shape, **history,
            'colab_test_accuracy': checkpoint['test_accuracy'], 'colab_test_macro_f1': checkpoint['test_macro_f1'],
            'best_val_macro_f1': checkpoint['best_val_macro_f1'], 'training_runtime': provenance['runtime_metadata'],
            'training_session_id': provenance['session_id'], 'local_pi_accuracy': None,
            'prospective_pi_cost_observed_by_audit': False})
        metadata = {key: checkpoint[key] for key in expected_meta if key not in ('training_config', 'model_specification')}
        metadata.update({key: checkpoint[key] for key in ('best_val_macro_f1', 'test_accuracy', 'test_macro_f1')})
        metadata['parameter_count'] = shape['parameter_count']
        checkpoints.append({'path': str(path), 'sha256': digest(path), 'strict_state_load': None,
                            'strict_meta_state_load': True, 'training_metadata': metadata})
        del model, checkpoint
    verify_hashes(repo, source_hashes)
    require(verify_protected_v3(repo) == protected, 'Protected V3 sources changed during audit')
    return {'schema_version': '1.0', 'result_type': 'v4_checkpoint_metadata_audit',
        'status': 'verified_metadata', 'bundle_root': str(bundle), 'training_contract_sha256': contract_hash,
        'split': split, 'models': records, 'checkpoints': checkpoints,
        'source_hashes': dict(sorted(source_hashes.items())), 'protected_v3_source_hashes': protected,
        'counts': {'new_models': 9, 'development': 6, 'prospective_test': 3},
        'local_runtime': {'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__)},
        'qualifications': [
            'Restricted weights_only=True, map_location=meta, mmap=True loading and strict meta state assignment; no numerical CNN execution or tensor-content/finite-value scan.',
            'All accuracy/F1 values are delivered Colab CUDA FP16-autocast task metrics, not local Pi CPU FP32 accuracy.',
            'Colab and Pi framework versions differ; static shape compatibility does not establish numerical equivalence.',
            'Parameter storage is shape-derived FP32 bytes only; checkpoint file size is artifact size. Neither is measured peak RAM or Pi batch-four feasibility.',
            'Saved split/enumeration matches the bound manifest. Colab image pixels were not hashed; original Colab byte identity and geographic independence are not established.',
            'Metadata/history consistency does not independently prove every training setting was executed. Persistent-worker restart augmentation streams need not match uninterrupted training.',
            'All nine checkpoints are retained, including AlexNet/VGG11-BN/GoogLeNet. Accuracy is not a predictor feature or checkpoint-exclusion criterion.',
            'No Pi cost labels are opened or generated by this audit. Prospective test cost/performance remains barred until the final V4 lock and sealed forecasts.',
        ]}


def report_text(result: dict[str, Any]) -> str:
    runtime = result['models'][0]['training_runtime']
    text = ('# V4 fixed checkpoint metadata audit\n\n'
        'All nine supplied checkpoints passed the registered source, exact split/enumeration, '
        'completion/artifact, role/head/weight, training-contract and history/report checks. '
        'Restricted checkpoint loading and strict state assignment used meta storage only. '
        'No numerical CNN inference, training, download, sensor access or Pi campaign occurred.\n\n'
        f"Training contract SHA-256: `{result['training_contract_sha256']}`. "
        f"Colab reports Python {runtime['python_version']}, torch {runtime['torch_version']}, "
        f"torchvision {runtime['torchvision_version']}, {runtime['gpu']}. "
        'These are supplied runtime records. Local audit versions are '
        f"torch {result['local_runtime']['torch']} / torchvision {result['local_runtime']['torchvision']}.\n\n"
        '| Model | V4 role | Colab accuracy | Colab macro-F1 | Full epochs | FP32 parameter MiB |\n'
        '|---|---|---:|---:|---:|---:|\n')
    for row in result['models']:
        text += (f"| {row['model']} | {row['prediction_role']} | {row['colab_test_accuracy']:.6f} | "
                 f"{row['colab_test_macro_f1']:.6f} | {row['full_epochs_completed']} | "
                 f"{row['fp32_parameter_storage_mib']:.2f} |\n")
    text += '\n'
    for qualification in result['qualifications']:
        text += qualification + '\n\n'
    text += ('The generated `checkpoints` entries expose `strict_meta_state_load=true` and '
             '`strict_state_load=null`; a later numerical runtime load must not inherit a claim '
             'of numerical validation from this audit. Frozen V3 and its registered sources were '
             'verified before and after the audit. Source/artifact hashes are in `audit.json`; '
             '`checkpoints.csv` is a compact copy of the imported Colab metrics and static counts.\n\n'
             'Reproduce without numerical inference:\n\n'
             '```bash\n.venv/bin/python scripts/audit_v4_checkpoints.py\n```\n')
    return text


def write_outputs(result: dict[str, Any], directory: Path) -> None:
    require(not directory.resolve().is_relative_to(Path(result['bundle_root']).resolve()),
            'Audit outputs must not modify the supplied bundle')
    fields = ['model', 'prediction_role', 'family_group', 'checkpoint_sha256', 'parameter_count',
              'fp32_parameter_storage_mib', 'checkpoint_file_mib', 'colab_test_accuracy',
              'colab_test_macro_f1', 'best_val_macro_f1', 'head_epochs_completed',
              'full_epochs_completed', 'initial_weights_enum', 'strict_meta_state_load',
              'numeric_tensor_contents_verified', 'local_pi_accuracy']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: row[key] for key in fields} for row in result['models'])
    outputs = {'audit.json': json.dumps(result, indent=2, allow_nan=False) + '\n',
               'checkpoints.csv': stream.getvalue(), 'REPORT.md': report_text(result)}
    # Check every existing output before writing any new one.
    for name, text in outputs.items():
        path = directory / name
        if path.exists():
            require(path.read_bytes() == text.encode(), 'Previous audit differs; use a new output/version')
    directory.mkdir(parents=True, exist_ok=True)
    for name, text in outputs.items():
        path = directory / name
        if not path.exists():
            with path.open('x', newline='') as handle:
                handle.write(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / BUNDLE)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    args = parser.parse_args()
    result = audit(args.root)
    write_outputs(result, args.output)
    print(json.dumps({'status': result['status'], 'models': len(result['models']),
                      'audit': str((args.output / 'audit.json').resolve())}, indent=2))


if __name__ == '__main__':
    main()
