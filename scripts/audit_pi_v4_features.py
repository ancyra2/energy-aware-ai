"""Audit all twenty registered V4 architectures using guarded meta-only graphs.

No numerical CNN inference, telemetry, cost-label parsing, target fitting or
checkpoint changes. Full graphs are separate ignored artifacts; compact static
features are derived with the registered rule and preserved as new or identical.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib
import importlib.util
import inspect
import io
import json
import math
from pathlib import Path
from typing import Any, Callable

import yaml

from audit_pi_operation_scope import inspect_graph
from audit_v4_checkpoints import meta_model, verify_meta_state
from extract_pi_static_features import validate_state
from prepare_pi_v4_design import digest, require, validate_design, verify_protected_v3

ROOT = Path(__file__).resolve().parents[1]
DESIGN = Path('configs/pi_prediction_v4_design.yaml')
PLAN = Path('docs/analysis/pi5-v4-design-20261013/plan.json')
SPEC = Path('docs/PI5_V4_STATIC_FEATURE_AUDIT.md')
ORIGINAL_AUDIT = Path('docs/analysis/colab-checkpoints-20260921.json')
ADDITIONAL_AUDIT = Path('docs/analysis/pi5-unseen-checkpoints-20261012/audit.json')
NEW_AUDIT = Path('docs/analysis/pi5-v4-checkpoints-20261013/audit.json')
ORIGINAL_FEATURES = Path('docs/analysis/pi5-static-features-20261006/features.json')
ADDITIONAL_FEATURES = Path('docs/analysis/pi5-unseen-predictions-20261012/predictions.json')
OPERATION_PROVENANCE = Path('docs/analysis/pi5-operation-scope-20261012/provenance.json')
OPERATION_SUMMARY = Path('docs/analysis/pi5-operation-scope-20261012/summary.json')
OUTPUT = Path('docs/analysis/pi5-v4-static-features-20261013')
ARTIFACTS = Path('artifacts/analysis/pi5-v4-static-features-v1')
CORE_MODULE = 'energy_benchmark.models.static_v4'
HOOK_MAPS = ('_forward_hooks', '_forward_pre_hooks', '_backward_hooks', '_backward_pre_hooks',
             '_forward_hooks_with_kwargs', '_forward_hooks_always_called', '_forward_pre_hooks_with_kwargs')


def read_json(path: Path) -> Any:
    def reject(token: str) -> None:
        raise ValueError(f'Nonfinite JSON {token}: {path}')
    return json.loads(path.read_text(), parse_constant=reject)


def verify_sources(hashes: dict[str, str], repo: Path, library_roots: tuple[Path, ...] = ()) -> None:
    require(isinstance(hashes, dict) and bool(hashes), 'Missing source hashes')
    roots = (repo.resolve(), *(path.resolve() for path in library_roots))
    for name, expected in hashes.items():
        path = (repo / name).resolve(strict=True)
        require(any(path.is_relative_to(root) for root in roots), 'Source outside allowed roots: ' + name)
        require(digest(path) == expected, 'Pinned source changed: ' + name)


def guarded_graph(model: Any, inspector: Callable = inspect_graph) -> dict:
    """Use the established dispatcher guard; restore hook maps on every outcome."""
    snapshots = [(module, {name: getattr(module, name).copy() for name in HOOK_MAPS
                           if hasattr(module, name)}) for module in model.modules()]
    try:
        result = inspector(model)
    finally:
        changed = False
        for module, maps in snapshots:
            for name, original in maps.items():
                current = getattr(module, name)
                changed |= current != original
                current.clear()
                current.update(original)
        require(not changed, 'Graph inspector altered module hooks; restored and rejected')
    return result


def historical_reconciliation(summary: dict, graph: dict, parameters: int,
                              reference: dict, historical_graph: dict, historical_summary: dict) -> dict:
    total = reference['conv_linear_macs_per_image']
    io_elements = sum(math.prod(layer['input_shape']) + math.prod(layer['output_shape'])
                      for layer in reference['layers'])
    require(summary['conv_linear_macs_per_image'] == total, 'Historical total MAC mismatch')
    require(summary['activation_io_elements_per_image'] == io_elements, 'Historical Conv2d/Linear IO mismatch')
    require(parameters == reference['parameter_count'], 'Historical parameter count mismatch')
    require(summary['conv_macs'] == reference['conv_macs'], 'Historical Conv-only MAC mismatch')
    require(math.isclose(summary['depthwise_conv_mac_fraction'], reference['depthwise_conv_mac_fraction'],
                         rel_tol=0, abs_tol=1e-15), 'Historical Conv-only depthwise fraction mismatch')
    if 'activation_io_elements_per_image' in reference:
        require(reference['activation_io_elements_per_image'] == io_elements, 'Historical saved IO/layer mismatch')
    for key in ('conv_linear_macs_per_image', 'activation_io_elements_per_image', 'graph_call_count', 'category_counts'):
        require(graph[key] == historical_graph[key] == historical_summary[key], 'Historical graph summary mismatch: ' + key)
    require(graph['nodes'] == historical_graph['nodes'] and graph['outputs'] == historical_graph['outputs'],
            'Historical operation nodes/output metadata changed')
    return {'status': 'verified', 'parameter_count_equal': True, 'total_macs_equal': True,
            'conv_linear_io_equal': True, 'conv_only_denominator_and_fraction_equal': True,
            'operation_graph_and_summary_equal': True,
            'historical_conv_only_depthwise_fraction': reference['depthwise_conv_mac_fraction'],
            'v4_total_denominator_depthwise_fraction': summary['depthwise_mac_fraction']}


def ranges_and_extrapolation(records: list[dict], feature_rows: list[dict], feature_names: tuple[str, ...]) -> dict:
    development = [row for row in records if row['prediction_role'] == 'development']
    require(len(development) == 17, 'Expected seventeen development architecture records')
    if not all(row['status'] == 'verified' for row in development):
        return {'status': 'blocked', 'reason': 'All seventeen declared development graphs are required; no partial ranges.'}
    raw_names = ('parameter_count', 'conv_linear_macs_per_image', 'activation_io_elements_per_image',
                 'depthwise_mac_fraction', 'other_grouped_mac_fraction', 'other_tensor_visits')
    raw = {name: [min(row[name] for row in development), max(row[name] for row in development)] for name in raw_names}
    dev_rows = [row for row in feature_rows if row['prediction_role'] == 'development']
    require(len(dev_rows) == 51 and all(row['status'] == 'verified' for row in dev_rows), 'Development row coverage mismatch')
    features = {name: [min(row[name] for row in dev_rows), max(row[name] for row in dev_rows)] for name in feature_names}
    warnings = []
    for row in records:
        if row['prediction_role'] != 'prospective_test' or row['status'] != 'verified':
            continue
        outside = {name: {'value': row[name], 'development_range': bounds}
                   for name, bounds in raw.items() if not bounds[0] <= row[name] <= bounds[1]}
        warnings.append({'model': row['model'], 'outside_development_raw_range': outside})
    return {'status': 'verified', 'development_architecture_count': 17, 'development_condition_count': 51,
            'raw_ranges': raw, 'feature_ranges': features, 'prospective_raw_range_warnings': warnings,
            'constant_feature_columns': [name for name, bounds in features.items() if bounds[0] == bounds[1]],
            'note': 'Development-only ranges; no scaler, fit or outcome selection. Parameters are diagnostic, not predictor features.'}


def batch_rows(base: dict, core: Any) -> list[dict]:
    rows = []
    for batch in (1, 2, 4):
        row = {'condition_id': f"{base['model']}:batch={batch}", 'model': base['model'],
               'prediction_role': base['prediction_role'], 'family_group': base['family_group'],
               'batch_size': batch, 'checkpoint_sha256': base['checkpoint_sha256'],
               'status': base['status'], 'reason': base['reason'], 'rule_version': core.RULE_VERSION}
        row.update(core.feature_row(base, batch) if base['status'] == 'verified' else
                   {key: None for key in core.FEATURE_NAMES})
        rows.append(row)
    return rows


def reference_rows(design: dict, original: dict, additional: dict, new: dict, repo: Path) -> list[dict]:
    originals = {row['training_metadata']['model_name']: row for row in original['checkpoints']}
    additional_rows = {row['model']: row for row in additional['models']}
    new_rows = {row['model']: row for row in new['models']}
    require(len(originals) == 8 and len(additional_rows) == 3 and len(new_rows) == 9,
            'Expected original eight/additional three/new nine checkpoint references')
    expected_classes = new['split']['classes']
    require(original['split']['sha256'] == new['split']['sha256'], 'Checkpoint reference splits differ')
    rows = []
    for entry in design['existing_models'] + design['new_models']:
        name = entry['model']
        if name in originals:
            reference = originals[name]
            path, checksum, parameters = reference['path'], reference['sha256'], reference['training_metadata']['parameter_count']
            pool, metadata = 'original_eight', reference['training_metadata']
            require(reference['strict_state_load'] is True, 'Original checkpoint reference incomplete')
        elif name in additional_rows:
            reference = additional_rows[name]
            path, checksum, parameters = reference['checkpoint_path'], reference['checkpoint_sha256'], reference['parameter_count']
            pool, metadata = 'previous_three', None
            require(reference['state_keys_shapes_dtypes_verified'] is True, 'Additional checkpoint reference incomplete')
        else:
            require(name in new_rows, 'Missing registered checkpoint: ' + name)
            reference = new_rows[name]
            path, checksum, parameters = reference['checkpoint_path'], reference['checkpoint_sha256'], reference['parameter_count']
            pool, metadata = 'new_nine', None
            require(reference['strict_meta_state_load'] is True, 'New checkpoint reference incomplete')
        path = (repo / path).resolve(strict=True)
        expected_root = {'original_eight': 'eurosat_thesis_models', 'previous_three': 'eurosat_thesis_unseen_models',
                         'new_nine': 'eurosat_thesis_v4_models'}[pool]
        require(path == (repo / 'artifacts' / expected_root / name / 'best_checkpoint.pt').resolve(),
                'Unexpected fixed checkpoint path: ' + name)
        require(digest(path) == checksum, 'Checkpoint hash mismatch: ' + name)
        if metadata is not None:
            require(metadata['class_names'] == expected_classes, 'Original checkpoint class order differs')
        rows.append({**entry, 'prediction_role': entry.get('role', 'development'), 'pool': pool,
                     'checkpoint_path': str(path), 'checkpoint_sha256': checksum, 'parameter_count': parameters,
                     'reference_metadata': metadata})
    require(len(rows) == 20 and len({row['model'] for row in rows}) == 20, 'Registered twenty-model coverage differs')
    return rows


def audit(repo: Path = ROOT) -> tuple[dict, dict]:
    import torch
    import torchvision
    import torch.nn.functional
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp
    from energy_benchmark.models.checkpoint import checkpoint_builder_kwargs, validate_metadata

    repo = repo.resolve()
    core = importlib.import_module(CORE_MODULE)
    library_roots = (Path(torch.__file__).resolve().parent, Path(torchvision.__file__).resolve().parent)
    design, plan = yaml.safe_load((repo / DESIGN).read_text()), read_json(repo / PLAN)
    validate_design(design)
    require(plan['config'] == design, 'Design differs from registered plan')
    verify_sources(plan['source_hashes'], repo, library_roots)
    protected = verify_protected_v3(repo)
    require(protected == plan['protected_v3_source_hashes'], 'Protected V3 registration differs')
    original, additional, new = (read_json(repo / path) for path in (ORIGINAL_AUDIT, ADDITIONAL_AUDIT, NEW_AUDIT))
    require(original['status'] == 'weights_validated_mapping_pending' and
            additional['status'] == new['status'] == 'verified_metadata', 'Checkpoint audit status differs')
    for document in (additional, new):
        verify_sources(document['source_hashes'], repo, library_roots)
    original_features, additional_features = (read_json(repo / path) for path in (ORIGINAL_FEATURES, ADDITIONAL_FEATURES))
    historical = {row['model']: row for document in (original_features, additional_features) for row in document['models']}
    require(len(historical) == 11, 'Expected all eleven retained historical static feature records')
    operation_provenance = read_json(repo / OPERATION_PROVENANCE)
    operation_path = (repo / operation_provenance['audit_file']).resolve(strict=True)
    require(operation_path.is_relative_to(repo) and digest(operation_path) == operation_provenance['audit_sha256'],
            'Historical operation graph hash mismatch')
    verify_sources(operation_provenance['source_hashes'], repo, library_roots)
    operation_audit, operation_summary = read_json(operation_path), read_json(repo / OPERATION_SUMMARY)
    require(digest(repo / OPERATION_SUMMARY) == operation_provenance['output_hashes']['summary.json'],
            'Historical operation summary changed')
    old_graphs = {row['model']: row for row in operation_audit['models']}
    old_summaries = {row['model']: row for row in operation_summary['models']}
    require(set(old_graphs) == set(old_summaries) == set(historical) and operation_audit['all_graphs_verified']
            and operation_audit['all_operations_classified'], 'Historical operation coverage differs')
    refs = reference_rows(design, original, additional, new, repo)
    sources = {**plan['source_hashes'], **additional['source_hashes'], **new['source_hashes'],
               **operation_provenance['source_hashes']}
    for path in (DESIGN, PLAN, SPEC, ORIGINAL_AUDIT, ADDITIONAL_AUDIT, NEW_AUDIT, ORIGINAL_FEATURES,
                 ADDITIONAL_FEATURES, OPERATION_PROVENANCE, OPERATION_SUMMARY,
                 Path('scripts/audit_pi_operation_scope.py'), Path('scripts/extract_pi_static_features.py'),
                 Path('scripts/audit_v4_checkpoints.py'), Path('scripts/audit_pi_v4_features.py'),
                 Path('tests/test_pi_v4_feature_audit.py')):
        sources[str(path)] = digest(repo / path)
    sources[str(operation_path)] = digest(operation_path)
    sources[str(Path(core.__file__).resolve())] = digest(Path(core.__file__).resolve())
    for source in (torch, torchvision, torch.nn.functional, symbolic_trace, ShapeProp):
        path = Path(inspect.getfile(source)).resolve()
        sources[str(path)] = digest(path)
    helper_path = repo / 'notebooks/v4_colab_support.py'
    helper_spec = importlib.util.spec_from_file_location('v4_static_colab_helpers', helper_path)
    helpers = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(helpers)
    specs = {row['model']: row for row in design['new_models']}

    class Constructors:
        @staticmethod
        def build_model(name: str, classes: int, *, pretrained: bool, registry: dict) -> Any:
            require(pretrained is False, 'No pretrained constructor is permitted')
            if name in specs:
                return helpers.build_model(name, classes, pretrained=False, registry=specs)
            return torchvision.models.get_model(name, weights=None, num_classes=classes,
                                                **checkpoint_builder_kwargs(name))

    records, rows, detailed = [], [], []
    for reference in refs:
        name, path = reference['model'], Path(reference['checkpoint_path'])
        print(f'Static V4 audit {name}: guarded meta graph only', flush=True)
        sources[str(path)] = reference['checkpoint_sha256']
        split_file = path.parent.parent / 'split_seed_42.json'
        require(digest(split_file) == new['split']['sha256'], 'Exact checkpoint split file differs')
        sources[str(split_file)] = digest(split_file)
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path, weights_only=True, map_location='meta', mmap=True)
        validate_metadata(checkpoint)
        require(checkpoint['model_name'] == name and checkpoint['class_names'] == new['split']['classes'] and
                checkpoint['num_classes'] == 10 and checkpoint['image_size'] == 224 and checkpoint['seed'] == 42 and
                checkpoint['split_file'] == 'split_seed_42.json' and checkpoint['imagenet_mean'] == [.485, .456, .406]
                and checkpoint['imagenet_std'] == [.229, .224, .225], 'Fixed checkpoint/task metadata differs')
        if reference['pool'] != 'original_eight':
            require(checkpoint['split_sha256'] == new['split']['sha256'] and
                    checkpoint['dataset_enumeration_sha256'] == new['split']['enumeration_sha256'],
                    'Checkpoint saved split/enumeration identity differs')
        if reference['reference_metadata'] is not None:
            for key, value in reference['reference_metadata'].items():
                if key == 'parameter_count':
                    continue
                actual = str(checkpoint[key]) if key in ('torch_version', 'torchvision_version') else checkpoint[key]
                require(actual == value, 'Original checkpoint metadata changed: ' + key)
        model = meta_model(name, specs, Constructors)
        validate_state(model, checkpoint['state_dict'])
        state_audit = verify_meta_state(checkpoint['state_dict'], model)
        require(state_audit['parameter_count'] == reference['parameter_count'], 'Checkpoint parameter count differs')
        for module in model.modules():
            source = Path(inspect.getfile(type(module))).resolve()
            sources[str(source)] = digest(source)
        base = {key: value for key, value in reference.items() if key not in ('reference_metadata', 'role')}
        base.update(rule_version=core.RULE_VERSION, **state_audit)
        graph = None
        try:
            graph = guarded_graph(model)
            require([output['shape'] for output in graph['outputs']] == [[1, 10]], 'Expected one ten-class output tensor')
            summary = core.summarize_graph(graph)
            if name in historical:
                require(reference['checkpoint_sha256'] == historical[name]['checkpoint_sha256'], 'Historical checkpoint differs')
                reconciliation = historical_reconciliation(summary, graph, state_audit['parameter_count'],
                                      historical[name], old_graphs[name], old_summaries[name])
            else:
                reconciliation = {'status': 'not_applicable_new_architecture'}
            base.update({key: value for key, value in summary.items() if key not in ('node_details',)})
            base.update(status='verified', reason=None, category_counts=graph['category_counts'],
                        historical_reconciliation=reconciliation)
            detailed.append({'model': name, 'status': 'verified', 'graph': graph, 'summary': summary})
        except (ValueError, RuntimeError, TypeError, NotImplementedError) as error:
            base.update(status='blocked', reason=f'{type(error).__name__}: {error}',
                        historical_reconciliation={'status': 'blocked'}, graph_call_count=graph['graph_call_count'] if graph else None,
                        category_counts=graph['category_counts'] if graph else None)
            detailed.append({'model': name, 'status': 'blocked', 'reason': base['reason'], 'graph': graph})
        records.append(base)
        rows.extend(batch_rows(base, core))
        del model, checkpoint
        gc.collect()
    require(len(records) == 20 and len(rows) == 60, 'Declared architecture/batch rows were dropped')
    ready = all(row['status'] == 'verified' for row in records)
    ranges = ranges_and_extrapolation(records, rows, tuple(core.FEATURE_NAMES))
    verify_sources(sources, repo, library_roots)
    require(verify_protected_v3(repo) == protected, 'Protected V3 source changed during extraction')
    result = {'schema_version': '1.0', 'result_type': 'pi_v4_static_feature_audit',
        'status': 'verified' if ready else 'blocked', 'feature_readiness': 'complete' if ready else 'blocked',
        'rule_version': core.RULE_VERSION, 'feature_names': list(core.FEATURE_NAMES),
        'execution_device': 'meta', 'numeric_cnn_inference_performed': False,
        'cost_labels_used': False, 'fitting_performed': False, 'input_shape': [1, 3, 224, 224],
        'torch_version': str(torch.__version__), 'torchvision_version': str(torchvision.__version__),
        'counts': {'architectures': 20, 'development_architectures': 17, 'prospective_architectures': 3,
                   'condition_rows': 60, 'development_rows': 51, 'prospective_rows': 9,
                   'verified_architectures': sum(row['status'] == 'verified' for row in records)},
        'models': records, 'features': rows, 'development_ranges': ranges,
        'source_hashes': dict(sorted(sources.items())), 'protected_v3_source_hashes': protected,
        'source_directories': [str(repo / 'artifacts/eurosat_thesis_models'),
             str(repo / 'artifacts/eurosat_thesis_unseen_models'), str(repo / 'artifacts/eurosat_thesis_v4_models')],
        'qualifications': [
            'One MAC means one multiply-accumulate. Only invoked Conv2d/Linear calls enter total MACs and their activation IO.',
            'Historical depthwise fractions use Conv2d-only MACs. V4 depthwise/other-grouped fractions use total Conv2d plus Linear MACs; both denominators are retained and reconciled.',
            'Other tensor visits are logical dependency/output element counts, not physical memory traffic, storage, actual kernels, power, latency or layer energy.',
            'Nonconstant tensor dependencies are deduplicated within each call and reused calls count again. Derived get_attr-only tensor lineage is excluded from inputs; all eligible outputs remain counted.',
            'Layout/shape/index calls, eval identities and Conv2d/Linear calls are excluded from other visits. Unknown tensor-producing calls block readiness; missing values remain unavailable.',
            'Counts come from batch-one meta graphs and are per-image architecture descriptors. Batch rows change only registered categorical batch inputs and ln_batch; base counts are not multiplied by batch.',
            'Development-only ranges describe static coverage, not fitted scales, predictive accuracy or test outcomes. Parameters are diagnostic context only.',
            'All twenty checkpoints are retained. Meta compatibility and parameter bytes do not establish numerical equivalence, peak RAM or Pi batch-four feasibility.',
            'No numerical CNN workload, new accuracy run, device setting, cost target, estimator, fit, feature search or architecture exclusion occurred.',
            'Prospective test cost/performance stays prohibited until final V4 lock and sealed forecasts; bridge/development acquisition requires separate registration.',
        ]}
    graphs = {'schema_version': '1.0', 'result_type': 'pi_v4_static_graph_artifact',
              'rule_version': core.RULE_VERSION, 'execution_device': 'meta', 'models': detailed}
    return result, graphs


def csv_text(rows: list[dict], fields: list[str]) -> str:
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows({key: row.get(key) for key in fields} for row in rows)
    return stream.getvalue()


def report_text(result: dict) -> str:
    text = ('# V4 static checkpoint feature audit\n\n'
        f"Status: **{result['status']}**; {result['counts']['verified_architectures']}/20 architectures verified. "
        'The fixed register contains seventeen development and three prospective-test architectures, with sixty batch rows. '
        f"The exact rule is `{result['rule_version']}`. All graph work used meta tensors; no numerical CNN or cost collection occurred.\n\n"
        '| Model | Role | Status | Conv/Linear MACs/image | Conv/Linear IO elements | DW fraction (total) | Other grouped fraction (total) | Other tensor visits |\n'
        '|---|---|---|---:|---:|---:|---:|---:|\n')
    for row in result['models']:
        if row['status'] == 'verified':
            values = [str(row['conv_linear_macs_per_image']), str(row['activation_io_elements_per_image']),
                      f"{row['depthwise_mac_fraction']:.6f}", f"{row['other_grouped_mac_fraction']:.6f}", str(row['other_tensor_visits'])]
        else:
            values = ['unavailable'] * 5
        text += f"| {row['model']} | {row['prediction_role']} | {row['status']} | " + ' | '.join(values) + ' |\n'
    text += '\n'
    for row in result['models']:
        if row['status'] != 'verified':
            text += f"Blocked `{row['model']}`: {row['reason']}\n\n"
    if result['development_ranges']['status'] == 'verified':
        text += 'Development-only static range warnings:\n\n'
        for row in result['development_ranges']['prospective_raw_range_warnings']:
            names = ', '.join(row['outside_development_raw_range']) or 'none for the recorded raw descriptors'
            text += f"- `{row['model']}`: {names}.\n"
        text += '\nThese warnings do not adjust descriptors, scales, model roles or prospective selection.\n\n'
    for qualification in result['qualifications']:
        text += qualification + '\n\n'
    text += ('Old eleven parameter counts, total MACs, Conv/Linear IO, historical Conv-only fractions and full operation graph/summary '
             'records are checked against retained references. Numeric tensor contents remain unscanned. Full node/dependency evidence '
             'is stored in the ignored graph artifact whose path/hash is registered in `audit.json`. All source and protected V3 hashes '
             'are verified before and after extraction.\n\nReproduce this meta-only audit:\n\n'
             '```bash\n.venv/bin/python scripts/audit_pi_v4_features.py\n```\n')
    return text


def write_outputs(result: dict, graphs: dict, output: Path, artifact_directory: Path, repo: Path = ROOT) -> None:
    output, artifact_directory = output.resolve(), artifact_directory.resolve()
    inputs = {(repo / path).resolve() for path in result['source_hashes']}
    for directory in (output, artifact_directory):
        require(not any(directory.is_relative_to(Path(path).resolve()) for path in result['source_directories']),
                'Outputs may not modify supplied checkpoint bundles')
        require(not any((directory / name).resolve() in inputs for name in
                        ('graphs.json', 'audit.json', 'base_features.csv', 'features.csv', 'categories.csv', 'REPORT.md')),
                'Output would overwrite a known input')
    graph_text = json.dumps(graphs, indent=2, allow_nan=False) + '\n'
    graph_path = artifact_directory / 'graphs.json'
    result = {**result, 'graph_artifact': {'path': str(graph_path), 'sha256': hashlib.sha256(graph_text.encode()).hexdigest()}}
    bases = ['model', 'prediction_role', 'family_group', 'subgroup', 'status', 'reason', 'rule_version',
             'checkpoint_sha256', 'parameter_count', 'conv_linear_macs_per_image', 'activation_io_elements_per_image',
             'conv_macs', 'linear_macs', 'depthwise_conv_macs', 'other_grouped_conv_macs', 'depthwise_conv_mac_fraction',
             'depthwise_mac_fraction', 'other_grouped_mac_fraction', 'other_tensor_visits', 'graph_call_count']
    row_fields = ['condition_id', 'model', 'prediction_role', 'family_group', 'batch_size', 'checkpoint_sha256',
                  'status', 'reason', 'rule_version', *result['feature_names']]
    category_counts = ['calls', 'input_elements', 'output_elements', 'other_tensor_visits',
                       'conv_linear_macs', 'conv_linear_activation_io_elements']
    categories = []
    for row in result['models']:
        if row['status'] == 'verified':
            groups = row['categories']
        else:
            groups = {name: {'calls': calls} for name, calls in (row['category_counts'] or {}).items()}
            if not groups:
                groups = {'unavailable': {}}
        for name, counts in groups.items():
            categories.append({'model': row['model'], 'prediction_role': row['prediction_role'],
                               'status': row['status'], 'reason': row['reason'], 'category': name, **counts})
    category_fields = ['model', 'prediction_role', 'status', 'reason', 'category', *category_counts]
    compact = {'base_features.csv': csv_text(result['models'], bases),
               'features.csv': csv_text(result['features'], row_fields),
               'categories.csv': csv_text(categories, category_fields), 'REPORT.md': report_text(result)}
    result['output_hashes'] = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in compact.items()}
    documents = {graph_path: graph_text, output / 'audit.json': json.dumps(result, indent=2, allow_nan=False) + '\n',
                 **{output / name: text for name, text in compact.items()}}
    for path, text in documents.items():
        if path.exists():
            require(path.read_bytes() == text.encode(), 'Existing feature audit differs; use a new output/version')
    for path, text in documents.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('x', newline='') as handle:
                handle.write(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / OUTPUT)
    parser.add_argument('--artifacts', type=Path, default=ROOT / ARTIFACTS)
    args = parser.parse_args()
    result, graphs = audit()
    write_outputs(result, graphs, args.output, args.artifacts)
    print(json.dumps({'status': result['status'], 'verified_architectures': result['counts']['verified_architectures'],
                      'audit': str((args.output / 'audit.json').resolve())}, indent=2))
    if result['status'] != 'verified':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
