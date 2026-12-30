"""Audit fixed CNN operation graphs on meta tensors, without numeric inference."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import inspect
import json
import math
from pathlib import Path
from typing import Any

from extract_pi_static_features import digest, validate_state
from prepare_pi_prediction import FAMILIES, require
from run_unseen_pi_validation import verify_predictor

ORIGINAL = Path('docs/analysis/pi5-static-features-20261006/features.json')
ADDITIONAL = Path('docs/analysis/pi5-unseen-predictions-20261012/predictions.json')
SPEC = Path('docs/PI5_OPERATION_SCOPE_AUDIT.md')
NEW_NAMES = {'densenet121', 'regnet_y_400mf', 'squeezenet1_1'}


def conv_category(in_channels: int, out_channels: int, groups: int,
                  kernel: tuple[int, int]) -> str:
    if groups == in_channels and out_channels % in_channels == 0:
        return 'conv_depthwise'
    if groups > 1:
        return 'conv_grouped'
    return 'conv_pointwise' if tuple(kernel) == (1, 1) else 'conv_spatial'


def tensor_metadata(value: Any) -> list[dict]:
    """Flatten FX tensor metadata while retaining layout and dtype."""
    if hasattr(value, 'shape') and hasattr(value, 'dtype'):
        return [{'shape': list(value.shape), 'dtype': str(value.dtype),
                 'stride': list(value.stride), 'elements': math.prod(value.shape)}]
    if isinstance(value, (tuple, list)):
        return [entry for item in value for entry in tensor_metadata(item)]
    if isinstance(value, dict):
        return [entry for item in value.values() for entry in tensor_metadata(item)]
    return []


def literal(value: Any) -> Any:
    """JSON-safe call arguments, with explicit graph references."""
    import torch.fx
    if isinstance(value, torch.fx.Node):
        return {'node': value.name}
    if isinstance(value, (tuple, list)):
        return [literal(x) for x in value]
    if isinstance(value, dict):
        return {str(k): literal(v) for k, v in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def category(node: Any, module: Any | None) -> str:
    import torch.nn as nn
    if isinstance(module, nn.Conv2d):
        return conv_category(module.in_channels, module.out_channels,
                             module.groups, module.kernel_size)
    if isinstance(module, nn.Linear):
        return 'linear'
    if isinstance(module, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
        return 'normalization'
    if isinstance(module, (nn.AdaptiveAvgPool2d, nn.AvgPool2d, nn.MaxPool2d)):
        return 'pooling'
    if isinstance(module, (nn.ReLU, nn.ReLU6, nn.SiLU, nn.GELU,
                           nn.Hardswish, nn.Hardsigmoid, nn.Sigmoid)):
        return 'activation'
    if isinstance(module, (nn.Dropout, nn.Identity)):
        return 'eval_identity'
    if isinstance(module, nn.Flatten):
        return 'layout'
    name = getattr(node.target, '__name__', str(node.target))
    if name in {'add', 'add_', 'iadd'}:
        return 'addition'
    if name in {'mul', 'mul_', 'imul'}:
        return 'multiplication'
    if name in {'cat', 'concat'}:
        return 'concatenation'
    if name in {'relu', 'relu_', 'gelu', 'silu', 'sigmoid', 'hardswish', 'hardsigmoid'}:
        return 'activation'
    if name in {'layer_norm', 'batch_norm', 'group_norm'}:
        return 'normalization'
    if name in {'adaptive_avg_pool2d', 'avg_pool2d', 'max_pool2d'}:
        return 'pooling'
    if name in {'mean', 'sum'}:
        return 'reduction'
    if name == 'floordiv' and not tensor_metadata(node.meta.get('tensor_meta')):
        return 'shape_arithmetic'
    if name in {'flatten', 'reshape', 'view', 'permute', 'transpose', 'contiguous', 'chunk'}:
        return 'layout'
    if name in {'getattr', 'getitem', 'size', 'dim'}:
        return 'shape_or_index'
    if name == 'stochastic_depth' and literal(node.args[-1]) is False:
        return 'eval_identity'
    return 'unclassified'


def module_config(module: Any | None) -> dict:
    fields = ('in_channels', 'out_channels', 'groups', 'kernel_size', 'stride',
              'padding', 'dilation', 'padding_mode', 'in_features', 'out_features',
              'normalized_shape', 'eps', 'num_features', 'output_size', 'ceil_mode',
              'count_include_pad', 'inplace', 'approximate', 'p')
    result = {key: literal(getattr(module, key)) for key in fields if hasattr(module, key)}
    if hasattr(module, 'bias'):
        result['bias'] = module.bias is not None
    return result


def inspect_graph(model: Any, shape: tuple[int, ...] = (1, 3, 224, 224)) -> dict:
    import torch
    from torch.fx import symbolic_trace
    from torch.fx.passes.shape_prop import ShapeProp
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_flatten

    require(len(shape) == 4 and shape[0] == 1 and all(x > 0 for x in shape),
            'Expected a positive batch-one NCHW shape')
    require(all(t.device.type == 'meta' for t in (*model.parameters(), *model.buffers())),
            'Model must be entirely on meta')

    class MetaOnly(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            tensors, _ = tree_flatten((args, kwargs))
            require(all(not isinstance(x, torch.Tensor) or x.device.type == 'meta'
                        for x in tensors), 'Non-meta tensor input rejected')
            if kwargs.get('device') is not None:
                require(torch.device(kwargs['device']).type == 'meta',
                        'Non-meta tensor allocation rejected')
            output = func(*args, **kwargs)
            tensors, _ = tree_flatten(output)
            require(all(not isinstance(x, torch.Tensor) or x.device.type == 'meta'
                        for x in tensors), 'Non-meta output rejected')
            return output

    with torch.device('meta'), MetaOnly(), torch.inference_mode():
        graph = symbolic_trace(model.eval())
        ShapeProp(graph).propagate(torch.empty(shape, device='meta', dtype=torch.float32))
    records = []
    for node in graph.graph.nodes:
        if node.op not in {'call_module', 'call_function', 'call_method'}:
            continue
        module = graph.get_submodule(node.target) if node.op == 'call_module' else None
        inputs = [{'node': arg.name, 'tensors': tensor_metadata(arg.meta.get('tensor_meta')),
                   'parameter_or_constant': arg.op == 'get_attr'} for arg in node.all_input_nodes]
        outputs = tensor_metadata(node.meta.get('tensor_meta'))
        group = category(node, module)
        record = {'node': node.name, 'graph_kind': node.op,
                  'target': str(node.target) if module is not None or node.op == 'call_method'
                  else f"{getattr(node.target, '__module__', '')}.{getattr(node.target, '__name__', str(node.target))}",
                  'module_type': type(module).__name__ if module is not None else None,
                  'category': group, 'inputs': inputs, 'outputs': outputs,
                  'args': literal(node.args), 'kwargs': literal(node.kwargs),
                  'module_config': module_config(module), 'conv_linear_macs': 0,
                  'conv_linear_activation_io_elements': 0}
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            require(len(outputs) == 1 and len(inputs) == 1, 'Unexpected counted module graph')
            factor = module.in_features if isinstance(module, torch.nn.Linear) else (
                module.in_channels // module.groups * math.prod(module.kernel_size))
            record['conv_linear_macs'] = outputs[0]['elements'] * factor
            record['conv_linear_activation_io_elements'] = (
                outputs[0]['elements'] + inputs[0]['tensors'][0]['elements'])
        records.append(record)
    output_node = next(n for n in graph.graph.nodes if n.op == 'output')
    return {'nodes': records, 'category_counts': dict(sorted(Counter(r['category'] for r in records).items())),
            'graph_call_count': len(records),
            'conv_linear_macs_per_image': sum(r['conv_linear_macs'] for r in records),
            'activation_io_elements_per_image': sum(r['conv_linear_activation_io_elements'] for r in records),
            'outputs': tensor_metadata(output_node.meta.get('tensor_meta'))}


def reconcile(result: dict, reference: dict) -> None:
    require(result['conv_linear_macs_per_image'] == reference['conv_linear_macs_per_image'],
            'MAC mismatch against historical descriptors')
    elements = sum(math.prod(r['input_shape']) + math.prod(r['output_shape'])
                   for r in reference['layers'])
    require(result['activation_io_elements_per_image'] == elements,
            'Activation IO mismatch against historical descriptors')
    require([r['shape'] for r in result['outputs']] == [[1, 10]], 'Classifier output mismatch')


def workload_signature(node: dict) -> str:
    """Static shape/config identity; never a claim of equal runtime or kernels."""
    positions = {entry['node']: i for i, entry in enumerate(node['inputs'])}

    def references(value: Any) -> Any:
        if isinstance(value, dict):
            if set(value) == {'node'}:
                return {'input_index': positions[value['node']]}
            return {k: references(v) for k, v in value.items()}
        if isinstance(value, list):
            return [references(v) for v in value]
        return value

    return json.dumps({'category': node['category'],
        'operation': node['module_type'] or node['target'],
        'module_config': node['module_config'],
        'inputs': [{k: v for k, v in entry.items() if k != 'node'} for entry in node['inputs']],
        'outputs': node['outputs'], 'args': references(node['args']),
        'kwargs': references(node['kwargs'])}, sort_keys=True)


def summarize(records: list[dict]) -> dict:
    original = {workload_signature(n) for r in records if r['pool'] == 'original'
                for n in r.get('nodes', [])}
    models = []
    for record in records:
        nodes = record.get('nodes', [])
        entry = {k: v for k, v in record.items() if k not in {'nodes', 'outputs'}}
        entry['unique_static_signatures'] = len({workload_signature(n) for n in nodes})
        entry['counted_conv_linear_calls'] = sum(n['category'].startswith('conv_') or
                                                 n['category'] == 'linear' for n in nodes)
        if record['pool'] == 'additional':
            entry['calls_with_signature_absent_from_original_graphs'] = sum(
                workload_signature(n) not in original for n in nodes)
        models.append(entry)
    return {'models': models, 'original_unique_static_signatures': len(original),
            'note': 'Signature match is descriptive graph overlap, not measured calibration coverage.'}


def run(output: Path, original_root: Path, additional_root: Path) -> dict:
    require(not output.exists(), 'Output exists; preserve previous audits')
    verify_predictor()
    import torch
    import torchvision
    original = json.loads(ORIGINAL.read_text())
    additional = json.loads(ADDITIONAL.read_text())
    for source in (original, additional):
        require(source['torch_version'] == str(torch.__version__) and
                source['torchvision_version'] == torchvision.__version__, 'Runtime version drift')
    require({r['model'] for r in original['models']} == set(FAMILIES), 'Original model set mismatch')
    require({r['model'] for r in additional['models']} == NEW_NAMES, 'Additional model set mismatch')
    sources = {str(p): digest(p) for p in (ORIGINAL, ADDITIONAL, SPEC, Path(__file__))}
    records = []
    for pool, dataset, root in [('original', original, original_root), ('additional', additional, additional_root)]:
        for ref in dataset['models']:
            name = ref['model']
            print(f'Auditing {name}: meta-only graph', flush=True)
            checkpoint_path = root / name / 'best_checkpoint.pt'
            require(digest(checkpoint_path) == ref['checkpoint_sha256'], f'Checkpoint changed: {name}')
            sources[str(checkpoint_path)] = ref['checkpoint_sha256']
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                checkpoint = torch.load(checkpoint_path, weights_only=True, mmap=True, map_location='meta')
            require(checkpoint['model_name'] == name and checkpoint['num_classes'] == 10
                    and checkpoint['image_size'] == 224, 'Checkpoint metadata mismatch')
            if name == 'regnet_y_400mf':
                from torchvision.models.regnet import BlockParams, RegNet
                params = BlockParams.from_init_params(depth=16, w_0=48, w_a=27.89,
                                                     w_m=2.09, group_width=8, se_ratio=.25)
                with torch.device('meta'):
                    model = RegNet(params, num_classes=10)
            else:
                with torch.device('meta'):
                    model = torchvision.models.get_model(name, weights=None, num_classes=10)
            validate_state(model, checkpoint['state_dict'])
            require(sum(p.numel() for p in model.parameters()) == ref['parameter_count'], 'Parameter mismatch')
            for module in model.modules():
                path = Path(inspect.getfile(type(module)))
                sources[str(path)] = digest(path)
            record = {'model': name, 'pool': pool, 'checkpoint_sha256': ref['checkpoint_sha256']}
            try:
                result = inspect_graph(model)
                reconcile(result, ref)
                record.update(status='verified', reason=None, **result)
            except (RuntimeError, ValueError, NotImplementedError, TypeError) as exc:
                record.update(status='unsupported', reason=f'{type(exc).__name__}: {exc}')
            records.append(record)
            del model, checkpoint
    result = {'schema_version': '1.0', 'result_type': 'pi_operation_scope_audit',
              'created_at_utc': datetime.now(timezone.utc).isoformat(),
              'execution_device': 'meta', 'numeric_cnn_inference_performed': False,
              'regnet_cpu_width_calculation_only': True, 'input_shape': [1, 3, 224, 224],
              'torch_version': str(torch.__version__), 'torchvision_version': torchvision.__version__,
              'source_hashes': sources, 'models': records,
              'all_graphs_verified': all(r['status'] == 'verified' for r in records),
              'all_operations_classified': all(r['status'] == 'verified' and
                  not r['category_counts'].get('unclassified', 0) for r in records),
              'qualifications': ['Graph calls are not timed CPU kernels or memory traffic.',
                  'No costs, regression fits, feature selection or batch extrapolation.',
                  'Missing/unclassified operations are explicit; no numeric fallback.']}
    output.mkdir(parents=True)
    fields = ['model', 'pool', 'category', 'graph_calls', 'conv_linear_macs', 'output_elements']
    with (output / 'categories.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            for group, count in record.get('category_counts', {}).items():
                nodes = [n for n in record['nodes'] if n['category'] == group]
                writer.writerow({'model': record['model'], 'pool': record['pool'], 'category': group,
                                 'graph_calls': count, 'conv_linear_macs': sum(n['conv_linear_macs'] for n in nodes),
                                 'output_elements': sum(t['elements'] for n in nodes for t in n['outputs'])})
    (output / 'summary.json').write_text(json.dumps(summarize(records), indent=2) + '\n')
    result['output_hashes'] = {name: digest(output / name) for name in ('categories.csv', 'summary.json')}
    (output / 'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    verify_predictor()
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original-checkpoints', type=Path, default=Path('artifacts/eurosat_thesis_models'))
    parser.add_argument('--additional-checkpoints', type=Path, default=Path('artifacts/eurosat_thesis_unseen_models'))
    args = parser.parse_args()
    result = run(args.output, args.original_checkpoints, args.additional_checkpoints)
    print(json.dumps({'audit_file': str(args.output / 'audit.json'),
                      'all_graphs_verified': result['all_graphs_verified'],
                      'models': [{k: v for k, v in r.items() if k not in {'nodes'}} for r in result['models']]}, indent=2))
    raise SystemExit(0 if result['all_graphs_verified'] else 1)
