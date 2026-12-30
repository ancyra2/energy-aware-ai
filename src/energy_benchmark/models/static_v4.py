"""Pure V4 descriptors from validated batch-one operation-graph records.

These logical tensor visits are not memory traffic, power or physical energy.
No framework, checkpoint, sensor or runtime-cost access occurs in this module.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
import math
from typing import Any

RULE_VERSION = 'pi5-static-v4-descriptors-v1'
FEATURE_NAMES = (
    'ln_macs', 'ln_conv_linear_io', 'ln_batch', 'batch_is_2', 'batch_is_4',
    'depthwise_mac_fraction', 'other_grouped_mac_fraction', 'ln1p_other_tensor_visits',
)
OTHER_TENSOR_CATEGORIES = frozenset({
    'normalization', 'pooling', 'activation', 'addition', 'multiplication',
    'concatenation', 'reduction',
})
CONV_CATEGORIES = frozenset({'conv_depthwise', 'conv_grouped', 'conv_pointwise', 'conv_spatial'})
EXCLUDED_CATEGORIES = frozenset({'layout', 'shape_or_index', 'shape_arithmetic', 'eval_identity'})
TENSOR_DTYPES = frozenset({
    'torch.bool', 'torch.uint8', 'torch.int8', 'torch.int16', 'torch.int32', 'torch.int64',
    'torch.float16', 'torch.bfloat16', 'torch.float32', 'torch.float64', 'torch.complex64', 'torch.complex128',
})


def _require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def _integer(value: Any, label: str, *, positive: bool = False) -> int:
    _require(type(value) is int and value >= (1 if positive else 0),
             f'{label}: expected a {"positive" if positive else "nonnegative"} integer')
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    _require(finite, f'{label}: count is not finite')
    return value


def _finite_json(value: Any, label: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{label}: expected finite JSON metadata') from error


def _tensors(value: Any, label: str) -> list[dict[str, Any]]:
    _require(isinstance(value, list), f'{label}: tensor metadata list is missing')
    for position, tensor in enumerate(value):
        where = f'{label}[{position}]'
        _require(isinstance(tensor, dict), f'{where}: expected tensor metadata')
        shape, stride = tensor.get('shape'), tensor.get('stride')
        _require(isinstance(shape, list), f'{where}: shape is missing')
        for axis, size in enumerate(shape):
            _integer(size, f'{where} dimension {axis}', positive=True)
        _require(isinstance(stride, list) and len(stride) == len(shape),
                 f'{where}: stride rank differs from shape')
        for axis, step in enumerate(stride):
            _integer(step, f'{where} stride {axis}')
        _require(isinstance(tensor.get('dtype'), str) and tensor['dtype'] in TENSOR_DTYPES,
                 f'{where}: dtype is missing or unsupported')
        elements = _integer(tensor.get('elements'), f'{where} elements', positive=True)
        _require(elements == math.prod(shape), f'{where}: elements differ from shape product')
    return value


def _pair(value: Any, label: str, *, positive: bool = True) -> tuple[int, int]:
    _require(isinstance(value, (list, tuple)) and len(value) == 2,
             f'{label}: expected two dimensions')
    return tuple(_integer(item, label, positive=positive) for item in value)


def _conv_linear_counts(node: dict[str, Any], inputs: list[dict], outputs: list[dict]) -> tuple[int, int]:
    label, category = node['node'], node['category']
    _require(node['graph_kind'] == 'call_module', f'{label}: counted operation must be a module call')
    _require(len(inputs) == 1 and len(inputs[0]['tensors']) == 1 and len(outputs) == 1,
             f'{label}: counted module requires one input and one output tensor')
    before, after = inputs[0]['tensors'][0], outputs[0]
    _require(before['dtype'] == after['dtype'] == 'torch.float32',
             f'{label}: counted module requires consistent FP32 tensors')
    config = node['module_config']
    if category == 'linear':
        _require(node['module_type'] == 'Linear', f'{label}: Linear category/module mismatch')
        in_features = _integer(config.get('in_features'), f'{label} in_features', positive=True)
        out_features = _integer(config.get('out_features'), f'{label} out_features', positive=True)
        _require(bool(before['shape']) and bool(after['shape'])
                 and before['shape'][:-1] == after['shape'][:-1]
                 and before['shape'][-1] == in_features and after['shape'][-1] == out_features,
                 f'{label}: Linear dimensions differ from tensor shapes')
        factor = in_features
    else:
        _require(node['module_type'] == 'Conv2d', f'{label}: Conv2d category/module mismatch')
        in_channels = _integer(config.get('in_channels'), f'{label} in_channels', positive=True)
        out_channels = _integer(config.get('out_channels'), f'{label} out_channels', positive=True)
        groups = _integer(config.get('groups'), f'{label} groups', positive=True)
        kernel = _pair(config.get('kernel_size'), f'{label} kernel_size')
        stride = _pair(config.get('stride'), f'{label} convolution stride')
        dilation = _pair(config.get('dilation'), f'{label} dilation')
        _require(in_channels % groups == 0 and out_channels % groups == 0,
                 f'{label}: convolution channels are not divisible by groups')
        depthwise = groups == in_channels and out_channels % in_channels == 0
        expected_category = ('conv_depthwise' if depthwise else 'conv_grouped' if groups > 1
                             else 'conv_pointwise' if kernel == (1, 1) else 'conv_spatial')
        _require(category == expected_category, f'{label}: convolution category disagrees with groups/kernel')
        _require(len(before['shape']) == len(after['shape']) == 4
                 and before['shape'][0] == after['shape'][0] == 1
                 and before['shape'][1] == in_channels and after['shape'][1] == out_channels,
                 f'{label}: convolution requires batch-one NCHW channel shapes')
        padding = config.get('padding')
        if isinstance(padding, str):
            _require(padding in {'same', 'valid'}, f'{label}: unsupported convolution padding')
            if padding == 'same':
                _require(stride == (1, 1), f'{label}: same padding requires unit stride')
                spatial = tuple(before['shape'][2:])
            else:
                spatial = tuple((size - dilation[axis] * (kernel[axis] - 1) - 1) // stride[axis] + 1
                                for axis, size in enumerate(before['shape'][2:]))
        else:
            pads = _pair(padding, f'{label} padding', positive=False)
            spatial = tuple((size + 2 * pads[axis] - dilation[axis] * (kernel[axis] - 1) - 1)
                            // stride[axis] + 1 for axis, size in enumerate(before['shape'][2:]))
        _require(tuple(after['shape'][2:]) == spatial, f'{label}: convolution spatial shape mismatch')
        factor = in_channels // groups * math.prod(kernel)
    macs = _integer(after['elements'] * factor, f'{label} recomputed MACs', positive=True)
    io = _integer(before['elements'] + after['elements'], f'{label} recomputed IO', positive=True)
    return macs, io


def summarize_graph(graph: dict[str, Any], *, provenance: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate/recount inspect_graph records and preserve counting details.

    Graph-call names must be unique; repeated module targets remain separate
    calls. A duplicate dependency within one call contributes once. Constant
    lineage follows tensor dependencies, including through excluded layout
    calls; eligible output tensors always contribute, even when constant-derived.
    Unknown tensor-producing calls fail closed with the node/target in the error.
    """
    _require(isinstance(graph, dict), 'Graph metadata must be a dictionary')
    _finite_json(graph, 'Graph')
    nodes = graph.get('nodes')
    _require(isinstance(nodes, list) and bool(nodes), 'Graph nodes are missing or empty')
    names = []
    for node in nodes:
        _require(isinstance(node, dict) and isinstance(node.get('node'), str) and bool(node['node']),
                 'Graph call node identity is missing')
        names.append(node['node'])
    _require(len(set(names)) == len(names), 'Duplicate graph call node identity; reused calls need distinct names')
    call_names = set(names)
    dependencies: dict[str, tuple[list[dict], bool, bool]] = {}
    category_details: dict[str, dict[str, int]] = {}
    node_details = []
    conv_macs = linear_macs = depthwise_macs = grouped_macs = total_io = visits = 0
    for node in nodes:
        name = node['node']
        _require(node.get('graph_kind') in {'call_module', 'call_function', 'call_method'},
                 f'{name}: unsupported graph call kind')
        _require(isinstance(node.get('target'), str) and bool(node['target']), f'{name}: target is missing')
        _require('module_type' in node and (node['module_type'] is None or isinstance(node['module_type'], str)),
                 f'{name}: invalid module_type')
        _require(isinstance(node.get('module_config'), dict), f'{name}: module_config is missing')
        category = node.get('category')
        _require(isinstance(category, str)
                 and category in CONV_CATEGORIES | OTHER_TENSOR_CATEGORIES | EXCLUDED_CATEGORIES | {'linear', 'unclassified'},
                 f'{name} ({node["target"]}): unknown category {category!r}')
        outputs = _tensors(node.get('outputs'), f'{name} outputs')
        if category == 'unclassified' and outputs:
            raise ValueError(f'{name} ({node["target"]}): unclassified tensor-producing call blocks V4 descriptors')
        raw_inputs = node.get('inputs')
        _require(isinstance(raw_inputs, list), f'{name}: input dependencies are missing')
        unique_inputs: dict[str, dict] = {}
        input_details = []
        nonconstant_elements = 0
        tensor_constant_flags = []
        for entry in raw_inputs:
            _require(isinstance(entry, dict) and isinstance(entry.get('node'), str) and bool(entry['node']),
                     f'{name}: input dependency identity is missing')
            source = entry['node']
            _require(source != name, f'{name}: self-dependent graph call')
            tensors = _tensors(entry.get('tensors'), f'{name} input {source}')
            direct = entry.get('parameter_or_constant')
            _require(type(direct) is bool, f'{name} input {source}: constant flag is missing or nonboolean')
            if source in unique_inputs:
                _require(entry == unique_inputs[source], f'{name}: duplicate dependency {source} has inconsistent metadata')
                continue
            unique_inputs[source] = entry
            if source in dependencies:
                known_tensors, known_direct, derived = dependencies[source]
                _require(tensors == known_tensors and direct is known_direct,
                         f'{name}: dependency {source} metadata differs across graph calls')
            else:
                _require(source not in call_names, f'{name}: dependency {source} occurs before its producing call')
                derived = direct
                dependencies[source] = (tensors, direct, derived)
            elements = sum(tensor['elements'] for tensor in tensors)
            if tensors:
                tensor_constant_flags.append(derived)
            if not derived:
                nonconstant_elements += elements
            input_details.append({'node': source, 'direct_parameter_or_constant': direct,
                                  'derived_parameter_or_constant': derived, 'tensor_elements': elements})
        output_elements = sum(tensor['elements'] for tensor in outputs)
        output_constant = bool(outputs and tensor_constant_flags and all(tensor_constant_flags))
        dependencies[name] = (outputs, False, output_constant)
        macs = io = other_visits = 0
        recorded_macs = _integer(node.get('conv_linear_macs'), f'{name} recorded MACs')
        recorded_io = _integer(node.get('conv_linear_activation_io_elements'), f'{name} recorded IO')
        if category in CONV_CATEGORIES or category == 'linear':
            macs, io = _conv_linear_counts(node, list(unique_inputs.values()), outputs)
            if category == 'linear':
                linear_macs += macs
            else:
                conv_macs += macs
                depthwise_macs += macs if category == 'conv_depthwise' else 0
                grouped_macs += macs if category == 'conv_grouped' else 0
            total_io += io
        elif category in OTHER_TENSOR_CATEGORIES:
            _require(bool(outputs), f'{name}: eligible tensor operation has no output tensor metadata')
            _require(all(tensor['dtype'] == 'torch.float32' for tensor in outputs)
                     and all(tensor['dtype'] == 'torch.float32' for entry in unique_inputs.values()
                             if not dependencies[entry['node']][2] for tensor in entry['tensors']),
                     f'{name}: eligible operation requires consistent FP32 activation tensors')
            other_visits = nonconstant_elements + output_elements
            visits += other_visits
        _require(recorded_macs == macs and recorded_io == io,
                 f'{name}: recorded Conv2d/Linear MACs or IO differ from recomputed counts')
        details = category_details.setdefault(category, {
            'calls': 0, 'input_elements': 0, 'output_elements': 0, 'other_tensor_visits': 0,
            'conv_linear_macs': 0, 'conv_linear_activation_io_elements': 0,
        })
        for key, value in [('calls', 1), ('input_elements', nonconstant_elements),
                           ('output_elements', output_elements), ('other_tensor_visits', other_visits),
                           ('conv_linear_macs', macs), ('conv_linear_activation_io_elements', io)]:
            details[key] += value
        node_details.append({'node': name, 'target': node['target'], 'category': category,
                             'input_dependencies': input_details, 'input_elements': nonconstant_elements,
                             'output_elements': output_elements, 'output_parameter_or_constant': output_constant,
                             'conv_linear_macs': macs, 'conv_linear_activation_io_elements': io,
                             'other_tensor_visits': other_visits,
                             'exclusion_reason': 'unclassified non-tensor call' if category == 'unclassified'
                             else 'registered non-feature category' if category in EXCLUDED_CATEGORIES else None})
    total_macs = _integer(conv_macs + linear_macs, 'Total Conv2d/Linear MACs', positive=True)
    _integer(total_io, 'Total Conv2d/Linear activation IO', positive=True)
    _integer(visits, 'Other tensor visits')
    _require(_integer(graph.get('graph_call_count'), 'Recorded graph_call_count', positive=True) == len(nodes),
             'Graph call count mismatch')
    counts = graph.get('category_counts')
    _require(isinstance(counts, dict), 'Recorded category_counts are missing')
    for key, value in counts.items():
        _require(isinstance(key, str), 'Category-count keys must be strings')
        _integer(value, f'Category count {key}', positive=True)
    _require(counts == dict(Counter(node['category'] for node in nodes)), 'Graph category counts mismatch')
    _require(_integer(graph.get('conv_linear_macs_per_image'), 'Recorded total MACs', positive=True) == total_macs,
             'Graph total MACs mismatch')
    _require(_integer(graph.get('activation_io_elements_per_image'), 'Recorded total IO', positive=True) == total_io,
             'Graph total activation IO mismatch')
    final_outputs = _tensors(graph.get('outputs'), 'Graph outputs')
    _require(bool(final_outputs), 'Graph output tensor metadata is missing')
    _require(all(tensor['dtype'] == 'torch.float32' for tensor in final_outputs),
             'Graph output tensors must use FP32')
    result = {
        'schema_version': '1.0', 'rule_version': RULE_VERSION, 'result_type': 'v4_static_graph_features',
        'graph_call_count': len(nodes), 'conv_linear_macs_per_image': total_macs,
        'activation_io_elements_per_image': total_io, 'conv_macs': conv_macs, 'linear_macs': linear_macs,
        'depthwise_conv_macs': depthwise_macs, 'other_grouped_conv_macs': grouped_macs,
        'depthwise_conv_mac_fraction': depthwise_macs / conv_macs if conv_macs else None,
        'historical_depthwise_fraction_reason': None if conv_macs else 'No Conv2d MACs',
        'depthwise_mac_fraction': depthwise_macs / total_macs,
        'other_grouped_mac_fraction': grouped_macs / total_macs, 'other_tensor_visits': visits,
        'categories': dict(sorted(category_details.items())), 'node_details': node_details,
    }
    if provenance is not None:
        _require(isinstance(provenance, dict), 'Provenance must be a dictionary')
        _finite_json(provenance, 'Provenance')
        result['provenance'] = deepcopy(provenance)
    return result


def feature_row(summary: dict[str, Any], batch_size: int) -> dict[str, float | int]:
    """Fixed descriptors for batches 1/2/4; architecture counts stay batch-one."""
    _require(type(batch_size) is int and batch_size in (1, 2, 4), 'Batch size must be exactly 1, 2 or 4')
    _require(isinstance(summary, dict) and summary.get('rule_version') == RULE_VERSION,
             'Expected a summary from the registered V4 descriptor rule')
    macs = _integer(summary.get('conv_linear_macs_per_image'), 'Feature MACs', positive=True)
    io = _integer(summary.get('activation_io_elements_per_image'), 'Feature activation IO', positive=True)
    visits = _integer(summary.get('other_tensor_visits'), 'Feature other tensor visits')
    conv = _integer(summary.get('conv_macs'), 'Feature Conv2d MACs')
    linear = _integer(summary.get('linear_macs'), 'Feature Linear MACs')
    depthwise = _integer(summary.get('depthwise_conv_macs'), 'Feature depthwise MACs')
    grouped = _integer(summary.get('other_grouped_conv_macs'), 'Feature other grouped MACs')
    _require(conv + linear == macs and depthwise + grouped <= conv, 'Feature MAC category totals mismatch')
    for key, expected in [('depthwise_mac_fraction', depthwise / macs),
                          ('other_grouped_mac_fraction', grouped / macs)]:
        value = summary.get(key)
        _require(type(value) in (int, float) and math.isfinite(value) and value == expected,
                 f'{key}: fraction does not use the total Conv2d/Linear denominator')
    row = {'ln_macs': math.log(macs), 'ln_conv_linear_io': math.log(io), 'ln_batch': math.log(batch_size),
           'batch_is_2': int(batch_size == 2), 'batch_is_4': int(batch_size == 4),
           'depthwise_mac_fraction': depthwise / macs, 'other_grouped_mac_fraction': grouped / macs,
           'ln1p_other_tensor_visits': math.log1p(visits)}
    _require(all(math.isfinite(value) for value in row.values()), 'Nonfinite V4 feature value')
    return row
