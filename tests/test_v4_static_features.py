"""Hand-calculated graph fixtures and a tiny meta graph; no numeric CNN run."""
from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from energy_benchmark.models.static_v4 import (
    FEATURE_NAMES, RULE_VERSION, feature_row, summarize_graph,
)


def tensor(shape, dtype='torch.float32'):
    return {'shape': list(shape), 'stride': [math.prod(shape[axis + 1:]) for axis in range(len(shape))],
            'elements': math.prod(shape), 'dtype': dtype}


def dependency(name, shape, constant=False):
    return {'node': name, 'tensors': [tensor(shape)], 'parameter_or_constant': constant}


def call(name, category, inputs, shape, *, target=None, module_type=None, config=None, macs=0, io=0):
    return {'node': name, 'graph_kind': 'call_module' if module_type else 'call_function',
            'target': target or name, 'module_type': module_type, 'module_config': config or {},
            'category': category, 'inputs': inputs, 'outputs': [tensor(shape)],
            'args': [{'node': entry['node']} for entry in inputs], 'kwargs': {},
            'conv_linear_macs': macs, 'conv_linear_activation_io_elements': io}


def linear(name='fc', source='x', in_features=3, out_features=10):
    return call(name, 'linear', [dependency(source, [1, in_features])], [1, out_features],
                module_type='Linear', config={'in_features': in_features, 'out_features': out_features},
                macs=in_features * out_features, io=in_features + out_features)


def convolution(name, source, in_channels, out_channels, groups):
    before, after = [1, in_channels, 2, 2], [1, out_channels, 2, 2]
    category = ('conv_depthwise' if groups == in_channels else 'conv_grouped'
                if groups > 1 else 'conv_pointwise')
    return call(name, category, [dependency(source, before)], after, module_type='Conv2d',
                config={'in_channels': in_channels, 'out_channels': out_channels, 'groups': groups,
                        'kernel_size': [1, 1], 'stride': [1, 1], 'dilation': [1, 1], 'padding': [0, 0]},
                macs=math.prod(after) * (in_channels // groups), io=math.prod(before) + math.prod(after))


def graph(nodes):
    return {'nodes': nodes, 'outputs': deepcopy(nodes[-1]['outputs']),
            'category_counts': dict(Counter(node['category'] for node in nodes)),
            'graph_call_count': len(nodes),
            'conv_linear_macs_per_image': sum(node['conv_linear_macs'] for node in nodes),
            'activation_io_elements_per_image': sum(node['conv_linear_activation_io_elements'] for node in nodes)}


def mixed_graph():
    nodes = [convolution('depthwise', 'image', 4, 8, 4),
             call('relu', 'activation', [dependency('depthwise', [1, 8, 2, 2])], [1, 8, 2, 2]),
             convolution('grouped', 'relu', 8, 4, 2),
             call('pool', 'pooling', [dependency('grouped', [1, 4, 2, 2])], [1, 4, 1, 1]),
             call('flatten', 'layout', [dependency('pool', [1, 4, 1, 1])], [1, 4]),
             linear(source='flatten', in_features=4)]
    return graph(nodes)


class V4StaticFeatureTests(unittest.TestCase):
    def test_mixed_grouped_depthwise_and_linear_denominators_are_explicit(self):
        result = summarize_graph(mixed_graph())
        self.assertEqual(result['rule_version'], RULE_VERSION)
        self.assertEqual(result['conv_macs'], 96)
        self.assertEqual(result['linear_macs'], 40)
        self.assertEqual(result['conv_linear_macs_per_image'], 136)
        self.assertEqual(result['activation_io_elements_per_image'], 110)
        self.assertEqual(result['depthwise_conv_macs'], 32)
        self.assertEqual(result['other_grouped_conv_macs'], 64)
        self.assertEqual(result['depthwise_conv_mac_fraction'], 1 / 3)
        self.assertEqual(result['depthwise_mac_fraction'], 32 / 136)
        self.assertEqual(result['other_grouped_mac_fraction'], 64 / 136)
        self.assertEqual(result['other_tensor_visits'], 84)
        self.assertEqual(result['categories']['activation']['other_tensor_visits'], 64)
        self.assertEqual(result['categories']['pooling']['other_tensor_visits'], 20)
        self.assertEqual(result['categories']['layout']['other_tensor_visits'], 0)

    def test_exact_batch_columns_use_batch_one_architecture_counts(self):
        summary = summarize_graph(mixed_graph())
        for batch, indicators in [(1, (0, 0)), (2, (1, 0)), (4, (0, 1))]:
            row = feature_row(summary, batch)
            self.assertEqual(tuple(row), FEATURE_NAMES)
            self.assertEqual(len(row), 8)  # seven positive-operation features plus the V3 ln_batch.
            self.assertEqual((row['batch_is_2'], row['batch_is_4']), indicators)
            self.assertEqual(row['ln_batch'], math.log(batch))
            self.assertEqual(row['ln_macs'], math.log(136))
            self.assertEqual(row['ln_conv_linear_io'], math.log(110))
            self.assertEqual(row['ln1p_other_tensor_visits'], math.log1p(84))
        for batch in (True, False, 0, 3, 8, 2.0, float('nan'), None):
            with self.subTest(batch=batch), self.assertRaises(ValueError):
                feature_row(summary, batch)

    def test_unique_dependency_within_call_and_reuse_across_calls(self):
        x = dependency('x', [1, 3])
        nodes = [linear(), call('add', 'addition', [x, deepcopy(x)], [1, 3]),
                 call('add_again', 'addition', [deepcopy(x), deepcopy(x)], [1, 3], target='add')]
        result = summarize_graph(graph(nodes))
        self.assertEqual(result['other_tensor_visits'], 12)
        self.assertEqual(result['categories']['addition']['calls'], 2)
        self.assertEqual(len(result['node_details'][1]['input_dependencies']), 1)
        nodes[2]['node'] = nodes[1]['node']
        with self.assertRaisesRegex(ValueError, 'Duplicate graph call'):
            summarize_graph(graph(nodes))

    def test_reused_convolution_target_counts_each_distinct_graph_call(self):
        first = convolution('conv', 'image', 3, 3, 1)
        second = convolution('conv_1', 'conv', 3, 3, 1)
        second['target'] = first['target']
        result = summarize_graph(graph([first, second]))
        self.assertEqual(result['conv_linear_macs_per_image'], 72)
        self.assertEqual(result['activation_io_elements_per_image'], 48)
        self.assertEqual(result['categories']['conv_pointwise']['calls'], 2)

    def test_every_registered_other_category_has_element_details(self):
        nodes = [linear()]
        for category in ('normalization', 'pooling', 'activation', 'addition', 'multiplication'):
            nodes.append(call(category, category, [dependency('x', [1, 3])], [1, 3]))
        nodes.append(call('cat', 'concatenation', [dependency('x', [1, 3]), dependency('x', [1, 3])], [1, 6]))
        nodes.append(call('mean', 'reduction', [dependency('x', [1, 3])], []))
        result = summarize_graph(graph(nodes))
        self.assertEqual(result['other_tensor_visits'], 5 * 6 + 9 + 4)
        self.assertEqual(result['categories']['concatenation']['input_elements'], 3)
        self.assertEqual(result['categories']['concatenation']['output_elements'], 6)
        self.assertEqual(result['categories']['reduction']['output_elements'], 1)

    def test_constant_inputs_and_derived_constant_lineage_exclude_inputs_only(self):
        nodes = [linear(),
                 call('reshape', 'layout', [dependency('parameter', [3], True)], [1, 3]),
                 call('constant_relu', 'activation', [dependency('reshape', [1, 3])], [1, 3]),
                 call('multiply', 'multiplication', [dependency('x', [1, 3]),
                                                    dependency('constant_relu', [1, 3])], [1, 3]),
                 call('add', 'addition', [dependency('x', [1, 3]), dependency('bias', [1, 3], True)], [1, 3])]
        result = summarize_graph(graph(nodes))
        self.assertEqual(result['other_tensor_visits'], 3 + 6 + 6)
        activation = result['node_details'][2]
        self.assertTrue(activation['output_parameter_or_constant'])
        self.assertEqual(activation['input_elements'], 0)
        self.assertEqual(activation['output_elements'], 3)
        resolved = activation['input_dependencies'][0]
        self.assertFalse(resolved['direct_parameter_or_constant'])
        self.assertTrue(resolved['derived_parameter_or_constant'])
        self.assertFalse(result['node_details'][3]['output_parameter_or_constant'])

    def test_layout_shape_index_and_eval_identity_are_excluded(self):
        nodes = [linear()]
        for category in ('layout', 'shape_or_index', 'eval_identity'):
            nodes.append(call(category, category, [dependency('x', [1, 3])], [1, 3]))
        shape = call('floor', 'shape_arithmetic', [], [])
        shape['outputs'] = []
        nodes.insert(1, shape)
        result = summarize_graph(graph(nodes))
        self.assertEqual(result['other_tensor_visits'], 0)
        self.assertEqual(feature_row(result, 1)['ln1p_other_tensor_visits'], 0)
        self.assertEqual(result['depthwise_mac_fraction'], 0)
        self.assertIsNone(result['depthwise_conv_mac_fraction'])
        self.assertEqual(result['historical_depthwise_fraction_reason'], 'No Conv2d MACs')
        self.assertTrue(all(detail['other_tensor_visits'] == 0 for detail in result['node_details']))

    def test_unclassified_tensor_call_blocks_with_identity_and_reason(self):
        unknown = call('sin', 'unclassified', [dependency('x', [1, 3])], [1, 3], target='torch.sin')
        with self.assertRaisesRegex(ValueError, r'sin \(torch.sin\).*unclassified tensor-producing'):
            summarize_graph(graph([linear(), unknown]))
        unknown['outputs'] = []
        safe_graph = graph([unknown, linear()])
        result = summarize_graph(safe_graph)
        self.assertEqual(result['node_details'][0]['exclusion_reason'], 'unclassified non-tensor call')
        self.assertEqual(result['other_tensor_visits'], 0)

    def test_tensor_dimensions_elements_strides_dtypes_and_missing_data_fail(self):
        valid = mixed_graph()
        changes = [
            ('shape', [1, 8, 0, 2]), ('shape', [1, 8, -1, 2]), ('shape', [True, 8, 2, 2]),
            ('shape', [1, 8, 3, 2]), ('elements', 31), ('elements', float('nan')),
            ('elements', None), ('stride', [32, 4]), ('stride', [32, 4, -1, 1]),
            ('dtype', None), ('dtype', 'torch.nonsense'), ('dtype', 'torch.float64'),
        ]
        for key, value in changes:
            data = deepcopy(valid)
            data['nodes'][0]['outputs'][0][key] = value
            with self.subTest(field=key, value=value), self.assertRaises(ValueError):
                summarize_graph(data)
        for key in ('nodes', 'outputs', 'category_counts', 'graph_call_count',
                    'conv_linear_macs_per_image', 'activation_io_elements_per_image'):
            data = deepcopy(valid)
            del data[key]
            with self.subTest(missing_graph_field=key), self.assertRaises(ValueError):
                summarize_graph(data)
        for key in ('inputs', 'outputs', 'module_type', 'module_config', 'conv_linear_macs',
                    'conv_linear_activation_io_elements', 'category', 'target'):
            data = deepcopy(valid)
            del data['nodes'][0][key]
            with self.subTest(missing_node_field=key), self.assertRaises(ValueError):
                summarize_graph(data)

    def test_inconsistent_dependency_duplicate_and_forward_reference_fail(self):
        inconsistent = mixed_graph()
        inconsistent['nodes'][1]['inputs'][0]['tensors'][0]['stride'] = [32, 1, 16, 8]
        with self.assertRaisesRegex(ValueError, 'differs across graph calls'):
            summarize_graph(inconsistent)
        duplicate = call('add', 'addition', [dependency('x', [1, 3]), dependency('x', [1, 4])], [1, 3])
        with self.assertRaisesRegex(ValueError, 'duplicate dependency.*inconsistent'):
            summarize_graph(graph([duplicate, linear()]))
        future = linear(source='later')
        with self.assertRaisesRegex(ValueError, 'before its producing call'):
            summarize_graph(graph([future, call('later', 'activation', [dependency('x', [1, 3])], [1, 3])]))
        bad_constant = mixed_graph()
        bad_constant['nodes'][0]['inputs'][0]['parameter_or_constant'] = 0
        with self.assertRaisesRegex(ValueError, 'constant flag'):
            summarize_graph(bad_constant)

    def test_convolution_category_channels_spatial_shapes_and_recorded_counts_checked(self):
        valid = mixed_graph()
        for key, value in [('groups', 3), ('groups', True), ('in_channels', 8),
                           ('out_channels', 4), ('kernel_size', [0, 1]), ('stride', [2, 2])]:
            data = deepcopy(valid)
            data['nodes'][0]['module_config'][key] = value
            with self.subTest(config=key), self.assertRaises(ValueError):
                summarize_graph(data)
        for key, value in [('category', 'conv_grouped'), ('conv_linear_macs', 0),
                           ('conv_linear_macs', float('nan')), ('conv_linear_activation_io_elements', -1)]:
            data = deepcopy(valid)
            data['nodes'][0][key] = value
            with self.subTest(node_field=key), self.assertRaises(ValueError):
                summarize_graph(data)
        for key in ('graph_call_count', 'conv_linear_macs_per_image', 'activation_io_elements_per_image'):
            data = deepcopy(valid)
            data[key] += 1
            with self.subTest(aggregate=key), self.assertRaises(ValueError):
                summarize_graph(data)
        data = deepcopy(valid)
        data['category_counts']['linear'] = 2
        with self.assertRaisesRegex(ValueError, 'category counts mismatch'):
            summarize_graph(data)

    def test_feature_row_rejects_unavailable_counts_or_altered_denominator(self):
        valid = summarize_graph(mixed_graph())
        for key, value in [('rule_version', 'unknown'), ('conv_linear_macs_per_image', 0),
                           ('activation_io_elements_per_image', None), ('other_tensor_visits', float('nan')),
                           ('depthwise_mac_fraction', 1 / 3), ('other_grouped_mac_fraction', True),
                           ('conv_macs', 0), ('depthwise_conv_macs', -1)]:
            data = dict(valid, **{key: value})
            with self.subTest(field=key), self.assertRaises(ValueError):
                feature_row(data, 1)
        with self.assertRaisesRegex(ValueError, 'Total Conv2d/Linear MACs'):
            summarize_graph(graph([call('relu', 'activation', [dependency('x', [1, 3])], [1, 3])]))

    def test_input_graph_and_optional_provenance_are_not_mutated(self):
        data = mixed_graph()
        before = deepcopy(data)
        provenance = {'checkpoint_sha256': 'a' * 64, 'input_shape': [1, 3, 224, 224]}
        result = summarize_graph(data, provenance=provenance)
        self.assertEqual(data, before)
        provenance['input_shape'][0] = 4
        self.assertEqual(result['provenance']['input_shape'][0], 1)
        with self.assertRaises(ValueError):
            summarize_graph(data, provenance={'bad': float('nan')})

    def test_tiny_meta_graph_matches_existing_inspector_convention(self):
        import torch
        script_dir = Path(__file__).resolve().parents[1] / 'scripts'
        with patch.object(sys, 'path', [str(script_dir), *sys.path]):
            import audit_pi_operation_scope as inspector

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 1, device='meta')
                self.fc = torch.nn.Linear(12, 10, device='meta')

            def forward(self, x):
                value = self.conv(x)
                value = value + value
                return self.fc(torch.relu(value).flatten(1))

        result = summarize_graph(inspector.inspect_graph(Tiny(), (1, 3, 2, 2)))
        self.assertEqual(result['conv_linear_macs_per_image'], 36 + 120)
        self.assertEqual(result['activation_io_elements_per_image'], 24 + 22)
        self.assertEqual(result['other_tensor_visits'], 24 + 24)


if __name__ == '__main__':
    unittest.main()
