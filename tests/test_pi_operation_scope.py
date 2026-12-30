"""Operation auditing uses tiny meta graphs, never numeric CNN workloads."""
from pathlib import Path
import sys
import tempfile
import unittest
import copy
from unittest.mock import patch

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / 'scripts'
with patch.object(sys, 'path', [str(SCRIPTS), *sys.path]):
    import audit_pi_operation_scope as audit


class OperationScopeTests(unittest.TestCase):
    def test_convolution_categories_are_exclusive(self):
        self.assertEqual(audit.conv_category(8, 16, 8, (1, 1)), 'conv_depthwise')
        self.assertEqual(audit.conv_category(8, 16, 2, (1, 1)), 'conv_grouped')
        self.assertEqual(audit.conv_category(8, 16, 1, (1, 1)), 'conv_pointwise')
        self.assertEqual(audit.conv_category(8, 16, 1, (3, 3)), 'conv_spatial')

    def test_meta_mac_and_io_reconciliation(self):
        with torch.device('meta'):
            model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1), torch.nn.Flatten(), torch.nn.Linear(8, 10))
        result = audit.inspect_graph(model, (1, 3, 2, 2))
        reference = {'conv_linear_macs_per_image': 104, 'layers': [
            {'input_shape': [1, 3, 2, 2], 'output_shape': [1, 2, 2, 2]},
            {'input_shape': [1, 8], 'output_shape': [1, 10]}]}
        audit.reconcile(result, reference)
        self.assertEqual(result['activation_io_elements_per_image'], 38)
        reference['conv_linear_macs_per_image'] += 1
        with self.assertRaisesRegex(ValueError, 'MAC mismatch'):
            audit.reconcile(result, reference)

    def test_functional_branches_and_layout_visible(self):
        class Branch(torch.nn.Module):
            def forward(self, x):
                y = torch.nn.functional.relu(x)
                z = y + x
                return torch.cat([z, y * x], dim=1).permute(0, 2, 3, 1)
        result = audit.inspect_graph(Branch(), (1, 3, 2, 2))
        for name in ('activation', 'addition', 'multiplication', 'concatenation', 'layout'):
            self.assertEqual(result['category_counts'][name], 1)
        cat = next(n for n in result['nodes'] if n['category'] == 'concatenation')
        self.assertEqual(cat['kwargs']['dim'], 1)
        self.assertEqual(cat['outputs'][0]['shape'], [1, 6, 2, 2])

    def test_reused_module_invocations_not_deduplicated(self):
        class Twice(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 1, device='meta')

            def forward(self, x):
                return self.conv(self.conv(x))
        result = audit.inspect_graph(Twice(), (1, 3, 2, 2))
        self.assertEqual(result['category_counts']['conv_pointwise'], 2)
        self.assertEqual(result['conv_linear_macs_per_image'], 72)

    def test_cpu_model_rejected_before_forward(self):
        model = torch.nn.Linear(1, 1)
        with patch.object(model, 'forward', side_effect=AssertionError('must not execute')):
            with self.assertRaisesRegex(ValueError, 'entirely on meta'):
                audit.inspect_graph(model)

    def test_explicit_cpu_factory_rejected(self):
        class Escape(torch.nn.Module):
            def forward(self, x):
                return x + torch.ones(1, device='cpu')
        with self.assertRaisesRegex(ValueError, 'Non-meta tensor allocation'):
            audit.inspect_graph(Escape())

    def test_unknown_operation_retained(self):
        class Unknown(torch.nn.Module):
            def forward(self, x):
                return torch.sin(x)
        result = audit.inspect_graph(Unknown(), (1, 3, 2, 2))
        self.assertEqual(result['category_counts']['unclassified'], 1)
        self.assertIn('sin', result['nodes'][0]['target'])

    def test_shape_arithmetic_and_reduction_distinguished(self):
        class Shapes(torch.nn.Module):
            def forward(self, x):
                b, c, h, w = x.size()
                return x.reshape(b, c // 2, 2, h, w).mean((2, 3, 4))
        result = audit.inspect_graph(Shapes(), (1, 4, 2, 2))
        self.assertEqual(result['category_counts']['shape_arithmetic'], 1)
        self.assertEqual(result['category_counts']['reduction'], 1)
        self.assertNotIn('unclassified', result['category_counts'])

    def test_existing_output_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(audit, 'verify_predictor', side_effect=AssertionError('must not run')):
                with self.assertRaisesRegex(ValueError, 'Output exists'):
                    audit.run(Path(temp), Path('unused'), Path('unused'))

    def test_signature_ignores_names_but_preserves_layout(self):
        with torch.device('meta'):
            model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1))
        node = audit.inspect_graph(model, (1, 3, 2, 2))['nodes'][0]
        renamed = copy.deepcopy(node)
        renamed['target'] = 'another.module.path'
        renamed['inputs'][0]['node'] = 'another_input'
        renamed['args'][0]['node'] = 'another_input'
        self.assertEqual(audit.workload_signature(node), audit.workload_signature(renamed))
        renamed['inputs'][0]['tensors'][0]['stride'] = [12, 1, 6, 3]
        self.assertNotEqual(audit.workload_signature(node), audit.workload_signature(renamed))


if __name__ == '__main__':
    unittest.main()
