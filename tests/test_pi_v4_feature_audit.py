"""Tiny-meta and pure fixtures for the all-architecture V4 feature driver."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch
import yaml
from energy_benchmark.models import static_v4 as core

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import audit_pi_v4_features as audit


def tiny_graph() -> tuple[dict, dict, int]:
    with torch.device('meta'):
        model = torch.nn.Sequential(torch.nn.Conv2d(3, 2, 1), torch.nn.ReLU(),
                                    torch.nn.Flatten(), torch.nn.Linear(8, 10))
    graph = audit.inspect_graph(model, (1, 3, 2, 2))
    return graph, core.summarize_graph(graph), sum(p.numel() for p in model.parameters())


def tiny_reference() -> tuple[dict, dict, int, dict]:
    graph, summary, parameters = tiny_graph()
    reference = {'conv_linear_macs_per_image': 104, 'conv_macs': 24,
                 'depthwise_conv_mac_fraction': 0.0, 'parameter_count': parameters,
                 'layers': [{'input_shape': [1, 3, 2, 2], 'output_shape': [1, 2, 2, 2]},
                            {'input_shape': [1, 8], 'output_shape': [1, 10]}]}
    return graph, summary, parameters, reference


class GraphGuardTests(unittest.TestCase):
    def test_established_meta_guard_rejects_cpu_allocation(self) -> None:
        class Escape(torch.nn.Module):
            def forward(self, x):
                return x + torch.ones(1, device='cpu')
        with self.assertRaisesRegex(ValueError, 'Non-meta tensor allocation'):
            audit.guarded_graph(Escape())

    def test_existing_hooks_preserved_and_new_hooks_removed_after_failure(self) -> None:
        model = torch.nn.Linear(2, 2, device='meta')
        handle = model.register_forward_hook(lambda *args: None)
        original = model._forward_hooks.copy()
        def bad_inspector(value):
            value.register_forward_pre_hook(lambda *args: None)
            raise RuntimeError('fixture tracing failure')
        with self.assertRaisesRegex(ValueError, 'restored and rejected'):
            audit.guarded_graph(model, bad_inspector)
        self.assertEqual(model._forward_hooks, original)
        self.assertEqual(model._forward_pre_hooks, {})
        handle.remove()

    def test_inspector_failure_without_hook_changes_is_retained(self) -> None:
        model = torch.nn.Linear(2, 2, device='meta')
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            audit.guarded_graph(model, Mock(side_effect=RuntimeError('fixture')))


class HistoricalTests(unittest.TestCase):
    def test_exact_mac_io_parameter_and_full_graph_reconciliation(self) -> None:
        graph, summary, parameters, reference = tiny_reference()
        result = audit.historical_reconciliation(summary, graph, parameters, reference, graph, graph)
        self.assertTrue(result['total_macs_equal'])
        self.assertTrue(result['conv_linear_io_equal'])
        self.assertTrue(result['operation_graph_and_summary_equal'])

    def test_changed_count_denominator_node_or_graph_summary_fails(self) -> None:
        for corruption in ('macs', 'io', 'parameters', 'conv_fraction', 'node', 'calls'):
            with self.subTest(corruption=corruption):
                graph, summary, parameters, reference = tiny_reference()
                old_graph, old_summary = copy.deepcopy(graph), copy.deepcopy(graph)
                if corruption == 'macs':
                    reference['conv_linear_macs_per_image'] += 1
                elif corruption == 'io':
                    reference['layers'][0]['output_shape'][-1] += 1
                elif corruption == 'parameters':
                    parameters += 1
                elif corruption == 'conv_fraction':
                    reference['depthwise_conv_mac_fraction'] = .1
                elif corruption == 'node':
                    old_graph['nodes'][0]['target'] = 'changed'
                else:
                    old_summary['graph_call_count'] += 1
                with self.assertRaises(ValueError):
                    audit.historical_reconciliation(summary, graph, parameters, reference, old_graph, old_summary)

    def test_unknown_tensor_call_becomes_explicit_null_batch_features(self) -> None:
        base = {'model': 'fixture', 'prediction_role': 'development', 'family_group': 'fixture',
                'checkpoint_sha256': 'fixture', 'status': 'blocked', 'reason': 'unclassified sin'}
        helper = SimpleNamespace(RULE_VERSION=core.RULE_VERSION, FEATURE_NAMES=core.FEATURE_NAMES,
                                 feature_row=Mock(side_effect=AssertionError('no substitute descriptors')))
        rows = audit.batch_rows(base, helper)
        self.assertEqual([row['batch_size'] for row in rows], [1, 2, 4])
        self.assertTrue(all(row['status'] == 'blocked' and row['reason'] == 'unclassified sin' for row in rows))
        self.assertTrue(all(row[key] is None for row in rows for key in core.FEATURE_NAMES))
        helper.feature_row.assert_not_called()

    def test_per_image_features_are_not_multiplied_by_batch(self) -> None:
        graph, summary, _ = tiny_graph()
        base = {**summary, 'model': 'fixture', 'prediction_role': 'development', 'family_group': 'fixture',
                'checkpoint_sha256': 'fixture', 'status': 'verified', 'reason': None}
        rows = audit.batch_rows(base, core)
        for key in ('ln_macs', 'ln_conv_linear_io', 'depthwise_mac_fraction',
                    'other_grouped_mac_fraction', 'ln1p_other_tensor_visits'):
            self.assertEqual(len({row[key] for row in rows}), 1)
        self.assertEqual([row['batch_is_2'] for row in rows], [0, 1, 0])
        self.assertEqual([row['batch_is_4'] for row in rows], [0, 0, 1])


class CoverageTests(unittest.TestCase):
    def records(self) -> tuple[list[dict], list[dict]]:
        records, rows = [], []
        for index in range(20):
            role = 'development' if index < 17 else 'prospective_test'
            value = index + 1 if role == 'development' else 100000
            record = {'model': f'fixture-{index}', 'prediction_role': role, 'status': 'verified',
                      'parameter_count': value, 'conv_linear_macs_per_image': value,
                      'activation_io_elements_per_image': value, 'depthwise_mac_fraction': .1,
                      'other_grouped_mac_fraction': 0.0, 'other_tensor_visits': value}
            records.append(record)
            for batch in (1, 2, 4):
                rows.append({'model': record['model'], 'prediction_role': role, 'status': 'verified',
                             'batch_size': batch, 'ln_macs': float(value), 'batch_is_4': int(batch == 4)})
        return records, rows

    def test_ranges_use_all_seventeen_development_models_only(self) -> None:
        records, rows = self.records()
        result = audit.ranges_and_extrapolation(records, rows, ('ln_macs', 'batch_is_4'))
        self.assertEqual(result['raw_ranges']['parameter_count'], [1, 17])
        self.assertEqual(result['feature_ranges']['ln_macs'], [1., 17.])
        self.assertEqual(len(result['prospective_raw_range_warnings']), 3)
        self.assertIn('parameter_count', result['prospective_raw_range_warnings'][0]['outside_development_raw_range'])

    def test_blocked_development_model_prevents_partial_ranges(self) -> None:
        records, rows = self.records()
        records[0]['status'] = 'blocked'
        result = audit.ranges_and_extrapolation(records, rows, ('ln_macs', 'batch_is_4'))
        self.assertEqual(result['status'], 'blocked')
        self.assertNotIn('raw_ranges', result)
        self.assertEqual(len(records), 20)

    def test_pinned_sources_reject_changed_missing_and_unsafe_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / 'fixture.json'
            source.write_text('{}')
            hashes = {'fixture.json': audit.digest(source)}
            audit.verify_sources(hashes, root)
            source.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'Pinned source changed'):
                audit.verify_sources(hashes, root)
            with self.assertRaises(FileNotFoundError):
                audit.verify_sources({'missing.json': 'fixture'}, root)
            outside = root.parent / f'{root.name}-outside.txt'
            try:
                outside.write_text('fixture')
                with self.assertRaisesRegex(ValueError, 'outside allowed roots'):
                    audit.verify_sources({str(outside): audit.digest(outside)}, root)
            finally:
                outside.unlink(missing_ok=True)


class PreservationTests(unittest.TestCase):
    def result(self, root: Path) -> dict:
        return {'source_hashes': {str(root / 'bundle/checkpoint.pt'): 'fixture'},
                'source_directories': [str(root / 'bundle')], 'models': [], 'features': [],
                'feature_names': list(core.FEATURE_NAMES), 'status': 'blocked',
                'counts': {'verified_architectures': 0}, 'qualifications': [],
                'development_ranges': {'status': 'blocked'}, 'rule_version': core.RULE_VERSION}

    def test_new_or_identical_outputs_preserve_graphs_and_changed_reproduction(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, artifacts = root / 'docs', root / 'derived'
            result, graphs = self.result(root), {'models': []}
            audit.write_outputs(result, graphs, output, artifacts, root)
            snapshots = {path: path.read_bytes() for directory in (output, artifacts) for path in directory.iterdir()}
            audit.write_outputs(result, graphs, output, artifacts, root)
            self.assertEqual(snapshots, {path: path.read_bytes() for path in snapshots})
            with self.assertRaisesRegex(ValueError, 'new output/version'):
                audit.write_outputs(result, {'models': ['changed']}, output, artifacts, root)
            self.assertEqual(snapshots, {path: path.read_bytes() for path in snapshots})

    def test_outputs_cannot_modify_checkpoint_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(ValueError, 'checkpoint bundles'):
                audit.write_outputs(self.result(root), {'models': []}, root / 'bundle/derived', root / 'graphs', root)
            self.assertFalse((root / 'bundle').exists())


if __name__ == '__main__':
    unittest.main()
