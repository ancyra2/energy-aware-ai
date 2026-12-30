"""Saved-record arithmetic and provenance fixtures; no hardware or fitting."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from energy_benchmark.benchmark.saved_results import condition_means, describe, inference_statistics, TARGETS

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import analyze_pi_v4_development as audit
from test_pi_v4_bridge_analysis import environment_fixture, inference_fixture


def runs_fixture(models=('fixture',)):
    return [{'model': model, 'batch_size': batch, 'repeat_index': repeat,
        'run_id': f'{i * 9 + j * 3 + repeat:032x}', 'checkpoint_sha256': f'{i + 1:064x}',
        'measured_images': 300, 'wall_clock_measured_duration_s': 3. * repeat,
        'estimated_energy_per_image_j': .1 * repeat, 'kernel': 'fixture-kernel',
        'parameter_count': i + 1, 'source_campaign': 'original8', 'source_summary': '/fixture/summary.json'}
        for i, model in enumerate(models) for j, batch in enumerate((1, 2, 4)) for repeat in (1, 2, 3)]


def campaign_fixture():
    schedule = [{'sequence_index': i + 1, 'model': f'm{i % 6}', 'batch_size': (1, 2, 4)[i // 6 % 3],
        'repeat_index': i // 18 + 1, 'round': i // 18 + 1} for i in range(54)]
    plan = {'config': {'fixture': True}, 'schedule': schedule}
    summary = {'schema_version': '1.0', 'result_type': 'nominal_energy_campaign', 'status': 'completed',
        'completed_run_count': 54, 'aborted_run_count': 0, 'unavailable_estimate_count': 0, 'not_run_count': 0,
        'reason': None, 'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time',
        'timing_uncertainty_s': None, 'local_physical_validation': False, **plan,
        'attempts': [{**r, 'status': 'completed'} for r in schedule]}
    return summary, plan, {'campaign_plan': plan}


def join_fixture():
    models = tuple(f'fixture-{i}' for i in range(17))
    runs = runs_fixture(models)
    names = ['ln_macs', 'batch_is_2']
    features = [{'condition_id': f'{model}:batch={batch}', 'model': model, 'batch_size': batch,
        'checkpoint_sha256': f'{i + 1:064x}', 'family_group': f'group-{i % 6}',
        'prediction_role': 'development', 'status': 'verified', 'ln_macs': float(i), 'batch_is_2': int(batch == 2)}
        for i, model in enumerate(models) for batch in (1, 2, 4)]
    return runs, features, models, names


class SavedMeansTests(unittest.TestCase):
    def test_equal_repeat_mean_and_sample_sd(self):
        result = describe([1., 2., 3.])
        self.assertEqual(result, {'values': [1., 2., 3.], 'mean': 2., 'sample_stddev': 1., 'cv_percent': 50.})

    def test_nonfinite_nonpositive_boolean_and_incomplete_values_rejected(self):
        for values in ([1., 2.], [1., 2., float('nan')], [1., 2., float('inf')], [0., 1., 2.], [True, 1., 2.], ['1', 1., 2.]):
            with self.subTest(values=values), self.assertRaises(ValueError): describe(values)

    def test_wall_ms_per_image_before_averaging_not_inverse_mean_throughput(self):
        runs = runs_fixture()
        result = condition_means(list(reversed(runs)), ('fixture',))[0]
        self.assertEqual(result[TARGETS[1]]['values'], [10., 20., 30.])
        self.assertEqual(result[TARGETS[1]]['mean'], 20.)
        self.assertNotAlmostEqual(result[TARGETS[1]]['mean'], 1000 / ((100 + 50 + 100 / 3) / 3))
        self.assertEqual(result['run_ids'], [f'{i:032x}' for i in (1, 2, 3)])

    def test_incomplete_duplicate_and_unknown_model_coverage_rejected(self):
        for change in ('missing', 'duplicate', 'unknown'):
            runs = runs_fixture()
            if change == 'missing': runs.pop()
            elif change == 'duplicate': runs[1] = copy.deepcopy(runs[0])
            else: runs[0]['model'] = 'other'
            with self.subTest(change=change), self.assertRaises(ValueError): condition_means(runs, ('fixture',))

    def test_denominators_run_ids_and_checkpoint_changes_rejected(self):
        for field, value in (('batch_size', True), ('repeat_index', True), ('measured_images', 299),
            ('measured_images', 300.), ('run_id', 'invalid'), ('checkpoint_sha256', 'e' * 64),
            ('estimated_energy_per_image_j', float('nan')), ('wall_clock_measured_duration_s', 0.)):
            runs = runs_fixture(); runs[0][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError): condition_means(runs, ('fixture',))
        runs = runs_fixture(); runs[3]['run_id'] = runs[0]['run_id']
        with self.assertRaisesRegex(ValueError, 'Duplicate saved run'): condition_means(runs, ('fixture',))

    def test_registered_models_must_be_unique(self):
        with self.assertRaisesRegex(ValueError, 'unique'): condition_means([], ('fixture', 'fixture'))

    def test_statistics_reconstructed_from_integer_clocks(self):
        value, _, _, _, _, window = inference_fixture()
        self.assertEqual(inference_statistics(value['batches'], window, 4), value['statistics'])

    def test_statistics_reject_malformed_actual_work(self):
        for change in ('count', 'partial_batch', 'float_clock', 'negative_transfer', 'bool_latency', 'short_window'):
            value, _, _, _, _, window = inference_fixture()
            if change == 'count': value['batches'].pop()
            elif change == 'partial_batch': value['batches'][0]['batch_size_actual'] = 3
            elif change == 'float_clock': window['window_start_ns'] = float(window['window_start_ns'])
            elif change == 'negative_transfer': value['batches'][0]['transfer_ns'] = -1
            elif change == 'bool_latency': value['batches'][0]['forward_latency_ns'] = True
            else: window['window_end_ns'] = window['window_start_ns'] + 1
            with self.subTest(change=change), self.assertRaises(ValueError): inference_statistics(value['batches'], window, 4)


class DevelopmentAuditTests(unittest.TestCase):
    def test_complete_registered_54_run_schedule(self):
        audit.validate_campaign(*campaign_fixture())

    def test_campaign_rejects_order_schema_status_and_qualification_changes(self):
        for change in ('order', 'count', 'aborted', 'physical', 'boolean_count', 'timing', 'config'):
            summary, plan, registration = campaign_fixture()
            summary = copy.deepcopy(summary)
            if change == 'order': summary['attempts'].reverse()
            elif change == 'count': summary['attempts'].pop()
            elif change == 'aborted': summary['attempts'][0]['status'] = 'aborted'
            elif change == 'physical': summary['local_physical_validation'] = True
            elif change == 'boolean_count': summary['aborted_run_count'] = False
            elif change == 'timing': summary['timing_mode'] = 'exact'
            else: summary['config']['fixture'] = False
            with self.subTest(change=change), self.assertRaises(ValueError): audit.validate_campaign(summary, plan, registration)

    def test_sidecar_requires_exact_manual_and_environment_provenance(self):
        registration = {'environment': environment_fixture(), 'acquisition_decision_sha256': 'd' * 64,
            'manual_context_sha256': 'e' * 64, 'owner_reported_hardware_context': {'cooler': 'fixture-owner-report'},
            'observer_preflight': {'fixture': True}}
        value = {'schema_version': '1.0', 'result_type': 'v4_development_pre_worker_environment',
            'status': 'verified_before_worker', 'registration_sha256': 'f' * 64,
            'acquisition_decision_sha256': 'd' * 64, 'outside_measured_interval': True,
            'applications_closed_operator_acknowledgement': True, 'application_process_state_verified': False,
            'manual_context_sha256': 'e' * 64, 'reason': None, 'current_environment': registration['environment'],
            'environment_comparison': audit.compare_environments(registration['environment'], registration['environment']),
            'owner_reported_hardware_context': registration['owner_reported_hardware_context'],
            'observer_preflight': registration['observer_preflight']}
        audit.validate_sidecar(value, registration, 'f' * 64)
        for field, changed in (('acquisition_decision_sha256', 'a' * 64), ('outside_measured_interval', False),
            ('applications_closed_operator_acknowledgement', False), ('application_process_state_verified', True)):
            invalid = copy.deepcopy(value); invalid[field] = changed
            with self.subTest(field=field), self.assertRaises(ValueError): audit.validate_sidecar(invalid, registration, 'f' * 64)
        invalid = copy.deepcopy(value); invalid['current_environment']['signature']['system']['kernel'] = 'changed'
        with self.assertRaises(ValueError): audit.validate_sidecar(invalid, registration, 'f' * 64)

    def test_inference_preserves_identity_panel_and_protocol(self):
        value, entry, env, binding, panel, window = inference_fixture()
        label = value['runtime_metadata']['config']['environment_label']
        static = {'checkpoint_sha256': 'd' * 64, 'parameter_count': 1000}
        audit.validate_inference(value, entry, static, env, binding, panel, window, label)
        for change in ('statistics', 'panel', 'checkpoint', 'label'):
            invalid = copy.deepcopy(value)
            if change == 'statistics': invalid['statistics']['overhead_percentage'] += 1
            elif change == 'panel': invalid['batches'][0]['sample_ids'].reverse()
            elif change == 'checkpoint': invalid['runtime_metadata']['checkpoint_sha256'] = 'a' * 64
            else: invalid['runtime_metadata']['config']['environment_label'] = 'different'
            with self.subTest(change=change), self.assertRaises(ValueError): audit.validate_inference(invalid, entry, static, env, binding, panel, window, label)

    def test_exact_51_row_join_keeps_all_153_repeat_labels(self):
        runs, features, models, names = join_fixture()
        features += [{'prediction_role': 'prospective', 'condition_id': 'forbidden'}]
        rows = audit.development_rows(runs, features, models, names)
        self.assertEqual(len(rows), 51)
        self.assertEqual(len({run_id for r in rows for run_id in r['run_ids']}), 153)
        self.assertEqual(rows[0][TARGETS[1]], 20.)
        self.assertNotIn('kernel_context_only', names)
        self.assertEqual(rows[0]['parameter_count_context_only'], 1)
        self.assertNotIn('forbidden', [r['condition_id'] for r in rows])

    def test_static_join_rejects_duplicate_identity_nonfinite_and_prospective_rows(self):
        for change in ('duplicate', 'sha', 'nonfinite', 'prospective'):
            runs, features, models, names = join_fixture()
            if change == 'duplicate': features.append(copy.deepcopy(features[0]))
            elif change == 'sha': features[0]['checkpoint_sha256'] = 'f' * 64
            elif change == 'nonfinite': features[0]['ln_macs'] = float('nan')
            else: features[0]['prediction_role'] = 'prospective'
            with self.subTest(change=change), self.assertRaises(ValueError): audit.development_rows(runs, features, models, names)

    def test_bridge_or_mixed_campaign_cannot_become_training_labels(self):
        for change in ('bridge', 'mixed_kernel', 'mixed_source'):
            runs, features, models, names = join_fixture()
            if change == 'bridge':
                for r in runs: r['source_campaign'] = 'bridge'
            elif change == 'mixed_kernel': runs[0]['kernel'] = 'different'
            else: runs[0]['source_summary'] = '/different/summary.json'
            with self.subTest(change=change), self.assertRaises(ValueError): audit.development_rows(runs, features, models, names)

    def test_optional_missing_boundary_data_stays_unavailable(self):
        self.assertEqual(audit.bounds([None, 57., 60.]), {'min': 57., 'max': 60., 'available_count': 2, 'unavailable_count': 1})
        self.assertEqual(audit.bounds([None]), {'min': None, 'max': None, 'available_count': 0, 'unavailable_count': 1})
        for value in (True, float('nan'), '58'):
            with self.subTest(value=value), self.assertRaises(ValueError): audit.bounds([value])

    def test_sources_pin_exact_parsed_bytes_and_reject_nonfinite_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); source = root / 'input.json'; source.write_text('{"fixture": 1}')
            checksum = hashlib.sha256(source.read_bytes()).hexdigest()
            store = audit.Sources(root, {'input.json': checksum})
            self.assertEqual(store.read(source), {'fixture': 1})
            source.write_text('{"fixture": 2}')
            with self.assertRaisesRegex(ValueError, 'Pinned source changed'): store.read(source)
            with self.assertRaises(ValueError): audit.Sources(root, {}).read(source, expected=checksum)
            source.write_text('{"fixture": NaN}')
            with self.assertRaisesRegex(ValueError, 'Nonfinite saved JSON'): audit.Sources(root, {}).read(source)

    def test_sources_cannot_escape_repository_or_attempt_folder(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); folder = root / 'attempt'; folder.mkdir(); source = root / 'input.json'; source.write_text('{}')
            store = audit.Sources(folder, {})
            with self.assertRaisesRegex(ValueError, 'Unsafe saved source'): store.read(source)
            with self.assertRaisesRegex(ValueError, 'Unsafe saved source'): audit.Sources(root, {}).read(source, inside=folder)

    def test_export_idempotent_and_existing_different_bytes_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); output = root / 'docs/analysis/fixture'
            rows = [{'fixture': [1, None]}]
            value = {'source_hashes': {}, 'new_runs': rows,
                'new_conditions': condition_means(runs_fixture(), ('fixture',)), 'development_rows': rows}
            with patch.object(audit, 'report_text', return_value='Fixture\n'):
                audit.write_outputs(value, output, root=root)
                first = {p.name: p.read_bytes() for p in output.iterdir()}
                audit.write_outputs(value, output, root=root)
                self.assertEqual(first, {p.name: p.read_bytes() for p in output.iterdir()})
                source = output / 'development.csv'; source.write_text('preserve')
                with self.assertRaisesRegex(ValueError, 'Existing analysis differs'): audit.write_outputs(value, output, root=root)
                self.assertEqual(source.read_text(), 'preserve')

    def test_export_cannot_target_raw_results_or_input_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for output, hashes in ((root / 'artifacts/results', {}),
                (root / 'docs/analysis/source', {'docs/analysis/source/input.json': 'a' * 64})):
                with self.subTest(output=output), self.assertRaises(ValueError): audit.write_outputs({'source_hashes': hashes}, output, root=root)

    def test_module_import_does_not_initialize_torch(self):
        code = "import sys; sys.path.insert(0,'scripts'); import analyze_pi_v4_development; assert 'torch' not in sys.modules and 'torchvision' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
