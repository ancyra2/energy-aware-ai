"""Saved-record fixtures; no real checkpoint, dataset, sensor or observer."""
from __future__ import annotations

import copy
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import analyze_pi_v4_bridge as audit
from test_pi_v4_bridge import fixture_plan


def environment_fixture() -> dict:
    signature = {'system': {'os': 'fixture OS', 'os_version': 'fixture version', 'kernel': 'fixture kernel',
        'architecture': 'aarch64', 'cpu_model': 'Cortex-A76', 'logical_cpu_count': 4, 'physical_core_count': 4,
        'python_version': 'fixture Python'}, 'dependencies': {'torch': 'fixture', 'torchvision': 'fixture',
        'numpy': 'fixture', 'Pillow': 'fixture', 'PyYAML': 'fixture'},
        'python_executable': {'requested_path': str(Path.cwd().anchor + 'synthetic-fixture/python'), 'resolved_path': str(Path.cwd().anchor + 'synthetic-fixture/python-real'), 'sha256': 'a' * 64},
        'online_cpu_ids': [0, 1, 2, 3], 'cpu_governors': {f'cpu{i}': 'ondemand' for i in range(4)},
        'board_model': 'Raspberry Pi 5 Model B fixture', 'libc': 'glibc 2.43',
        'observer': {'binary_sha256': 'b' * 64, 'lock_sha256': 'c' * 64}}
    return {'schema_version': '1.0', 'result_type': 'readonly_environment_snapshot', 'signature': signature,
        'signature_sha256': hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        'unavailable_reasons': {}}


def inference_fixture():
    batch, forwards, duration = 4, 75, 750_000_000
    panel = [f'fixture-image-{i}' for i in range(100)]
    batches = [{'iteration': i + 1, 'sample_ids': (panel * 3)[i * batch:(i + 1) * batch],
        'batch_size_actual': batch, 'preparation_ns': 1_000_000, 'transfer_ns': 1_000_000,
        'forward_latency_ns': 5_000_000} for i in range(forwards)]
    stats = asdict(audit.summarize(tuple(row['forward_latency_ns'] for row in batches), duration, 1))
    stats.pop('throughput_inferences_per_s')
    stats.pop('throughput_samples_per_s')
    stats.update(measured_images=300, measured_batches=75, pipeline_batches_per_s=100., pipeline_images_per_s=400.,
        forward_batches_per_s=200., forward_images_per_s=800., preparation_duration_s=.075, transfer_duration_s=.075)
    environment = environment_fixture()['signature']
    runtime = {'model_name': 'resnet18', 'checkpoint_sha256': 'd' * 64, 'parameter_count': 1000,
        'system': environment['system'], 'torch_version': 'fixture', 'torchvision_version': 'fixture', 'pillow_version': 'fixture',
        'device': 'cpu', 'device_name': 'cpu', 'dtype': 'float32', 'autocast': False, 'torch_num_threads': 4,
        'config': {'batch_size': 4, 'warmup': 10, 'iterations': 75, 'threads': 4, 'device': 'cpu',
                   'environment_label': audit.bridge.PROTOCOL}, 'input_shape_requested': [4, 3, 224, 224]}
    binding = {'manifest_sha256': 'e' * 64, 'assignment_sha256': 'f' * 64, 'split_sha256': 'a' * 64}
    inference = {'runtime_metadata': runtime, 'statistics': stats, 'batches': batches,
        'dataset': {**binding, 'panel_sample_ids': panel, 'test_images': 4050, 'panel_images': 100,
                    'unique_measured_images': 100, 'completed_panel_cycles': 3},
        'preprocessing': {'resize': [224, 224], 'interpolation': 'bilinear', 'antialias': True, 'crop': None,
                          'mean': [.485, .456, .406], 'std': [.229, .224, .225], 'input': 'PIL RGB -> float32 CHW / 255'}}
    window = {'window_start_ns': 1_000_000_000, 'window_end_ns': 1_000_000_000 + duration,
              'measured_images': 300, 'measured_batches': 75}
    return inference, {'model': 'resnet18', 'batch_size': batch}, environment, binding, panel, window


def thermal_fixture():
    rows = [{'phase': phase, 'snapshot': {'cpu_temperature_c': temperature, 'timestamp_monotonic_s': i + 1,
        'cpu_governor': 'ondemand', 'cpu_frequency_hz': None, 'cpu_utilization_percent': None,
        'ram_usage_percent': None, 'throttled': None}} for i, (phase, temperature) in
        enumerate(zip(audit.PHASES, (60., 57., 65., 70.)))]
    admission = {'cooldown_threshold_met': True, 'timed_out': False, 'cooldown_threshold_c': 58,
                 'cooldown_duration_actual_s': 10.}
    detail = {'cooldown_admission': {'record': admission}, 'settling_actual_s': 10.,
        'thermal_boundaries': {'post_settling_telemetry': rows[1],
            'post_settling_wait': {'policy': 'bounded_wait', 'threshold_met': True, 'admission_total_s': 20.}}}
    return detail, {'cooldown': admission, 'telemetry': rows}


class BridgeAnalysisTests(unittest.TestCase):
    def test_campaign_accepts_exact_complete_schedule(self):
        with tempfile.TemporaryDirectory() as temporary:
            plan = fixture_plan(Path(temporary))
            summary = {'schema_version': '1.0', 'result_type': 'nominal_energy_campaign', 'status': 'completed',
                'completed_run_count': 27, 'aborted_run_count': 0, 'unavailable_estimate_count': 0, 'not_run_count': 0,
                'source_kind': 'model_estimate', 'timing_mode': 'nominal_write_time', 'timing_uncertainty_s': None,
                'local_physical_validation': False, 'reason': None, 'config': plan['config'], 'schedule': plan['schedule'],
                'attempts': [{**row, 'status': 'completed', 'run_id': f"{row['sequence_index']:032x}"} for row in plan['schedule']]}
            audit.validate_campaign(summary, plan, {'campaign_plan': plan})
            for corruption in ('partial', 'order', 'duplicate', 'physical', 'count_type'):
                changed = copy.deepcopy(summary)
                if corruption == 'partial': changed['attempts'].pop()
                elif corruption == 'order': changed['attempts'].reverse()
                elif corruption == 'duplicate': changed['attempts'][1]['run_id'] = changed['attempts'][0]['run_id']
                elif corruption == 'physical': changed['local_physical_validation'] = True
                else: changed['aborted_run_count'] = False
                with self.subTest(corruption=corruption), self.assertRaises(ValueError):
                    audit.validate_campaign(changed, plan, {'campaign_plan': plan})

    def test_sidecar_validates_registered_environment_and_manual_acknowledgement(self):
        snapshot = environment_fixture()
        registration = {'environment': snapshot, 'manual_context_sha256': 'fixture',
            'owner_reported_hardware_context': {'ambient': None}, 'observer_preflight': {'fixture': True}}
        document = {'schema_version': '1.0', 'result_type': 'v4_bridge_pre_worker_environment',
            'status': 'verified_before_worker', 'registration_sha256': 'registered', 'outside_measured_interval': True,
            'applications_closed_operator_acknowledgement': True, 'application_process_state_verified': False,
            'manual_context_sha256': 'fixture', 'reason': None, 'owner_reported_hardware_context': {'ambient': None},
            'current_environment': snapshot, 'observer_preflight': {'fixture': True},
            'environment_comparison': audit.compare_environments(snapshot, snapshot)}
        audit.validate_sidecar(document, registration, 'registered')
        for key, value in [('outside_measured_interval', False), ('applications_closed_operator_acknowledgement', False),
                           ('application_process_state_verified', True), ('registration_sha256', 'other')]:
            changed = copy.deepcopy(document)
            changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.validate_sidecar(changed, registration, 'registered')

    def test_sidecar_rejects_altered_signature(self):
        snapshot = environment_fixture()
        changed = copy.deepcopy(snapshot)
        changed['signature']['system']['kernel'] = 'changed'
        with self.assertRaises(ValueError):
            audit.assert_environment_unchanged(snapshot, changed)

    def test_inference_recomputes_batch_four_statistics(self):
        inference, entry, env, binding, panel, window = inference_fixture()
        audit.validate_inference(inference, entry, 'd' * 64, 1000, env, binding, panel, window)
        self.assertEqual(inference['statistics']['measured_images'], 300)

    def test_inference_rejects_saved_statistic_corruption(self):
        inference, entry, env, binding, panel, window = inference_fixture()
        inference['statistics']['mean_latency_ms'] += .1
        with self.assertRaisesRegex(ValueError, 'recomputed saved statistics'):
            audit.validate_inference(inference, entry, 'd' * 64, 1000, env, binding, panel, window)

    def test_inference_rejects_panel_reordering(self):
        inference, entry, env, binding, panel, window = inference_fixture()
        inference['batches'][0]['sample_ids'].reverse()
        with self.assertRaisesRegex(ValueError, 'actual measured panel order'):
            audit.validate_inference(inference, entry, 'd' * 64, 1000, env, binding, panel, window)

    def test_inference_rejects_checkpoint_preprocessing_and_thread_changes(self):
        for change in ('checkpoint', 'preprocessing', 'threads'):
            inference, entry, env, binding, panel, window = inference_fixture()
            if change == 'checkpoint': inference['runtime_metadata']['checkpoint_sha256'] = 'other'
            elif change == 'preprocessing': inference['preprocessing']['crop'] = 224
            else: inference['runtime_metadata']['torch_num_threads'] = 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                audit.validate_inference(inference, entry, 'd' * 64, 1000, env, binding, panel, window)

    def test_thermal_admission_keeps_unavailable_optional_observations(self):
        detail, inference = thermal_fixture()
        values = audit.validate_thermal(detail, inference, 2)
        self.assertEqual(values['temperature_after_measured_c'], 70.)
        self.assertEqual(values['boundary_throttling'], [None] * 4)
        self.assertEqual(values['actual_cooldown_duration_s'], 10.)

    def test_thermal_missing_or_hot_admission_fails_closed(self):
        for value in (None, 58.01, True, float('nan')):
            detail, inference = thermal_fixture()
            inference['telemetry'][1]['snapshot']['cpu_temperature_c'] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                audit.validate_thermal(detail, inference, 2)

    def test_first_attempt_cooldown_exception_remains_explicit(self):
        detail, inference = thermal_fixture()
        detail['cooldown_admission']['record']['cooldown_duration_actual_s'] = 0.
        audit.validate_thermal(detail, inference, 1)
        with self.assertRaisesRegex(ValueError, 'Cooldown minimum'):
            audit.validate_thermal(detail, inference, 2)

    def test_thermal_phase_reordering_is_rejected(self):
        detail, inference = thermal_fixture()
        inference['telemetry'].reverse()
        with self.assertRaisesRegex(ValueError, 'telemetry phase order'):
            audit.validate_thermal(detail, inference, 1)

    def test_campaign_csv_missing_columns_and_changed_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'summary.csv'
            values = {key: None for key in audit.CAMPAIGN_CSV_FIELDS}
            values.update(model='fixture-model', run_id='fixture-run', sequence_index=1, estimated_energy_per_image_j=.1)
            attempt = {**values, 'statistics': {}, 'metrics': {}}
            def write(fields, row):
                with path.open('w', newline='') as stream:
                    writer = csv.DictWriter(stream, fieldnames=fields)
                    writer.writeheader(); writer.writerow({key: row[key] for key in fields})
            write(audit.CAMPAIGN_CSV_FIELDS, values)
            audit.validate_campaign_csv(path, [attempt])
            write(['model'], values)
            with self.assertRaisesRegex(ValueError, 'columns'):
                audit.validate_campaign_csv(path, [attempt])
            write(audit.CAMPAIGN_CSV_FIELDS, {**values, 'estimated_energy_per_image_j': .2})
            with self.assertRaisesRegex(ValueError, 'CSV'):
                audit.validate_campaign_csv(path, [attempt])

    def test_export_is_idempotent_and_preserves_changed_existing_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / 'docs/analysis/fixture'
            result = {'source_hashes': {}, 'runs': [{'fixture': [1, None]}],
                      'comparison': {'comparisons': [{'fixture': [2, 3]}]}}
            with patch.object(audit, 'report_text', return_value='Fixture report\n'):
                audit.write_outputs(result, output, root=root)
                audit.write_outputs(result, output, root=root)
                path = output / 'runs.csv'
                path.write_text('preserve these different bytes')
                with self.assertRaisesRegex(ValueError, 'Existing analysis differs'):
                    audit.write_outputs(result, output, root=root)
                self.assertEqual(path.read_text(), 'preserve these different bytes')

    def test_export_cannot_target_raw_or_input_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(ValueError):
                audit.write_outputs({'source_hashes': {}}, root / 'artifacts/results/raw', root=root)
            source = root / 'docs/analysis/existing/input.json'
            with self.assertRaises(ValueError):
                audit.write_outputs({'source_hashes': {str(source): 'fixture'}}, source.parent, root=root)

    def test_import_does_not_initialize_frameworks(self):
        code = "import sys; sys.path.insert(0,'scripts'); import analyze_pi_v4_bridge; assert 'torch' not in sys.modules and 'torchvision' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
