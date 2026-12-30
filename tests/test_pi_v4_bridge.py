"""Temporary-file/fake-worker bridge checks; no real observer or CNN execution."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import run_pi_v4_bridge as bridge


def fixture_plan(root: Path) -> dict:
    (root / bridge.SOURCE_CONFIG).parent.mkdir(parents=True, exist_ok=True)
    (root / bridge.SOURCE_CONFIG).write_text(yaml.safe_dump(bridge.FROZEN_SOURCE))
    binary, lock = root / 'fixture-observer', root / 'powerjoular.lock.json'
    binary.write_bytes(b'fixture only: never executed')
    lock.write_text('{}')
    paths = {key: str((root / bridge.SOURCE_CONFIG.parent / bridge.FROZEN_SOURCE[key]).resolve())
             for key in ('checkpoint_root', 'checkpoint_audit', 'manifest', 'binding', 'dataset_root', 'output_directory')}
    paths['checkpoint'] = str(Path(paths['checkpoint_root']) / bridge.MODELS[0] / 'best_checkpoint.pt')
    schedule = bridge.MultiModelBatchScenario((1, 2, 4), 40).plan(
        bridge.ImagePilotOptions(models=bridge.MODELS, repeats=3, panel_images=100, panel_cycles=3))
    return {'schema_version': '1.0', 'attempt_count': 27, 'schedule': schedule,
            'config': copy.deepcopy(bridge.FROZEN_CAMPAIGN), 'notice': 'Temporary fake-worker fixture',
            'base_plan': {'config': copy.deepcopy(bridge.FROZEN_RUN), 'paths': paths,
                'binary': str(binary), 'lock': {'binary_sha256': bridge.digest(binary), 'local_physical_validation': False},
                'input_hashes': {str(binary): bridge.digest(binary), str(lock): bridge.digest(lock)}}}


def fixture_record(root: Path, plan: dict) -> dict:
    record = {'campaign_plan': plan, 'environment': {'signature': {'kernel': 'fixture'},
                'signature_sha256': 'fixture'}, 'observer_preflight': {'board': 'fixture Pi5'},
                'manual_context_sha256': 'context-fixture', 'owner_reported_hardware_context': {'case': 'fixture'}}
    path = root / bridge.REGISTRATION
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return record


def fake_compare(expected, current):
    return {'matches': expected == current, 'differences': [] if expected == current else [
        {'field': 'kernel', 'expected': 'fixture', 'current': 'changed'}]}


def fake_worker(job_file: Path, timeout: float, *, module: str) -> None:
    """Write explicitly fake accounting records only under unittest temp roots."""
    job = json.loads(job_file.read_text())
    config = job['plan']['config']
    detail = job_file.parent / 'fixture-detail.json'
    detail.write_text(json.dumps({'statistics': {'measured_images': 300,
        'measured_batches': 300 // config['batch_size'], 'mean_latency_ms': 2.0,
        'pipeline_images_per_s': 100.0}}))
    (job_file.parent / 'outcome.json').write_text(json.dumps({'status': 'completed',
        'reason': None, 'summary_file': str(detail), 'run_id': job_file.parent.name,
        'metrics': {'estimated_energy_per_image_j': .1, 'estimated_total_energy_j': 30.0},
        'estimation_status': 'fixture_only', 'estimation_reason': None}))


class ConfigurationTests(unittest.TestCase):
    def test_new_config_files_match_fixed_settings(self) -> None:
        for path, expected in ((bridge.CONFIG, bridge.FROZEN_CAMPAIGN),
                               (bridge.BASE_CONFIG, bridge.FROZEN_RUN),
                               (bridge.SOURCE_CONFIG, bridge.FROZEN_SOURCE)):
            self.assertEqual(yaml.safe_load((ROOT / path).read_text()), expected)

    def test_exact_rotated_schedule_and_workload(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixture_plan(root)
            bridge.validate_plan(plan, root)
            self.assertEqual([row['model'] for row in plan['schedule'][:3]], list(bridge.MODELS))
            self.assertEqual([row['batch_size'] for row in plan['schedule'][:3]], [1, 2, 4])
            self.assertEqual(len({(row['model'], row['batch_size'], row['round']) for row in plan['schedule']}), 27)
            for corruption in ('reorder', 'warmup', 'cycles', 'threads', 'identity'):
                with self.subTest(corruption=corruption):
                    changed = copy.deepcopy(plan)
                    if corruption == 'reorder':
                        changed['schedule'].reverse()
                    elif corruption == 'identity':
                        changed['config']['models'][0] = 'resnet50'
                    else:
                        key, value = {'warmup': ('warmup_images', 41), 'cycles': ('panel_cycles', 4),
                                      'threads': ('threads', True)}[corruption]
                        changed['base_plan']['config'][key] = value
                    with self.assertRaises(ValueError):
                        bridge.validate_plan(changed, root)

    def baseline(self) -> tuple[dict, dict]:
        checkpoints = {model: model + '-fixture' for model in bridge.MODELS}
        rows = []
        serial = 0
        for model in bridge.MODELS:
            for batch in (1, 2, 4):
                values = [.1, .2, .3]
                mean, std = statistics.mean(values), statistics.stdev(values)
                ids = [f'{serial+i:032x}' for i in range(3)]
                serial += 3
                rows.append({'condition_id': f'{model}:batch={batch}', 'model': model, 'batch_size': batch,
                    'checkpoint_sha256': checkpoints[model], 'repeat_count': 3, 'run_ids': ids,
                    **{target: {'values': values, 'mean': mean, 'sample_stddev': std,
                       'cv_percent': 100 * std / mean} for target in bridge.TARGETS}})
        return {'schema_version': '1.0', 'result_type': 'pi_v4_environment_bridge_baseline', 'status': 'verified',
            'models': list(bridge.MODELS), 'conditions': rows, 'source_kind': 'model_estimate',
            'timing_mode': 'nominal_write_time', 'local_physical_validation': False,
            'new_cost_acquisition_performed': False}, checkpoints

    def test_baseline_retains_exact_nine_positive_three_repeat_conditions(self) -> None:
        baseline, checkpoints = self.baseline()
        bridge.validate_baseline(baseline, checkpoints)
        for corruption in ('missing', 'repeat', 'zero', 'mean', 'checkpoint'):
            with self.subTest(corruption=corruption):
                changed = copy.deepcopy(baseline)
                if corruption == 'missing':
                    changed['conditions'].pop()
                elif corruption == 'repeat':
                    changed['conditions'][1]['run_ids'] = changed['conditions'][0]['run_ids']
                elif corruption == 'checkpoint':
                    changed['conditions'][0]['checkpoint_sha256'] = 'changed'
                elif corruption == 'zero':
                    changed['conditions'][0][bridge.TARGETS[0]]['values'][0] = 0.0
                else:
                    changed['conditions'][0][bridge.TARGETS[1]]['mean'] += 1
                with self.assertRaises(ValueError):
                    bridge.validate_baseline(changed, checkpoints)

    def test_changed_pinned_input_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'input.json'
            path.write_text('{}')
            hashes = {'input.json': bridge.digest(path)}
            bridge.verify_hashes(root, hashes)
            path.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'Pinned input'):
                bridge.verify_hashes(root, hashes)

    def test_transitive_closure_normalizes_aliases_and_rejects_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / 'input.json'
            path.write_text('{}')
            checksum = bridge.digest(path)
            merged = bridge.normalized_hashes(root, {'input.json': checksum}, {str(path): checksum})
            self.assertEqual(merged, {'input.json': checksum})
            with self.assertRaisesRegex(ValueError, 'Conflicting'):
                bridge.normalized_hashes(root, merged, {str(path): 'a' * 64})

    def test_worker_verifies_every_pinned_file_without_repeating_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record(root, fixture_plan(root))
            sources = {'first.json': '{}', 'nested/second.json': '[]'}
            for name, content in sources.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            record['input_hashes'] = {name: bridge.digest(root / name) for name in sources}
            (root / bridge.REGISTRATION).write_text(json.dumps(record))
            with patch.object(bridge, 'readiness', side_effect=AssertionError('no repeated source chain')):
                self.assertEqual(bridge.check_worker_inputs(root), record)
                (root / 'nested/second.json').write_text('[1]')
                with self.assertRaisesRegex(ValueError, 'Pinned input changed'):
                    bridge.check_worker_inputs(root)

    def test_transitive_closure_rejects_a_symlink_outside_the_repository(self) -> None:
        with tempfile.TemporaryDirectory() as temporary, tempfile.TemporaryDirectory() as external:
            root, source = Path(temporary), Path(external) / 'external.json'
            source.write_text('{}')
            (root / 'alias.json').symlink_to(source)
            with self.assertRaisesRegex(ValueError, 'outside the repository'):
                bridge.normalized_hashes(root, {'alias.json': bridge.digest(source)})


class GateTests(unittest.TestCase):
    def test_passive_snapshot_calls_preflight_capture_and_pi_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            plan = fixture_plan(Path(temporary))
            snapshot = {'signature_sha256': 'fixture'}
            capture, validate, preflight = Mock(return_value=snapshot), Mock(), Mock(return_value={'board': 'fixture'})
            actual, checked = bridge.capture_snapshot(plan, capture=capture, validate=validate, preflight_check=preflight)
            self.assertEqual(actual, snapshot)
            validate.assert_called_once_with(snapshot, require_pi=True)
            self.assertEqual(checked, {'board': 'fixture'})
            self.assertEqual(capture.call_args.kwargs['observer_binary_sha256'], plan['base_plan']['lock']['binary_sha256'])

    def test_readonly_preflight_failure_stops_before_capture(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            plan = fixture_plan(Path(temporary))
            capture = Mock(side_effect=AssertionError('must not capture'))
            with self.assertRaisesRegex(ValueError, 'unavailable'):
                bridge.capture_snapshot(plan, capture=capture, validate=Mock(),
                    preflight_check=Mock(side_effect=ValueError('libc unavailable')))
            capture.assert_not_called()

    def test_all_twenty_seven_fake_workers_checked_and_sidecars_retained(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan, checker, launch = fixture_plan(root), Mock(), Mock(side_effect=fake_worker)
            record = fixture_record(root, plan)
            checker.return_value = record
            capture = Mock(return_value=(record['environment'], record['observer_preflight']))
            gated = bridge.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                checker=checker, snapshot_capture=capture, compare=fake_compare)
            result = bridge.campaign(plan, launch=gated)
            self.assertEqual(result['completed_run_count'], 27)
            self.assertEqual(result['not_run_count'], 0)
            self.assertEqual(checker.call_count, 27)
            self.assertEqual(capture.call_count, 27)
            self.assertEqual(launch.call_count, 27)
            sidecars = sorted(Path(result['summary_file']).parent.glob('attempt_*/bridge_environment.json'))
            self.assertEqual(len(sidecars), 27)
            self.assertTrue(all(json.loads(path.read_text())['outside_measured_interval'] for path in sidecars))

    def test_environment_failure_preserves_abort_and_all_remaining_not_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixture_plan(root)
            record = fixture_record(root, plan)
            launch = Mock(side_effect=AssertionError('no worker/observer may launch'))
            changed = {'signature': {'kernel': 'changed'}, 'signature_sha256': 'changed'}
            gated = bridge.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                checker=Mock(return_value=record), snapshot_capture=Mock(return_value=(changed, record['observer_preflight'])),
                compare=fake_compare)
            result = bridge.campaign(plan, launch=gated)
            self.assertEqual((result['aborted_run_count'], result['not_run_count']), (1, 26))
            self.assertEqual(result['status'], 'aborted')
            launch.assert_not_called()
            folder = Path(result['summary_file']).parent
            sidecar = json.loads((folder / 'attempt_001/bridge_environment.json').read_text())
            self.assertEqual(sidecar['status'], 'blocked')
            self.assertIn('kernel', sidecar['reason'])
            self.assertEqual(len(json.loads((folder / 'summary.json').read_text())['schedule']), 27)

    def test_input_change_before_next_worker_stops_without_retry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixture_plan(root)
            record = fixture_record(root, plan)
            checker = Mock(side_effect=[record, ValueError('pinned source changed')])
            launch = Mock(side_effect=fake_worker)
            gated = bridge.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                checker=checker, snapshot_capture=Mock(return_value=(record['environment'], record['observer_preflight'])),
                compare=fake_compare)
            result = bridge.campaign(plan, launch=gated)
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (1, 1, 25))
            self.assertEqual(launch.call_count, 1)

    def test_environment_change_after_success_preserves_first_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixture_plan(root)
            record = fixture_record(root, plan)
            changed = {'signature': {'kernel': 'changed'}, 'signature_sha256': 'changed'}
            capture = Mock(side_effect=[(record['environment'], record['observer_preflight']),
                                        (changed, record['observer_preflight'])])
            launch = Mock(side_effect=fake_worker)
            gated = bridge.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                checker=Mock(return_value=record), snapshot_capture=capture, compare=fake_compare)
            result = bridge.campaign(plan, launch=gated)
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (1, 1, 25))
            self.assertEqual(launch.call_count, 1)
            folder = Path(result['summary_file']).parent
            self.assertEqual(json.loads((folder / 'attempt_001/bridge_environment.json').read_text())['status'],
                             'verified_before_worker')
            self.assertEqual(json.loads((folder / 'attempt_002/bridge_environment.json').read_text())['status'], 'blocked')

    def test_registration_bytes_change_blocks_before_input_checks_or_worker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixture_plan(root)
            record = fixture_record(root, plan)
            checker, launch = Mock(), Mock()
            gated = bridge.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                checker=checker, snapshot_capture=Mock(), compare=fake_compare)
            with (root / bridge.REGISTRATION).open('a') as stream:
                stream.write(' ')
            result = bridge.campaign(plan, launch=gated)
            self.assertEqual((result['aborted_run_count'], result['not_run_count']), (1, 26))
            self.assertIn('Registration bytes changed', result['reason'])
            checker.assert_not_called()
            launch.assert_not_called()


class InvocationTests(unittest.TestCase):
    def test_acknowledgement_is_required_for_every_invocation(self) -> None:
        campaign = Mock(side_effect=AssertionError('must not launch'))
        with self.assertRaisesRegex(ValueError, 'fresh'):
            bridge.run_bridge(applications_closed=False, actual_campaign=campaign)
        campaign.assert_not_called()
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            bridge.main(['--run'])

    def test_default_mode_never_registers_or_runs_campaign(self) -> None:
        record = {'campaign_plan': {'schedule': []}, 'purpose': 'fixture',
                  'environment': {'signature_sha256': 'fixture'}, 'baseline_reference_sha256': 'fixture'}
        with patch.object(bridge, 'check', return_value=record):
            with patch.object(bridge, 'register', side_effect=AssertionError('no write')) as register:
                with patch.object(bridge, 'run_bridge', side_effect=AssertionError('no campaign')) as run:
                    output = io.StringIO()
                    with redirect_stdout(output):
                        self.assertEqual(bridge.main([]), 0)
                    self.assertFalse(json.loads(output.getvalue())['execution_performed'])
                    register.assert_not_called()
                    run.assert_not_called()

    def test_registration_mode_checks_plan_without_campaign_launch(self) -> None:
        record = {'campaign_plan': {'schedule': []}, 'purpose': 'fixture',
                  'environment': {'signature_sha256': 'fixture'}, 'baseline_reference_sha256': 'fixture'}
        with patch.object(bridge, 'check', return_value=record):
            with patch.object(bridge, 'register', return_value=record) as register:
                with patch.object(bridge, 'run_bridge', side_effect=AssertionError('no campaign')) as run:
                    with redirect_stdout(io.StringIO()):
                        self.assertEqual(bridge.main(['--register']), 0)
                    register.assert_called_once_with()
                    run.assert_not_called()

    def test_acknowledgement_without_run_is_invalid(self) -> None:
        with patch.object(bridge, 'check', side_effect=AssertionError('must not check')):
            with self.assertRaises(SystemExit):
                bridge.main(['--applications-closed'])

    def test_new_or_identical_registration_never_replaces_changed_file(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'registration.json'
            bridge.write_new_or_identical(path, {'fixture': 1})
            original = path.read_bytes()
            bridge.write_new_or_identical(path, {'fixture': 1})
            with self.assertRaises(ValueError):
                bridge.write_new_or_identical(path, {'fixture': 2})
            self.assertEqual(path.read_bytes(), original)

    def test_import_does_not_import_torch_or_start_a_worker(self) -> None:
        code = "import sys; sys.path.insert(0, 'scripts'); import run_pi_v4_bridge; assert 'torch' not in sys.modules; assert 'torchvision' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, capture_output=True, text=True)


if __name__ == '__main__':
    unittest.main()
