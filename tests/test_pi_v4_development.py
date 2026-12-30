"""Development-stage fixtures and fake workers only; no model/observer launch."""
from __future__ import annotations

from contextlib import redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
with patch.object(sys, 'path', [str(ROOT / 'scripts'), *sys.path]):
    import run_pi_v4_development as stage
import test_pi_v4_bridge as bridge_fixtures
from test_pi_v4_bridge_analysis import environment_fixture


def fixture_plan(root: Path) -> dict:
    plan = bridge_fixtures.fixture_plan(root)
    (root / stage.SOURCE_CONFIG).write_text(yaml.safe_dump(stage.FROZEN_SOURCE))
    plan['config'] = copy.deepcopy(stage.FROZEN_CAMPAIGN)
    plan['base_plan']['config'] = copy.deepcopy(stage.FROZEN_RUN)
    paths = plan['base_plan']['paths']
    for key in ('checkpoint_root', 'checkpoint_audit', 'manifest', 'binding', 'dataset_root', 'output_directory'):
        paths[key] = str((root / stage.SOURCE_CONFIG.parent / stage.FROZEN_SOURCE[key]).resolve())
    paths['checkpoint'] = str(Path(paths['checkpoint_root']) / stage.MODELS[0] / 'best_checkpoint.pt')
    plan['schedule'] = stage.bridge.MultiModelBatchScenario((1, 2, 4), 40).plan(
        stage.bridge.ImagePilotOptions(models=stage.MODELS, repeats=3, panel_images=100, panel_cycles=3))
    plan['attempt_count'] = 54
    return plan


def fixture_record(root: Path, plan: dict) -> dict:
    record = {'schema_version': '1.0', 'result_type': 'pi_v4_development_cost_registration',
        'protocol_id': stage.PROTOCOL,
        'status': 'registered_before_development_costs', 'execution_performed': False,
        'development_execution_enabled': True, 'prospective_execution_enabled': False, 'fitting_enabled': False,
        'campaign_plan': plan, 'environment': environment_fixture(), 'observer_preflight': {'fixture': True},
        'acquisition_decision_sha256': 'fixture-ack', 'manual_context_sha256': 'fixture-context',
        'owner_reported_hardware_context': {'ambient': None}}
    path = root / stage.REGISTRATION
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return record


def review_fixture():
    baseline, _ = bridge_fixtures.ConfigurationTests().baseline()
    runs = []
    for condition in baseline['conditions']:
        for repeat, energy in enumerate(condition[stage.bridge.TARGETS[0]]['values'], 1):
            energy_factor = 1.2 if (condition['model'], condition['batch_size']) in (('resnet18', 4), ('convnext_tiny', 2)) else 1.
            time_factor = 1.2 if (condition['model'], condition['batch_size']) == ('resnet18', 4) else 1.
            runs.append({'model': condition['model'], 'batch_size': condition['batch_size'], 'repeat_index': repeat,
                'run_id': f'{len(runs) + 100:032x}', 'checkpoint_sha256': condition['checkpoint_sha256'],
                'measured_images': 300, 'estimated_energy_per_image_j': energy * energy_factor,
                'wall_clock_measured_duration_s': energy * time_factor * 300 / 1000})
    conditions = stage.conditions_from_runs(runs)
    compared = stage.compare_conditions(baseline['conditions'], conditions)
    ids = sorted({row['condition_id'] for row in compared['comparisons'] if row['review_flag']})
    analysis = {'schema_version': '1.0', 'result_type': 'pi_v4_environment_bridge_analysis',
        'status': 'verified_review_required', 'historical_conditions': baseline['conditions'], 'conditions': conditions,
        'comparison': compared, 'runs': runs, 'flagged_condition_ids': ids,
        'counts': {'runs': 27, 'conditions': 9, 'architectures': 3, 'flagged_conditions': 2, 'flagged_target_comparisons': 3},
        'environment': environment_fixture(), 'historical_kernel': 'fixture-old-kernel',
        **{key: False for key in ('local_physical_validation', 'fitting_performed', 'new_collection_performed',
            'correction_performed', 'automatic_pooling_authorized', 'development_execution_enabled', 'prospective_execution_enabled')}}
    proof = {'result_type': 'pi_v4_bridge_analysis_verification', 'status': 'verified_with_documented_review_flags',
             'tests': {'status': 'passed'}}
    return analysis, proof, baseline, {'environment': analysis['environment']}


class DevelopmentPlanTests(unittest.TestCase):
    def test_config_files_match_registered_protocol(self):
        for path, expected in ((stage.CONFIG, stage.FROZEN_CAMPAIGN), (stage.BASE_CONFIG, stage.FROZEN_RUN),
                               (stage.SOURCE_CONFIG, stage.FROZEN_SOURCE)):
            self.assertEqual(yaml.safe_load((ROOT / path).read_text()), expected)

    def test_all_six_models_every_batch_once_per_round(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixture_plan(root)
            stage.validate_plan(plan, root)
            self.assertEqual(plan['attempt_count'], 54)
            for round_ in (1, 2, 3):
                entries = [row for row in plan['schedule'] if row['round'] == round_]
                self.assertEqual(len(entries), 18)
                self.assertEqual({(row['model'], row['batch_size']) for row in entries},
                                 {(m, b) for m in stage.MODELS for b in (1, 2, 4)})

    def test_prospective_old_model_reordering_and_parameter_changes_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            plan = fixture_plan(root)
            for change in ('alexnet', 'resnet18', 'order', 'warmup', 'count'):
                value = copy.deepcopy(plan)
                if change in ('alexnet', 'resnet18'): value['config']['models'][0] = change
                elif change == 'order': value['schedule'].reverse()
                elif change == 'warmup': value['base_plan']['config']['warmup_images'] = 80
                else: value['attempt_count'] = True
                with self.subTest(change=change), self.assertRaises(ValueError):
                    stage.validate_plan(value, root)

    def test_workload_accounting_and_observer_settings_are_retained(self):
        changed_keys = {'protocol_id', 'source_config', 'model', 'environment_label'}
        self.assertEqual({k: v for k, v in stage.FROZEN_RUN.items() if k not in changed_keys},
                         {k: v for k, v in stage.bridge.FROZEN_RUN.items() if k not in changed_keys})

    def test_review_carries_all_three_actual_flags(self):
        analysis, proof, baseline, record = review_fixture()
        flags = stage.validate_review(analysis, proof, baseline, record)
        self.assertEqual(len(flags), 3)
        self.assertEqual({row['condition_id'] for row in flags}, {'resnet18:batch=4', 'convnext_tiny:batch=2'})

    def test_review_cannot_silently_correct_pool_or_clear_flags(self):
        for change in ('correction_performed', 'automatic_pooling_authorized', 'flags', 'mean', 'environment'):
            analysis, proof, baseline, record = review_fixture()
            if change in ('correction_performed', 'automatic_pooling_authorized'): analysis[change] = True
            elif change == 'flags': analysis['flagged_condition_ids'] = []
            elif change == 'mean': analysis['conditions'][0][stage.bridge.TARGETS[0]]['mean'] += .1
            else: record = {'environment': {}}
            with self.subTest(change=change), self.assertRaises(ValueError):
                stage.validate_review(analysis, proof, baseline, record)

    def test_decision_links_review_and_keeps_existing_dataset_and_test_roles(self):
        analysis, proof, baseline, record = review_fixture()
        flags = stage.validate_review(analysis, proof, baseline, record)
        decision = stage.decision_record(analysis, flags, 'a' * 64, 'b' * 64)
        self.assertEqual(decision['acknowledged_flagged_comparisons'], flags)
        self.assertEqual(decision['bridge_analysis_sha256'], 'a' * 64)
        self.assertEqual(decision['development_definition']['condition_means'], 51)
        self.assertEqual(decision['collection_scope']['attempts'], 54)
        self.assertFalse(decision['bridge_training_rows'])
        self.assertFalse(decision['prospective_execution_enabled'])
        self.assertFalse(decision['fitting_enabled'])


class DevelopmentGateTests(unittest.TestCase):
    def test_fifty_four_fake_workers_each_have_a_verified_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record(root, fixture_plan(root))
            check, launch = Mock(return_value=record), Mock(side_effect=bridge_fixtures.fake_worker)
            capture = Mock(return_value=(record['environment'], record['observer_preflight']))
            guarded = stage.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                                           checker=check, snapshot_capture=capture)
            result = stage.bridge.campaign(record['campaign_plan'], launch=guarded)
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (54, 0, 0))
            self.assertEqual((check.call_count, capture.call_count, launch.call_count), (54, 54, 54))
            sidecars = list(Path(result['summary_file']).parent.glob('attempt_*/development_environment.json'))
            self.assertEqual(len(sidecars), 54)
            for path in sidecars:
                value = json.loads(path.read_text())
                self.assertEqual(value['status'], 'verified_before_worker')
                self.assertEqual(value['acquisition_decision_sha256'], 'fixture-ack')
                self.assertTrue(value['outside_measured_interval'])

    def test_environment_change_after_one_run_stops_and_preserves_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record(root, fixture_plan(root))
            changed = copy.deepcopy(record['environment'])
            changed['signature']['system']['kernel'] = 'different-fixture-kernel'
            changed['signature_sha256'] = hashlib.sha256(json.dumps(changed['signature'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            launch = Mock(side_effect=bridge_fixtures.fake_worker)
            capture = Mock(side_effect=[(record['environment'], record['observer_preflight']), (changed, record['observer_preflight'])])
            guarded = stage.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                                           checker=Mock(return_value=record), snapshot_capture=capture)
            result = stage.bridge.campaign(record['campaign_plan'], launch=guarded)
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (1, 1, 52))
            self.assertIn('system.kernel', result['reason'])
            self.assertEqual(launch.call_count, 1)

    def test_changed_registration_blocks_before_checker_or_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record(root, fixture_plan(root))
            check, launch = Mock(), Mock()
            guarded = stage.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                                           checker=check, snapshot_capture=Mock())
            with (root / stage.REGISTRATION).open('a') as stream: stream.write(' ')
            result = stage.bridge.campaign(record['campaign_plan'], launch=guarded)
            self.assertEqual((result['aborted_run_count'], result['not_run_count']), (1, 53))
            check.assert_not_called(); launch.assert_not_called()

    def test_forged_prospective_job_is_rejected_before_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record(root, fixture_plan(root))
            job = root / 'attempt_001/job.json'; job.parent.mkdir()
            forged = copy.deepcopy(record['campaign_plan']['base_plan'])
            forged['config']['model'] = 'alexnet'
            job.write_text(json.dumps({'plan': forged, 'first_attempt': True}))
            capture, launch = Mock(), Mock()
            guarded = stage.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                                           checker=Mock(return_value=record), snapshot_capture=capture)
            with self.assertRaisesRegex(ValueError, 'actual scheduled worker job'):
                guarded(job, 1800, module='fixture')
            capture.assert_not_called(); launch.assert_not_called()

    def test_pinned_input_change_stops_after_success_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record(root, fixture_plan(root))
            launch = Mock(side_effect=bridge_fixtures.fake_worker)
            guarded = stage.guarded_launch(record, root, applications_closed=True, actual_launch=launch,
                checker=Mock(side_effect=[record, ValueError('pinned checkpoint changed')]),
                snapshot_capture=Mock(return_value=(record['environment'], record['observer_preflight'])))
            result = stage.bridge.campaign(record['campaign_plan'], launch=guarded)
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (1, 1, 52))
            self.assertEqual(launch.call_count, 1)

    def test_registration_cannot_enable_test_costs_or_fitting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            record = fixture_record(root, fixture_plan(root))
            stage.validate_registration(record)
            for key, value in [('prospective_execution_enabled', True), ('fitting_enabled', True), ('protocol_id', 'wrong-stage')]:
                changed = dict(record, **{key: value})
                with self.subTest(key=key), self.assertRaises(ValueError): stage.validate_registration(changed)


class DevelopmentInvocationTests(unittest.TestCase):
    def test_run_requires_fresh_acknowledgement(self):
        campaign = Mock()
        with self.assertRaisesRegex(ValueError, 'fresh'):
            stage.run_development(applications_closed=False, actual_campaign=campaign)
        campaign.assert_not_called()
        with self.assertRaises(SystemExit): stage.main(['--run'])

    def test_default_mode_never_registers_or_runs(self):
        record = {'campaign_plan': {'schedule': []}}
        with patch.object(stage, 'check', return_value=record):
            with patch.object(stage, 'register', side_effect=AssertionError('no register')):
                with patch.object(stage, 'run_development', side_effect=AssertionError('no campaign')):
                    stream = io.StringIO()
                    with redirect_stdout(stream): self.assertEqual(stage.main([]), 0)
                    self.assertFalse(json.loads(stream.getvalue())['execution_performed'])

    def test_register_mode_never_launches(self):
        with patch.object(stage, 'check', return_value={'campaign_plan': {'schedule': []}}):
            with patch.object(stage, 'register', return_value={}) as register:
                with patch.object(stage, 'run_development', side_effect=AssertionError('no campaign')):
                    with redirect_stdout(io.StringIO()): self.assertEqual(stage.main(['--register']), 0)
                    register.assert_called_once_with()

    def test_cli_exposes_no_model_or_prospective_override(self):
        for arguments in (['--model', 'alexnet'], ['--prospective'], ['--applications-closed']):
            with self.subTest(arguments=arguments), self.assertRaises(SystemExit): stage.main(arguments)

    def test_import_does_not_initialize_frameworks(self):
        code = "import sys; sys.path.insert(0,'scripts'); import run_pi_v4_development; assert 'torch' not in sys.modules and 'torchvision' not in sys.modules"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
