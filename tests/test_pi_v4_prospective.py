"""Frozen forecast gates and one-shot fake campaigns; no real host/CNN/observer."""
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
    import run_pi_v4_prospective as stage
import test_pi_v4_bridge as fixtures
from test_pi_v4_bridge_analysis import environment_fixture


def fixture_plan(root: Path) -> dict:
    plan = fixtures.fixture_plan(root)
    (root / stage.SOURCE_CONFIG).write_text(yaml.safe_dump(stage.FROZEN_SOURCE))
    plan['config'] = copy.deepcopy(stage.FROZEN_CAMPAIGN)
    plan['base_plan']['config'] = copy.deepcopy(stage.FROZEN_RUN)
    paths = plan['base_plan']['paths']
    for key in ('checkpoint_root', 'checkpoint_audit', 'manifest', 'binding', 'dataset_root', 'output_directory'):
        paths[key] = str((root / stage.SOURCE_CONFIG.parent / stage.FROZEN_SOURCE[key]).resolve())
    paths['checkpoint'] = str(Path(paths['checkpoint_root']) / stage.MODELS[0] / 'best_checkpoint.pt')
    plan['schedule'] = stage.bridge.MultiModelBatchScenario((1, 2, 4), 40).plan(
        stage.bridge.ImagePilotOptions(models=stage.MODELS, repeats=3, panel_images=100, panel_cycles=3))
    plan['attempt_count'] = 27
    return plan


def fixture_record(root: Path, plan: dict) -> dict:
    record = {'schema_version': '1.0', 'result_type': 'pi_v4_prospective_cost_registration', 'protocol_id': stage.PROTOCOL,
        'status': 'registered_before_prospective_costs', 'execution_performed': False, 'prospective_execution_enabled': True,
        'development_execution_enabled': False, 'fitting_enabled': False, 'local_physical_validation': False,
        'prediction_seal_sha256': stage.SEAL_SHA256, 'prediction_verification_sha256': stage.PROOF_SHA256,
        'final_model_sha256': 'a' * 64, 'prospective_predictions_sha256': 'b' * 64,
        'campaign_plan': plan, 'environment': environment_fixture(), 'observer_preflight': {'fixture': True},
        'manual_context_sha256': 'fixture-context', 'owner_reported_hardware_context': {'ambient': None}, 'input_hashes': {}}
    path = root / stage.REGISTRATION; path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(record))
    return record


def prediction_fixture():
    static = {'models': [{'model': name, 'family_group': f'family-{i}', 'checkpoint_sha256': f'{i + 1:064x}'} for i, name in enumerate(stage.MODELS)]}
    seal = {'schema_version': '4.0', 'status': 'locked_before_cost_tests', 'files': {str(stage.FINAL): 'a' * 64}}
    final = {'schema_version': '4.0', 'status': 'locked', 'prospective_cost_labels_loaded': False, 'local_physical_validation': False,
        'training_context': {'training_condition_ids': [f'fixture-{i}' for i in range(51)], 'training_model_names': ['development-fixture']},
        'training_run_ids': [f'{i:032x}' for i in range(153)]}
    rows = [{'model': name, 'batch_size': batch, 'condition_id': f'{name}:batch={batch}', 'target': target, 'method': method,
        'checkpoint_sha256': f'{i + 1:064x}', 'family_group': f'family-{i}', 'actual': None,
        'predicted': -1. if method == 'expanded_v3_reference' else 1., 'nonpositive_prediction': method == 'expanded_v3_reference'}
        for i, name in enumerate(stage.MODELS) for batch in (1, 2, 4) for target in stage.TARGETS for method in stage.METHODS]
    forecast = {'schema_version': '4.0', 'status': 'sealed_before_prospective_cost_collection', 'final_model_sha256': 'a' * 64,
        'actual_cost_labels_loaded': False, 'numeric_cnn_inference_performed': False, 'cost_collection_enabled': False,
        'local_physical_validation': False, 'predictions': rows}
    proof = {'status': 'verified', 'prediction_seal_sha256': stage.SEAL_SHA256, 'tests': {'status': 'passed'}}
    return seal, final, forecast, proof, static


def guarded(root: Path, record: dict, **kwargs):
    claim = stage.claim_launch(root, record)
    return stage.guarded_launch(record, root, claim_sha256=claim, checker=kwargs.pop('checker', Mock(return_value=record)),
        snapshot_capture=kwargs.pop('snapshot_capture', Mock(return_value=(record['environment'], record['observer_preflight']))),
        actual_launch=kwargs.pop('actual_launch', fixtures.fake_worker), **kwargs)


class ProspectivePlanTests(unittest.TestCase):
    def test_config_files_and_workload_match_fixed_protocol(self):
        for path, expected in ((stage.CONFIG, stage.FROZEN_CAMPAIGN), (stage.BASE_CONFIG, stage.FROZEN_RUN), (stage.SOURCE_CONFIG, stage.FROZEN_SOURCE)):
            self.assertEqual(yaml.safe_load((ROOT / path).read_text()), expected)
        renamed = {'protocol_id', 'source_config', 'model', 'environment_label'}
        self.assertEqual({k: v for k, v in stage.FROZEN_RUN.items() if k not in renamed},
            {k: v for k, v in stage.development.FROZEN_RUN.items() if k not in renamed})

    def test_every_model_batch_once_per_round(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan = fixture_plan(root); stage.validate_plan(plan, root)
            for round_ in (1, 2, 3):
                rows = [r for r in plan['schedule'] if r['round'] == round_]
                self.assertEqual(len(rows), 9)
                self.assertEqual({(r['model'], r['batch_size']) for r in rows}, {(m, b) for m in stage.MODELS for b in (1, 2, 4)})

    def test_development_model_order_settings_and_paths_cannot_change(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan = fixture_plan(root)
            for change in ('model', 'order', 'warmup', 'batch', 'count', 'path'):
                changed = copy.deepcopy(plan)
                if change == 'model': changed['config']['models'][0] = 'mobilenet_v2'
                elif change == 'order': changed['schedule'].reverse()
                elif change == 'warmup': changed['base_plan']['config']['warmup_images'] = 80
                elif change == 'batch': changed['config']['batch_sizes'] = [1, 2]
                elif change == 'count': changed['attempt_count'] = True
                else: changed['base_plan']['paths']['output_directory'] = str(root / 'wrong')
                with self.subTest(change=change), self.assertRaises(ValueError): stage.validate_plan(changed, root)

    def test_frozen_comparison_forecasts_keep_negative_references(self):
        stage.validate_predictions(*prediction_fixture())

    def test_missing_labels_identity_coverage_and_frozen_linkage_fail(self):
        for change in ('actual', 'label_flag', 'linkage', 'checkpoint', 'duplicate', 'nonfinite', 'leak', 'seal_status', 'proof'):
            seal, final, forecast, proof, static = prediction_fixture()
            if change == 'actual': forecast['predictions'][0]['actual'] = .1
            elif change == 'label_flag': forecast['actual_cost_labels_loaded'] = True
            elif change == 'linkage': forecast['final_model_sha256'] = 'different'
            elif change == 'checkpoint': forecast['predictions'][0]['checkpoint_sha256'] = 'different'
            elif change == 'duplicate': forecast['predictions'][0] = copy.deepcopy(forecast['predictions'][1])
            elif change == 'nonfinite': forecast['predictions'][0]['predicted'] = float('nan')
            elif change == 'leak': final['training_context']['training_model_names'].append('alexnet')
            elif change == 'seal_status': seal['status'] = 'unlocked'
            else: proof['prediction_seal_sha256'] = 'different'
            with self.subTest(change=change), self.assertRaises(ValueError): stage.validate_predictions(seal, final, forecast, proof, static)

    def test_changed_seal_blocks_before_preparation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / stage.SEAL; path.parent.mkdir(parents=True); path.write_text('changed seal')
            with patch.object(stage.bridge, 'prepare') as prepare:
                with self.assertRaisesRegex(ValueError, 'seal/verification bytes changed'): stage.readiness(root)
                prepare.assert_not_called()


class ProspectiveGateTests(unittest.TestCase):
    def test_27_fake_workers_each_save_forecast_bound_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root))
            worker = Mock(side_effect=fixtures.fake_worker)
            launch = guarded(root, record, actual_launch=worker)
            result = stage.bridge.campaign(record['campaign_plan'], launch=launch)
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (27, 0, 0))
            self.assertEqual(worker.call_count, 27)
            files = list(Path(result['summary_file']).parent.glob('attempt_*/prospective_environment.json'))
            self.assertEqual(len(files), 27)
            for path in files:
                row = json.loads(path.read_text())
                self.assertEqual(row['status'], 'verified_before_worker')
                self.assertEqual(row['prediction_seal_sha256'], stage.SEAL_SHA256)
                self.assertEqual(row['prospective_predictions_sha256'], 'b' * 64)
                self.assertTrue(row['outside_measured_interval'])
                self.assertFalse(row['application_process_state_verified'])

    def test_environment_drift_after_success_stops_and_keeps_remaining_runs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root)); changed = copy.deepcopy(record['environment'])
            changed['signature']['system']['kernel'] = 'different'
            changed['signature_sha256'] = hashlib.sha256(json.dumps(changed['signature'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            worker = Mock(side_effect=fixtures.fake_worker)
            capture = Mock(side_effect=[(record['environment'], record['observer_preflight']), (changed, record['observer_preflight'])])
            result = stage.bridge.campaign(record['campaign_plan'], launch=guarded(root, record, actual_launch=worker, snapshot_capture=capture))
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (1, 1, 25))
            worker.assert_called_once(); self.assertIn('kernel', result['reason'])

    def test_forecast_source_change_after_success_blocks_next_worker(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root))
            source = root / 'fixture-forecast.json'; source.write_text('immutable fixture')
            record['input_hashes']['fixture-forecast.json'] = stage.bridge.digest(source)
            (root / stage.REGISTRATION).write_text(json.dumps(record))
            def worker(*args, **kwargs):
                fixtures.fake_worker(*args, **kwargs); source.write_text('changed fixture')
            launch = Mock(side_effect=worker)
            result = stage.bridge.campaign(record['campaign_plan'], launch=guarded(root, record, actual_launch=launch, checker=stage.worker_inputs))
            self.assertEqual((result['completed_run_count'], result['aborted_run_count'], result['not_run_count']), (1, 1, 25))
            launch.assert_called_once(); self.assertIn('fixture-forecast.json', result['reason'])

    def test_claim_or_registration_mutation_blocks_before_worker(self):
        for path_name in ('claim', 'registration'):
            with self.subTest(path_name=path_name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); record = fixture_record(root, fixture_plan(root)); worker = Mock()
                launch = guarded(root, record, actual_launch=worker)
                path = root / (stage.CLAIM if path_name == 'claim' else stage.REGISTRATION)
                with path.open('a') as stream: stream.write(' ')
                result = stage.bridge.campaign(record['campaign_plan'], launch=launch)
                self.assertEqual((result['aborted_run_count'], result['not_run_count']), (1, 26)); worker.assert_not_called()

    def test_forged_development_job_fails_before_environment_capture(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root)); capture, worker = Mock(), Mock()
            launch = guarded(root, record, snapshot_capture=capture, actual_launch=worker)
            job = root / 'attempt_001/job.json'; job.parent.mkdir(); plan = copy.deepcopy(record['campaign_plan']['base_plan'])
            plan['config']['model'] = 'resnet18'; job.write_text(json.dumps({'plan': plan, 'first_attempt': True}))
            with self.assertRaisesRegex(ValueError, 'scheduled prospective job'): launch(job, 1800, module='fixture')
            capture.assert_not_called(); worker.assert_not_called()

    def test_unavailable_estimate_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root))
            def unavailable(job, *args, **kwargs):
                fixtures.fake_worker(job, *args, **kwargs)
                path = job.parent / 'outcome.json'; row = json.loads(path.read_text())
                row.update(status='completed_with_unavailable_estimate', estimation_reason='fixture unavailable', reason=None)
                path.write_text(json.dumps(row))
            worker = Mock(side_effect=unavailable)
            result = stage.bridge.campaign(record['campaign_plan'], launch=guarded(root, record, actual_launch=worker))
            self.assertEqual((result['unavailable_estimate_count'], result['not_run_count']), (1, 26)); worker.assert_called_once()

    def test_second_claim_and_nonempty_raw_root_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root))
            stage.claim_launch(root, record); before = (root / stage.CLAIM).read_bytes()
            with self.assertRaisesRegex(ValueError, 'new version'): stage.claim_launch(root, record)
            self.assertEqual((root / stage.CLAIM).read_bytes(), before)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / stage.RESULT_ROOT; path.mkdir(parents=True); (path / 'retained-raw.json').write_text('{}')
            with self.assertRaises(ValueError): stage.require_unclaimed(root)

    def test_exclusive_claim_survives_a_second_actor_passing_the_empty_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root))
            stage.claim_launch(root, record); before = (root / stage.CLAIM).read_bytes()
            # Simulate a concurrent actor whose earlier directory check saw empty.
            with patch.object(stage, 'require_unclaimed'), self.assertRaises(FileExistsError): stage.claim_launch(root, record)
            self.assertEqual((root / stage.CLAIM).read_bytes(), before)

    def test_single_run_receipt_and_interrupted_claim_are_preserved(self):
        for fails in (False, True):
            with self.subTest(fails=fails), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary); record = fixture_record(root, fixture_plan(root))
                campaign = Mock(side_effect=KeyboardInterrupt('fixture interrupt') if fails else None,
                    return_value={'status': 'completed', 'completed_run_count': 27})
                with patch.object(stage, 'check', return_value=record), patch.object(stage, 'guarded_launch', return_value=Mock()):
                    if fails:
                        with self.assertRaises(KeyboardInterrupt): stage.run_prospective(root, applications_closed=True, actual_campaign=campaign)
                    else: self.assertEqual(stage.run_prospective(root, applications_closed=True, actual_campaign=campaign)['status'], 'completed')
                    with self.assertRaises(ValueError): stage.run_prospective(root, applications_closed=True, actual_campaign=campaign)
                self.assertEqual(campaign.call_count, 1)
                self.assertTrue((root / stage.CLAIM).exists())
                receipt = json.loads((root / stage.RECEIPT).read_text())
                self.assertEqual(receipt['status'], 'aborted' if fails else 'completed')

    def test_registration_cannot_enable_fitting_or_development(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); record = fixture_record(root, fixture_plan(root)); stage.validate_registration(record)
            for key, value in (('fitting_enabled', True), ('development_execution_enabled', True), ('prospective_execution_enabled', False), ('prediction_seal_sha256', 'wrong')):
                with self.subTest(key=key), self.assertRaises(ValueError): stage.validate_registration({**record, key: value})


class ProspectiveInvocationTests(unittest.TestCase):
    def test_register_pins_sources_and_is_idempotent_without_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); plan = fixture_plan(root); seal, _, _, proof, _ = prediction_fixture()
            prior = {'environment': environment_fixture(), 'observer_preflight': {'fixture': True}, 'input_hashes': {},
                'owner_reported_hardware_context': {'fixture': 'owner report'}, 'manual_context_sha256': 'fixture-context', 'protected_v3_source_hashes': {}}
            for name in (stage.SPEC, stage.CONFIG, stage.BASE_CONFIG, stage.SEAL, stage.PROOF, stage.FINAL, stage.FORECAST,
                stage.development.REGISTRATION, stage.development.ENVIRONMENT,
                Path('scripts/run_pi_v4_prospective.py'), Path('tests/test_pi_v4_prospective.py')):
                path = root / name; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('fixture-only immutable source')
            seal['source_hashes'] = {}; seal['files'] = {str(path): stage.bridge.digest(root / path) for path in (stage.FINAL, stage.FORECAST)}
            capture = Mock(return_value=(prior['environment'], prior['observer_preflight']))
            with (patch.object(stage, 'readiness', return_value=(plan, prior, seal, proof)),
                patch.object(stage.bridge, 'capture_snapshot', capture),
                patch.object(stage, 'run_prospective', side_effect=AssertionError('no campaign'))):
                first = stage.register(root); second = stage.register(root)
            self.assertEqual(first, second)
            self.assertFalse((root / stage.RESULT_ROOT).exists())
            self.assertTrue(first['prospective_execution_enabled']); self.assertFalse(first['fitting_enabled'])
            stage.bridge.verify_hashes(root, first['input_hashes'])

    def test_fresh_acknowledgement_required_before_any_launch(self):
        campaign = Mock()
        with self.assertRaisesRegex(ValueError, 'fresh'): stage.run_prospective(actual_campaign=campaign)
        campaign.assert_not_called()
        with self.assertRaises(SystemExit): stage.main(['--run'])

    def test_default_and_register_modes_never_launch(self):
        record = {'campaign_plan': {'schedule': []}}
        for args in ([], ['--register']):
            with self.subTest(args=args), patch.object(stage, 'check', return_value=record), patch.object(stage, 'register') as registration:
                with patch.object(stage, 'run_prospective', side_effect=AssertionError('no campaign')), redirect_stdout(io.StringIO()):
                    self.assertEqual(stage.main(args), 0)
                self.assertEqual(registration.call_count, int(bool(args)))

    def test_cli_has_no_model_reset_resume_or_fitting_override(self):
        for args in (['--model', 'resnet18'], ['--resume'], ['--reset'], ['--alpha', '1'], ['--applications-closed']):
            with self.subTest(args=args), self.assertRaises(SystemExit): stage.main(args)

    def test_import_never_initializes_frameworks_or_fitter(self):
        code = "import sys; sys.path.insert(0,'scripts'); import run_pi_v4_prospective; assert not {'torch','torchvision','numpy','evaluate_pi_prediction_v4'} & set(sys.modules)"
        subprocess.run([sys.executable, '-c', code], cwd=ROOT, check=True, capture_output=True)


if __name__ == '__main__':
    unittest.main()
