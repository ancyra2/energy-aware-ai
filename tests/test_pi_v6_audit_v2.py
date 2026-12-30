"""Offline schema repair fixtures; no CNN, sensors or observer processes."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_pi_v6_v2 as audit


class PiAuditV2Tests(unittest.TestCase):
    def test_nested_view_does_not_mutate_reader_value(self):
        value = {'result_type': 'prospective_energy_run', 'cooldown_admission': {
            'record': {'cooldown_threshold_c': 58, 'cooldown_threshold_met': True, 'timed_out': False},
            'before': {'fixture': True}}}
        before = copy.deepcopy(value)
        with patch.object(audit.pi, 'read', return_value=value):
            adapted = audit.read_audit_view('fixture')
        self.assertEqual(value, before)
        self.assertEqual(adapted['cooldown_admission'], before['cooldown_admission']['record'])
        self.assertIsNot(adapted['cooldown_admission'], value['cooldown_admission']['record'])

    def test_missing_flat_or_ambiguous_records_fail_closed(self):
        for admission in (None, {}, {'cooldown_threshold_c': 58}, {'record': {}},
                          {'record': {'cooldown_threshold_c': 58, 'cooldown_threshold_met': True,
                                      'timed_out': False}, 'cooldown_threshold_c': 58}):
            with self.subTest(admission=admission), patch.object(audit.pi, 'read', return_value={
                    'result_type': 'prospective_energy_run', 'cooldown_admission': admission}):
                with self.assertRaises(ValueError):
                    audit.read_audit_view('fixture')

    def test_unrelated_documents_are_not_adapted(self):
        value = {'cooldown_admission': {'record': {'fixture': True}}}
        with patch.object(audit.pi, 'read', return_value=value):
            self.assertIs(audit.read_audit_view('fixture'), value)

    def fixture(self, root):
        pi = audit.pi
        def put(relative, value):
            path = root/relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value))
            return path
        put(pi.REG/'seal.json', {'fixture': True})
        put(pi.BINDING, {'environment': {'fixture': True}})
        claim = put(pi.REG/'claims/readiness.json', {
            'registration_seal_sha256': pi.digest(root/pi.REG/'seal.json'),
            'target_binding_sha256': pi.digest(root/pi.BINDING),
            'claimed_at_utc': '2026-11-04T12:00:00+00:00'})
        put(pi.PREDICTIONS/'seal.json', {'sealed_at_utc': '2026-11-04T11:00:00+00:00'})
        put(pi.PREDICTIONS/'validation-image-panel.json', {'ordered_first_128_test_images': []})
        manifest = put(Path('fixture-manifest.json'), {})
        entry = {'sequence_index': 1, 'model': 'fixture', 'batch_size': 1,
                 'repeat_index': 1, 'checkpoint_sha256': 'fixture-checkpoint', 'warmup': 40, 'iterations': 300}
        base = pi.RESULTS/'readiness'
        directory = base/'attempt_001'
        raw = put(directory/'raw.json', {'run_id': 'fixture-run', 'dataset': {
            'panel_sample_ids': [], 'manifest_sha256': pi.digest(manifest)},
            'runtime_metadata': {'dtype': 'float32', 'device': 'cpu', 'autocast': False,
                'config': {'threads': 4, 'warmup': 40, 'iterations': 300, 'batch_size': 1}},
            'statistics': {'summed_inference_duration_s': 0.3, 'wall_clock_measured_duration_s': 0.4},
            'batches': [{'forward_latency_ns': 1000000} for _ in range(300)]})
        energy = put(directory/'energy.json', {'result_type': 'prospective_energy_run',
            'status': 'completed', 'source_kind': 'model_estimate', 'local_physical_validation': False,
            'file_hashes': {'inference_json': pi.digest(raw)}, 'files': {'inference_json': str(raw)},
            'run_id': 'fixture-run', 'config': {}, 'cooldown_admission': {'record': {
                'cooldown_threshold_c': 58, 'cooldown_threshold_met': True, 'timed_out': False}},
            'thermal_boundaries': {'post_settling_wait': {'threshold_met': True}}})
        outcome = {'entry': entry, 'status': 'completed', 'energy_summary': str(energy),
            'inference_json': str(raw), 'run_id': 'fixture-run', 'forecast_seal_sha256': pi.PREDICTION_SEAL,
            'pi_registration_seal_sha256': pi.digest(root/pi.REG/'seal.json')}
        put(directory/'outcome.json', outcome)
        put(base/'summary.json', {'status': 'completed', 'completed_count': 1, 'failed_count': 0,
            'not_attempted_count': 0, 'forecast_seal_sha256': pi.PREDICTION_SEAL,
            'attempts': [{**entry, 'status': 'completed', 'outcome': outcome}]})
        put(directory/'job.json', {'dataset': 'pi', 'entry': entry,
            'claim_sha256': pi.digest(claim), 'target_binding_sha256': pi.digest(root/pi.BINDING)})
        put(directory/'worker_claim.json', {'entry': entry, 'claim_sha256': pi.digest(claim)})
        put(directory/'environment.json', {'environment': {'fixture': True}, 'outside_measured_interval': True})
        plan = {'result_directory': str(base), 'schedule': [entry], 'workload': {},
                'runtime': {'manifest': str(manifest.relative_to(root))}}
        return plan, energy, raw

    def run_fixture(self, change=None):
        with tempfile.TemporaryDirectory() as temp, ExitStack() as stack:
            root = Path(temp)
            plan, energy, raw = self.fixture(root)
            if change:
                change(energy, raw)
            stack.enter_context(patch.object(audit.pi, 'check', return_value={}))
            stack.enter_context(patch.object(audit.pi, 'plans', return_value={'readiness': plan}))
            stack.enter_context(patch.object(audit.pi.original, 'validate_result'))
            stack.enter_context(patch.object(audit.pi, 'run', side_effect=AssertionError('No acquisition')))
            before = energy.read_bytes()
            rows = audit.audit_stage('readiness', root)
            self.assertEqual(energy.read_bytes(), before)
            return rows

    def change_energy(self, key, value, *, post_settling=False):
        def change(energy, raw):
            document = json.loads(energy.read_text())
            record = (document['thermal_boundaries']['post_settling_wait'] if post_settling
                      else document['cooldown_admission']['record'])
            record[key] = value
            energy.write_text(json.dumps(document))
        return change

    def test_original_stage_accepts_nested_record_and_preserves_bytes(self):
        rows = self.run_fixture()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['forward_ms_per_image'], 1)

    def test_original_stage_rejects_different_threshold(self):
        with self.assertRaisesRegex(ValueError, 'Thermal admission'):
            self.run_fixture(self.change_energy('cooldown_threshold_c', 60))

    def test_original_stage_rejects_failed_gate(self):
        with self.assertRaisesRegex(ValueError, 'Thermal admission'):
            self.run_fixture(self.change_energy('cooldown_threshold_met', False))

    def test_original_stage_rejects_timeout(self):
        with self.assertRaisesRegex(ValueError, 'Thermal admission'):
            self.run_fixture(self.change_energy('timed_out', True))

    def test_original_stage_rejects_failed_settling_gate(self):
        with self.assertRaisesRegex(ValueError, 'Post-settling admission'):
            self.run_fixture(self.change_energy('threshold_met', False, post_settling=True))

    def test_original_stage_still_rejects_raw_hash_changes(self):
        with self.assertRaisesRegex(ValueError, 'Nested raw file changed'):
            self.run_fixture(lambda energy, raw: raw.write_text('{}'))

    def test_no_acquisition_cli_modes(self):
        for args in (['--run'], ['--readiness'], ['--stage', 'main', '--applications-closed']):
            with patch('sys.stderr'), self.assertRaises(SystemExit):
                audit.cli(args)


if __name__ == '__main__':
    unittest.main()
