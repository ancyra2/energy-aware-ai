"""Fixtures only: fixed schedule, observer treatments, provenance and failures."""
from dataclasses import asdict
from datetime import UTC, datetime
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch, Mock

import yaml

from energy_benchmark.benchmark import intel_cpu_suite as suite
from energy_benchmark.measurement.intel_rapl import CounterEndpoint


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load((suite.ROOT / 'configs/intel_cpu_protocol.yaml').read_text())

    def test_registered_eight_job_ab_ba_pairs_and_equal_work(self):
        pilot, _ = suite.schedules(self.config)
        self.assertEqual(len(pilot), 8)
        self.assertEqual([r['treatment'] for r in pilot], ['off','on','off','on','on','off','on','off'])
        for model in ('resnet18', 'mobilenet_v3_small'):
            subset = [r for r in pilot if r['model'] == model]
            self.assertEqual([r['treatment'] for r in subset], ['off','on','on','off'])
        self.assertTrue(all(r['iterations'] == 300 and r['warmup'] == 40 for r in pilot))

    def test_full_draft_contains_each_model_batch_once_per_round(self):
        _, draft = suite.schedules(self.config)
        self.assertEqual(len(draft), 180)
        for round_index in (1, 2, 3):
            entries = [r for r in draft if r['round'] == round_index]
            self.assertEqual(len(entries), 60)
            self.assertEqual({(r['model'], r['batch_size']) for r in entries},
                             {(m,b) for m in self.config['models'] for b in (1,2,4)})
            for row in entries:
                self.assertEqual(row['warmup'] * row['batch_size'], 40)
                self.assertEqual(row['iterations'] * row['batch_size'], 300)

    def test_no_silent_gate_work_or_repeat_changes(self):
        for key, value in [('thermal_admission', True), ('cooldown_seconds', 10),
                           ('panel_cycles', 1), ('repeats', 2), ('threads', 8)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                suite.schedules({**self.config, key: value})


class SuiteFixtures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.config = yaml.safe_load((suite.ROOT / 'configs/intel_cpu_protocol.yaml').read_text())
        schedule, _ = suite.schedules(self.config)
        self.plan = {'config': self.config, 'schedule': schedule, 'input_hashes': {},
            'runtime': yaml.safe_load((suite.ROOT / 'configs/laptop_smoke.yaml').read_text()),
            'checkpoints': {m: {'path': 'fixture/checkpoint', 'audit': 'fixture/audit',
                               'sha256': 'checkpoint'} for m in self.config['models']}}

    def outcome(self, entry):
        value = 1.05 if entry['treatment'] == 'on' else 1.
        return {'entry': entry, 'status': 'completed', 'run_id': str(entry['sequence_index']),
            'statistics': {'wall_clock_measured_duration_s': value,
                          'mean_latency_ms': value * 10, 'pipeline_images_per_s': 300 / value},
            'dataset': {'manifest': 'fixture', 'panel_sample_ids': ['a','b']},
            'checkpoint_sha256': 'checkpoint', 'temperatures_c': [84,90,89]}

    def test_paired_changes_keep_order_and_hot_temperatures(self):
        group = [{**entry, 'status': 'completed', 'outcome': self.outcome(entry)}
                 for entry in self.plan['schedule']]
        pairs = suite.paired_summary(group)
        self.assertEqual(len(pairs), 4)
        for pair in pairs:
            self.assertEqual(pair['status'], 'completed')
            self.assertAlmostEqual(pair['wall_clock_measured_duration_s']['change_percent'], 5)
            self.assertEqual(pair['temperatures_c']['on'], [84,90,89])

    def test_dataset_mismatch_or_incomplete_pair_is_not_scored(self):
        a, b = self.plan['schedule'][:2]
        attempts = [{**a, 'status': 'completed', 'outcome': self.outcome(a)}]
        self.assertEqual(suite.paired_summary(attempts)[0]['status'], 'incomplete')
        other = self.outcome(b)
        other['dataset'] = {'manifest': 'changed'}
        attempts.append({**b, 'status': 'completed', 'outcome': other})
        self.assertEqual(suite.paired_summary(attempts)[0]['status'], 'invalid')

    def test_parent_uses_fresh_worker_jobs_and_never_launches_draft(self):
        calls = []
        def launch(path, timeout, *, module):
            job = json.loads(path.read_text())
            calls.append((path, module))
            suite.save(path.parent / 'outcome.json', self.outcome(job['entry']))
        with patch.object(suite, 'verify_inputs'), patch.object(suite.IntelPackageCounter, 'read'):
            result = suite.execute(self.plan, self.root, launch=launch)
        self.assertEqual(result['completed_count'], 8)
        self.assertEqual(len({path for path, _ in calls}), 8)
        self.assertTrue(all(module == suite.MODULE for _, module in calls))
        summary = json.loads(Path(result['summary_file']).read_text())
        self.assertFalse(summary['full_campaign_performed'])
        self.assertFalse(summary['thermal_admission'])
        self.assertEqual(summary['not_attempted_count'], 0)
        bad = {**self.plan, 'schedule': self.plan['schedule'] * 2}
        with self.assertRaisesRegex(ValueError, 'eight-job'):
            suite.execute(bad, self.root, launch=launch)

    def test_failure_stops_without_retry_and_preserves_partial_summary(self):
        launch = Mock(side_effect=TimeoutError('fixture timeout'))
        with patch.object(suite, 'verify_inputs'), patch.object(suite.IntelPackageCounter, 'read'):
            result = suite.execute(self.plan, self.root, launch=launch)
        launch.assert_called_once()
        summary = json.loads(Path(result['summary_file']).read_text())
        self.assertEqual(summary['status'], 'aborted')
        self.assertEqual(summary['not_attempted_count'], 7)
        self.assertEqual(summary['pairs'][0]['status'], 'incomplete')
        self.assertIn('fixture timeout', summary['reason'])

    def test_verify_rejects_changed_pinned_source_before_work(self):
        path = self.root / 'source.py'
        path.write_text('original')
        plan = {'input_hashes': {'source.py': suite.digest(path)}, 'checkpoints': {}}
        path.write_text('changed')
        with self.assertRaisesRegex(ValueError, 'Pinned input changed'):
            suite.verify_inputs(self.root, plan, 'resnet18')

    def test_worker_off_and_on_share_pipeline_with_different_counter_reads(self):
        hwmon = self.root / 'hwmon/hwmon4'
        hwmon.mkdir(parents=True)
        for name, value in [('name','coretemp'),('temp1_label','Package id 0'),('temp1_input','90000')]:
            (hwmon / name).write_text(value)
        original = suite.TreatmentTelemetry
        outcomes = []
        for entry in self.plan['schedule'][:2]:
            directory = self.root / str(entry['sequence_index'])
            directory.mkdir()
            path = directory / 'job.json'
            suite.save(path, {'plan': self.plan, 'entry': entry})
            calls = []
            class Counter:
                def read(inner):
                    tick = time.perf_counter_ns()
                    calls.append(tick)
                    return CounterEndpoint(len(calls)*1000000, tick, tick, 'package-0', 10000000)
            def pipeline(cfg, cp, audit, manifest, binding, root, telemetry, system, **kwargs):
                telemetry.sample()
                telemetry.sample()
                kwargs['before_measured']()
                start = time.perf_counter_ns()
                end = time.perf_counter_ns()
                telemetry.sample()
                kwargs['after_measured'](start, end)
                samples = [str(i) for i in range(100)]
                return {'schema_version':'1.1', 'result_type':'fixture', 'status':'completed',
                    'started_at_utc': datetime.now(UTC).isoformat(), 'run_id':str(entry['sequence_index']),
                    'runtime_metadata': {'model_name':entry['model'], 'device':'cpu', 'dtype':'float32',
                        'checkpoint_sha256':'checkpoint', 'config':asdict(cfg)},
                    'dataset': {'manifest_sha256':'manifest','assignment_sha256':'assignment',
                        'split_sha256':'split','panel_sample_ids':samples,'unique_measured_images':100,
                        'completed_panel_cycles':3},
                    'statistics': {'measured_images':300,'wall_clock_measured_duration_s':(end-start)/1e9},
                    'batches':[{'sample_ids':[sample]} for sample in samples*3],
                    'telemetry':[{'snapshot':{'cpu_temperature_c':90}} for _ in range(3)]}
            with patch.object(suite, 'verify_inputs'), \
                 patch.object(suite, 'IntelPackageCounter', return_value=Counter()), \
                 patch.object(suite, 'TreatmentTelemetry', side_effect=lambda c: original(c, hwmon=hwmon.parent)), \
                 patch.object(suite, 'power_context', return_value=[]), \
                 patch('energy_benchmark.benchmark.real_data.run_real_data', side_effect=pipeline):
                outcome = suite.worker(path, self.root)
            outcomes.append(outcome)
            self.assertEqual(len(calls), 0 if entry['treatment'] == 'off' else 2)
            self.assertEqual(outcome['status'], 'completed')
            self.assertEqual(len(outcome['endpoint_call_envelopes_ns']), 2)
            self.assertEqual(outcome['temperatures_c'], [90,90,90])
            self.assertTrue((directory / 'outcome.json').exists())
        self.assertIsNone(outcomes[0]['energy']['energy_j'])
        self.assertEqual(outcomes[1]['energy']['energy_j'], 1)
