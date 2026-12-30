"""Raw-result closeout checks with synthetic dictionaries; no hardware workload."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from energy_benchmark.benchmark.operation_latency import latency_statistics

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    from analyze_operation_thread_sensitivity import audit_run


class ThreadCloseoutTests(unittest.TestCase):
    def setUp(self):
        self.planned = dict(case_id='case-01', threads=1, round=1, run_id='fixture')
        config = dict(start_temp_max=58, timing={'target_timed_s': .00001})
        self.child = dict(parent_manifest_sha256='parent', config=config)
        self.run = dict(**self.planned, manifest_sha256='child', status='completed', config=config,
                        runtime_metadata={'torch_num_threads': 1}, latency_ns=[1000] * 20,
                        statistics=latency_statistics([1000] * 20),
                        cooldown={'cooldown_threshold_met': True, 'cooldown_duration_actual_s': 10},
                        telemetry=[{'phase': 'before_warmup', 'snapshot': {'cpu_temperature_c': 55}},
                                   {'phase': 'after_measured', 'snapshot': {'cpu_temperature_c': 57}}])

    def test_raw_statistics_verified(self):
        row = audit_run(self.run, self.planned, self.child, 'child', 'parent')
        self.assertEqual(row['call_count'], 20)
        self.assertEqual(row['mean_us'], 1)
        self.assertEqual(row['slow_percent'], 0)

    def test_corrupted_statistics_rejected(self):
        self.run['statistics']['mean_latency_us'] = 99
        with self.assertRaisesRegex(ValueError, 'statistics mismatch'):
            audit_run(self.run, self.planned, self.child, 'child', 'parent')

    def test_wrong_threads_and_linkage_rejected(self):
        for key, value in [('manifest_sha256', 'wrong'), ('runtime_metadata', {'torch_num_threads': 4})]:
            changed = copy.deepcopy(self.run); changed[key] = value
            with self.assertRaises(ValueError):
                audit_run(changed, self.planned, self.child, 'child', 'parent')

    def test_missing_or_hot_temperature_rejected(self):
        for value in (None, 60):
            changed = copy.deepcopy(self.run)
            changed['telemetry'][0]['snapshot']['cpu_temperature_c'] = value
            with self.assertRaisesRegex(ValueError, 'gate failed'):
                audit_run(changed, self.planned, self.child, 'child', 'parent')
