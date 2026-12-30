"""Thread diagnostic orchestration with fake workers; no operator execution."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'scripts'), *sys.path]):
    import run_pi_operation_thread_sensitivity as runner


class ThreadSensitivityTests(unittest.TestCase):
    def test_balanced_adjacent_pairs_and_three_repeats(self):
        order = runner.schedule(42)
        self.assertEqual(order, runner.schedule(42))
        self.assertEqual(len(order), 24)
        for i in range(0, 24, 2):
            a, b = order[i:i+2]
            self.assertEqual(a['pair_id'], b['pair_id'])
            self.assertEqual({a['threads'], b['threads']}, {1, 4})
        for case in runner.CASES:
            for threads in (1, 4):
                self.assertEqual(sum(x['case_id'] == case and x['threads'] == threads for x in order), 3)
        for round_index in range(1, 4):
            first = [x['threads'] for x in order if x['round'] == round_index and x['pair_position'] == 1]
            self.assertCountEqual(first, [1, 1, 4, 4])

    def test_aggregates_do_not_pool_thread_conditions(self):
        runs = [dict(case_id='case-01', threads=t, round=r, status='completed',
                     statistics={'mean_latency_us': v}) for r in range(1, 4) for t, v in [(1, 10), (4, 5)]]
        result = runner.aggregate(runs)
        self.assertEqual(result['conditions'][0]['mean_latency_us'], 10)
        self.assertEqual(result['conditions'][1]['mean_latency_us'], 5)
        self.assertEqual(result['conditions'][1]['sample_cv_percent'], 0)
        self.assertEqual(result['paired_comparisons'][0]['latency_ratio_1_thread_over_4_threads'], 2)
        self.assertIsNone(runner.aggregate(runs[:1])['paired_comparisons'][0]['latency_ratio_1_thread_over_4_threads'])

    def test_config_pins_base_and_case_scope(self):
        import yaml
        config, _, _ = runner.load(runner.CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'test.yaml'
            for key, value in [('thread_counts', [True, 4]), ('case_ids', ['case-01']), ('base_config_sha256', 'bad')]:
                changed = {**config, key: value}
                path.write_text(yaml.safe_dump(changed))
                with self.assertRaises(ValueError):
                    runner.load(path)

    def test_complete_campaign_preserves_settings_and_records_actual_threads(self):
        config, base, panel = runner.load(runner.CONFIG)
        original = copy.deepcopy(base)
        def launch(command, **kwargs):
            path = Path(command[3])
            manifest = json.loads(path.read_text())
            attempt = manifest['execution_order'][0]
            current = manifest['config']
            for key in ('timing', 'input_seed', 'start_temp_max', 'cooldown_seconds'):
                self.assertEqual(current[key], base[key])
            result = dict(**attempt, status='completed', reason=None, config=current,
                          manifest_sha256=runner.baseline.digest(path),
                          runtime_metadata={'torch_num_threads': current['threads']},
                          statistics={'mean_latency_us': 10 / current['threads']})
            runner.baseline.save(path.parent / f"{attempt['run_id']}.json", result)
            return type('Exit', (), {'returncode': 0})()
        with tempfile.TemporaryDirectory() as tmp:
            config['output_directory'] = tmp
            with patch.object(runner.subprocess, 'run', side_effect=launch) as mock, patch('builtins.print'):
                path = runner.campaign(runner.CONFIG, config, base, panel)
            summary = json.loads(path.read_text())
            self.assertEqual(mock.call_count, 24)
            self.assertEqual(summary['completed_run_count'], 24)
            self.assertEqual(summary['status'], 'completed')
            self.assertEqual(len(summary['conditions']), 8)
            self.assertTrue(all(p['latency_ratio_1_thread_over_4_threads'] == 4 for p in summary['paired_comparisons']))
            self.assertEqual(base, original)

    def test_failure_stops_with_remaining_attempts_not_run(self):
        config, base, panel = runner.load(runner.CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            config['output_directory'] = tmp
            with patch.object(runner.subprocess, 'run', side_effect=OSError('fixture error')) as mock, patch('builtins.print'):
                path = runner.campaign(runner.CONFIG, config, base, panel)
            summary = json.loads(path.read_text())
            self.assertEqual(mock.call_count, 1)
            self.assertEqual(summary['aborted_run_count'], 1)
            self.assertEqual(summary['not_run_count'], 23)

    def test_wrong_actual_thread_count_fails_closed(self):
        config, base, panel = runner.load(runner.CONFIG)
        def launch(command, **kwargs):
            path = Path(command[3]); m = json.loads(path.read_text()); a = m['execution_order'][0]
            runner.baseline.save(path.parent / f"{a['run_id']}.json", dict(
                **a, status='completed', config=m['config'], manifest_sha256=runner.baseline.digest(path),
                runtime_metadata={'torch_num_threads': 99}, statistics={'mean_latency_us': 1}))
            return type('Exit', (), {'returncode': 0})()
        with tempfile.TemporaryDirectory() as tmp:
            config['output_directory'] = tmp
            with patch.object(runner.subprocess, 'run', side_effect=launch), patch('builtins.print'):
                path = runner.campaign(runner.CONFIG, config, base, panel)
            summary = json.loads(path.read_text())
            self.assertEqual(summary['aborted_run_count'], 1)
            self.assertIn('thread count', summary['execution_order'][0]['reason'])
            run_id = summary['execution_order'][0]['run_id']
            self.assertTrue((path.parent / run_id / 'invalid_worker_result.json').exists())

    def test_default_is_plan_only(self):
        with patch.object(sys, 'argv', ['runner']), patch.object(runner, 'campaign') as run, patch('builtins.print'):
            self.assertEqual(runner.main(), 0)
            run.assert_not_called()
