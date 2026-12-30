"""Campaign orchestration fixtures: no inference, sensors, observer or delays."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import yaml

from energy_benchmark.benchmark.energy_campaign import prepare, campaign, aggregate, main

ROOT = Path(__file__).resolve().parents[1]


class CampaignTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = yaml.safe_load((ROOT / 'configs/energy_campaign.yaml').read_text())
        self.path = self.root / 'campaign.yaml'
        self.path.write_text(yaml.safe_dump(self.config))
        self.base = {'config': yaml.safe_load((ROOT / 'configs/energy_run.yaml').read_text()),
                     'paths': {'output_directory': str(self.root / 'results'),
                               'checkpoint_root': str(self.root / 'models')},
                     'input_hashes': {}, 'notice': 'Conditional estimates only'}

    def plan(self):
        with patch('energy_benchmark.benchmark.energy_campaign.energy_run.prepare', return_value=copy.deepcopy(self.base)), \
             patch('energy_benchmark.benchmark.energy_campaign.digest', return_value='fixture'):
            return prepare(self.path)

    def test_schedule_matches_every_condition_each_round(self):
        p = self.plan()
        self.assertEqual(p['schedule'], self.plan()['schedule'])
        self.assertEqual(len(p['schedule']), 72)
        for r in (1, 2, 3):
            pairs = [(a['model'], a['batch_size']) for a in p['schedule'] if a['round'] == r]
            self.assertEqual(len(set(pairs)), 24)
        self.assertEqual(len(p['base_plan']['input_hashes']), 9)
        self.assertFalse((self.root / 'results').exists())

    def launch(self, path, timeout, *, module):
        job = json.loads(path.read_text())
        self.jobs.append(job)
        c = job['plan']['config']
        n = c['panel_images'] * c['panel_cycles']
        stats = {'measured_images': n, 'measured_batches': n // c['batch_size'],
                 'mean_latency_ms': 10., 'pipeline_images_per_s': 100.}
        if self.bad_count:
            stats['measured_images'] -= 1
        detail = path.parent / 'fixture_summary.json'
        detail.write_text(json.dumps({'statistics': stats}))
        result = {'summary_file': str(detail), 'run_id': str(len(self.jobs)), 'status': self.status,
                  'reason': 'fixture failure' if self.status == 'aborted' else None,
                  'estimation_reason': 'coverage' if self.status != 'completed' else None,
                  'metrics': {'estimated_energy_per_image_j': 1., 'estimated_total_energy_j': n}}
        (path.parent / 'outcome.json').write_text(json.dumps(result))

    def run_fixture(self, status='completed', bad_count=False):
        self.jobs = []; self.status = status; self.bad_count = bad_count
        result = campaign(self.plan(), launch=self.launch)
        return result, json.loads(Path(result['summary_file']).read_text())

    def test_completed_campaign_and_independent_jobs(self):
        result, summary = self.run_fixture()
        self.assertEqual(result['completed_run_count'], 72)
        self.assertEqual(len(summary['conditions']), 24)
        self.assertTrue(self.jobs[0]['first_attempt'])
        self.assertTrue(all(not j['first_attempt'] for j in self.jobs[1:]))
        self.assertEqual(len({j['plan']['paths']['output_directory'] for j in self.jobs}), 72)
        self.assertTrue(Path(result['csv_file']).exists())

    def test_abort_stops_without_replacement(self):
        result, summary = self.run_fixture('aborted')
        self.assertEqual(result['aborted_run_count'], 1)
        self.assertEqual(result['not_run_count'], 71)
        self.assertEqual(summary['reason'], 'fixture failure')
        self.assertEqual(summary['conditions'], {})

    def test_unavailable_is_separate_from_inference_abort(self):
        result, summary = self.run_fixture('completed_with_unavailable_estimate')
        self.assertEqual(result['unavailable_estimate_count'], 1)
        self.assertEqual(result['aborted_run_count'], 0)
        self.assertEqual(summary['reason'], 'coverage')

    def test_workload_mismatch_rejected(self):
        result, _ = self.run_fixture(bad_count=True)
        self.assertEqual(result['status'], 'aborted')
        self.assertIn('workload', result['reason'])

    def test_worker_exception_preserves_progress(self):
        def failed(*args, **kwargs):
            raise TimeoutError('fixture timeout')
        result = campaign(self.plan(), launch=failed)
        self.assertEqual(result['not_run_count'], 71)
        self.assertEqual(result['reason'], 'fixture timeout')

    def test_second_failure_keeps_first_result_and_remaining_schedule(self):
        self.jobs = []; self.status = 'completed'; self.bad_count = False
        def launch(path, timeout, **kwargs):
            if self.jobs:
                self.status = 'aborted'
            self.launch(path, timeout, **kwargs)
        result = campaign(self.plan(), launch=launch)
        self.assertEqual(result['completed_run_count'], 1)
        self.assertEqual(result['aborted_run_count'], 1)
        self.assertEqual(result['not_run_count'], 70)
        summary = json.loads(Path(result['summary_file']).read_text())
        self.assertEqual(len(summary['schedule']), 72)
        self.assertTrue(Path(summary['attempts'][0]['summary_file']).exists())

    def test_cv_and_amortized_latency(self):
        a = {'status': 'completed', 'model': 'resnet18', 'batch_size': 2, 'run_id': 'x',
             'statistics': {'mean_latency_ms': 10, 'measured_images': 300, 'pipeline_images_per_s': 4},
             'metrics': {'estimated_energy_per_image_j': 2, 'estimated_total_energy_j': 600}}
        b = copy.deepcopy(a); b['statistics']['mean_latency_ms'] = 20
        group = aggregate([a, b])['resnet18/batch-2']
        self.assertAlmostEqual(group['run_mean_latency_cv_percent'], 47.1404520791)
        self.assertEqual(group['amortized_forward_ms_per_image']['mean'], 7.5)
        self.assertIsNone(aggregate([a])['resnet18/batch-2']['run_mean_latency_cv_percent'])

    def test_invalid_config(self):
        for key, value in [('repeats', 0), ('batch_sizes', [1, 3]), ('models', ['bad']),
                           ('worker_timeout_seconds', float('nan'))]:
            c = dict(self.config); c[key] = value
            self.path.write_text(yaml.safe_dump(c))
            with self.assertRaises(ValueError):
                self.plan()

    def test_cli_defaults_to_read_only_plan(self):
        with patch('energy_benchmark.benchmark.energy_campaign.prepare', return_value={'status': 'planned_only'}), \
             patch('energy_benchmark.benchmark.energy_campaign.campaign') as run, patch('builtins.print'):
            self.assertEqual(main([]), 0)
            run.assert_not_called()
