"""Tiny image/model fixtures only; no checkpoint CNN execution."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_real_data as fixtures
from test_image_pilot import Provider
from energy_benchmark.benchmark.batch_pilot import BatchScenario
from energy_benchmark.benchmark.image_pilot import ImagePilotOptions, run_image_pilot
from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
from energy_benchmark.cli import main


class BatchPilotTests(unittest.TestCase):
    setUp = fixtures.RealDataTests.setUp

    def run_suite(self, provider_factory=Provider, run_once=run_real_data):
        paths = dict(checkpoint_root=self.root, checkpoint_audit=self.audit, manifest=self.manifest,
                     binding=self.binding, dataset_root=self.root, output_directory=self.root/'results')
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint', return_value=self.loaded):
            return run_image_pilot(RealDataConfig(threads=1),
                ImagePilotOptions(models=('resnet18',), panel_images=4, cooldown_seconds=0), paths,
                run_once=run_once, provider_factory=provider_factory, system_metadata=self.system,
                scenario=BatchScenario(warmup_images=4))

    def test_plan_equal_work_and_balanced_order(self):
        plan = BatchScenario().plan(ImagePilotOptions(models=('resnet18',)))
        self.assertEqual([e['batch_size'] for e in plan], [1,2,4,2,4,1,4,1,2])
        for e in plan:
            self.assertEqual(e['batch_size']*e['warmup'],40)
            self.assertEqual(e['batch_size']*e['iterations'],100)

    def test_nine_tiny_runs_serialization_and_warmup(self):
        sizes = []
        def observe(module, args): sizes.append(len(args[0]))
        hook = self.loaded.model.register_forward_pre_hook(observe)
        self.addCleanup(hook.remove)
        summary, path = self.run_suite()
        self.assertEqual(summary['completed_run_count'],9)
        self.assertEqual(summary['result_type'],'real_image_batch_pilot')
        self.assertEqual(len({e['run_id'] for e in summary['execution_order']}),9)
        expected_sizes = [b for b in (1,2,4,2,4,1,4,1,2) for _ in range(8//b)]
        self.assertEqual(sizes,expected_sizes)
        self.assertEqual(sum(sizes),72)  # nine * (4 warm-up + 4 measured)
        self.assertEqual(json.loads(path.read_text())['status'],'completed')
        for e in summary['execution_order']:
            doc = json.loads(Path(e['result_file']).read_text())
            self.assertEqual(doc['schema_version'],'1.2')
            self.assertEqual(doc['runtime_metadata']['config']['batch_size'],e['batch_size'])
            self.assertEqual(doc['statistics']['measured_images'],4)
            self.assertEqual([s for b in doc['batches'] for s in b['sample_ids']],['0','1','2','3'])
            self.assertEqual(len(doc['telemetry']),4)
            self.assertTrue(Path(e['csv_file']).exists())
        for condition in summary['conditions'].values():
            self.assertEqual(condition['completed_repeats'],3)
            self.assertEqual(condition['temperature_c']['before_warmup']['count'],3)
            self.assertIsNotNone(condition['run_mean_latency_cv_percent'])
            self.assertEqual(len(condition['within_round_throughput_ratios']),3)

    def test_abort_after_completed_run(self):
        providers = [Provider(),Provider(None)]
        summary, _ = self.run_suite(provider_factory=lambda:providers.pop(0))
        self.assertEqual(summary['completed_run_count'],1)
        self.assertEqual(summary['aborted_run_count'],1)
        self.assertEqual(summary['not_started_run_count'],7)
        attempt = json.loads(Path(summary['execution_order'][-1]['result_file']).read_text())
        self.assertEqual(attempt['requested_config']['batch_size'],2)
        self.assertEqual(attempt['batch_protocol']['warmup_images'],4)
        self.assertIsNone(attempt['statistics'])

    def test_summary_known_ratios_and_missing_baseline(self):
        summary, _ = self.run_suite()
        runs = [json.loads(Path(e['result_file']).read_text()) for e in summary['execution_order'][:3]]
        for r in runs:
            b = r['execution']['batch_size']
            r['statistics'].update(forward_images_per_s=10*b, pipeline_images_per_s=5*b)
        result = BatchScenario().summary(runs)
        ratios = result['resnet18/batch_4']['within_round_throughput_ratios'][0]
        self.assertEqual(ratios['forward_images_per_s_ratio_to_batch_1'],4)
        missing = BatchScenario().summary(runs[1:])['resnet18/batch_2']['within_round_throughput_ratios'][0]
        self.assertIsNone(missing['baseline_run_id'])
        self.assertIsNone(missing['pipeline_images_per_s_ratio_to_batch_1'])

    def test_changed_image_order_rejected(self):
        def changed(*args, **kwargs):
            result = run_real_data(*args, **kwargs)
            result['batches'][0]['sample_ids'][0] = 'wrong'
            return result
        summary, _ = self.run_suite(run_once=changed)
        self.assertEqual(summary['failed_run_count'],1)
        self.assertEqual(summary['completed_run_count'],0)

    def test_invalid_scenarios(self):
        for kw in ({'batch_sizes':(1,1)}, {'batch_sizes':(2,4)}, {'batch_sizes':(True,2)},
                   {'warmup_images':0}, {'warmup_images':3}):
            with self.assertRaises(ValueError): BatchScenario(**kw)
        for options in (ImagePilotOptions(),ImagePilotOptions(models=('resnet18',),panel_images=99),
                        ImagePilotOptions(models=('resnet18',),panel_images=20),
                        ImagePilotOptions(models=('resnet18',),order_strategy='fixed')):
            with self.assertRaises(ValueError): BatchScenario().plan(options)

    def test_cli_dry_run_no_models_or_telemetry(self):
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint') as load, \
             patch('energy_benchmark.telemetry.raspberry_pi.RaspberryPiTelemetryProvider') as provider, \
             patch('sys.stdout',io.StringIO()) as out:
            self.assertEqual(main(['pilot-batches','--dry-run']),0)
        load.assert_not_called(); provider.assert_not_called()
        doc = json.loads(out.getvalue())
        self.assertEqual(len(doc['execution_order']),9)
        self.assertNotIn('iterations',doc['config'])

    def test_cli_rejects_incompatible_settings(self):
        for args in (['--batch-sizes','1,3'], ['--warmup-images','0'], ['--device','cuda'],
                     ['--batch-size','2'], ['--warmup','40'], ['--models','resnet18,resnet50']):
            with self.subTest(args=args), patch('sys.stderr',io.StringIO()), self.assertRaises(SystemExit) as ctx:
                main(['pilot-batches','--dry-run',*args])
            self.assertEqual(ctx.exception.code,2)
