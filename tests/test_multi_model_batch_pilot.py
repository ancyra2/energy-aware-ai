"""Multi-model orchestration with tiny fixtures; never real CNN checkpoints."""
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import test_real_data as fixtures
from test_image_pilot import Provider
from energy_benchmark.benchmark.batch_pilot import MultiModelBatchScenario
from energy_benchmark.benchmark.image_pilot import ImagePilotOptions, run_image_pilot
from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
from energy_benchmark.models.checkpoint import LoadedCheckpoint
from energy_benchmark.cli import main


class MultiModelBatchTests(unittest.TestCase):
    setUp = fixtures.RealDataTests.setUp

    def suite(self, run_once=run_real_data, provider_factory=Provider):
        models=('resnet18','resnet50')
        self.audit.write_text(json.dumps({'split':{'sha256':'split'},'checkpoints':[
            {'training_metadata':{'model_name':m},'sha256':m} for m in models]}))
        def load(path, **kw):
            name=path.parent.name
            return LoadedCheckpoint(fixtures.Tiny(),dict(self.metadata,model_name=name),name,'cpu')
        paths=dict(checkpoint_root=self.root,checkpoint_audit=self.audit,manifest=self.manifest,
                   binding=self.binding,dataset_root=self.root,output_directory=self.root/'results')
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint',side_effect=load):
            return run_image_pilot(RealDataConfig(threads=1),
                ImagePilotOptions(models=models,panel_images=4,cooldown_seconds=0),paths,
                run_once=run_once,provider_factory=provider_factory,system_metadata=self.system,
                scenario=MultiModelBatchScenario(warmup_images=4))

    def test_cli_exact_published_plan_without_loading_or_sampling(self):
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint') as load, \
             patch('energy_benchmark.telemetry.raspberry_pi.RaspberryPiTelemetryProvider') as provider, \
             patch('sys.stdout',io.StringIO()) as output:
            self.assertEqual(main(['pilot-model-batches','--dry-run']),0)
        load.assert_not_called();provider.assert_not_called()
        plan=json.loads(output.getvalue())['execution_order']
        expected=json.loads(Path('docs/plans/eight-model-batch-v1.json').read_text())['execution_order']
        self.assertEqual(plan,expected)
        self.assertEqual(len(plan),72)
        for round_index in range(1,4):
            group=[e for e in plan if e['round']==round_index]
            self.assertEqual(len({(e['model'],e['batch_size']) for e in group}),24)
        for model in ImagePilotOptions().models:
            for batch in (1,2,4):
                group=[e for e in plan if e['model']==model and e['batch_size']==batch]
                self.assertEqual({e['wave'] for e in group},{1,2,3})
                self.assertEqual(len({e['position_in_wave'] for e in group}),3)

    def test_different_checkpoints_accepted_and_baselines_per_model(self):
        summary,path=self.suite()
        self.assertEqual(summary['completed_run_count'],18)
        self.assertEqual(summary['result_type'],'real_image_multi_model_batch_pilot')
        self.assertEqual(len(summary['conditions']),6)
        entries={e['run_id']:e for e in summary['execution_order']}
        for condition in summary['conditions'].values():
            self.assertEqual(condition['completed_repeats'],3)
            for ratio in condition['within_round_throughput_ratios']:
                baseline=entries[ratio['baseline_run_id']]
                self.assertEqual(baseline['model'],condition['model_name'])
                self.assertEqual(baseline['round'],ratio['round'])
                self.assertEqual(baseline['batch_size'],1)
        for e in entries.values():
            result=json.loads(Path(e['result_file']).read_text())
            self.assertEqual(result['schema_version'],'1.3')
            self.assertEqual(result['runtime_metadata']['checkpoint_sha256'],e['model'])
            self.assertEqual(len(result['telemetry']),4)
            self.assertEqual(result['statistics']['measured_images'],4)
            self.assertTrue(Path(e['csv_file']).exists())
        self.assertTrue(path.exists())

    def test_checkpoint_change_within_model_fails(self):
        counts={}
        def changed(*args,**kw):
            result=run_real_data(*args,**kw);model=result['runtime_metadata']['model_name']
            counts[model]=counts.get(model,0)+1
            if counts[model]==2:result['runtime_metadata']['checkpoint_sha256']='changed'
            return result
        summary,_=self.suite(run_once=changed)
        self.assertEqual(summary['completed_run_count'],2)
        self.assertEqual(summary['failed_run_count'],1)
        self.assertIn('Checkpoint changed',summary['error'])

    def test_abort_partial_summary_missing_own_baseline(self):
        providers=[]
        def factory():
            p=Provider(None if len(providers)==2 else 30);providers.append(p);return p
        summary,_=self.suite(provider_factory=factory)
        self.assertEqual(summary['completed_run_count'],2)
        self.assertEqual(summary['aborted_run_count'],1)
        self.assertEqual(summary['not_started_run_count'],15)
        ratio=summary['conditions']['resnet50/batch_2']['within_round_throughput_ratios'][0]
        self.assertIsNone(ratio['baseline_run_id'])
        self.assertIsNone(ratio['forward_images_per_s_ratio_to_batch_1'])
        self.assertTrue(all(p.closed for p in providers))

    def test_wrong_model_rejected(self):
        def changed(*args,**kw):
            result=run_real_data(*args,**kw);result['runtime_metadata']['model_name']='wrong';return result
        summary,_=self.suite(run_once=changed)
        self.assertEqual(summary['failed_run_count'],1)
        self.assertIn('wrong model',summary['error'])

    def test_interrupted_campaign_persisted(self):
        def interrupted(*args,**kw):raise KeyboardInterrupt()
        summary,path=self.suite(run_once=interrupted)
        self.assertEqual(summary['status'],'interrupted')
        self.assertEqual(summary['not_started_run_count'],17)
        self.assertTrue(path.exists())

    def test_cli_validation(self):
        for args in (['--device','cuda'],['--order-strategy','random'],['--batch-sizes','2,4'],
                     ['--panel-images','99'],['--models','resnet18,resnet18']):
            with self.subTest(args=args),patch('sys.stderr',io.StringIO()),self.assertRaises(SystemExit) as raised:
                main(['pilot-model-batches','--dry-run',*args])
            self.assertEqual(raised.exception.code,2)
