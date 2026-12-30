import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import test_real_data as fixtures
from energy_benchmark.benchmark.image_pilot import ImagePilotOptions, run_image_pilot
from energy_benchmark.benchmark.pilot_v2 import execution_plan
from energy_benchmark.benchmark.real_data import RealDataConfig, run_real_data
from energy_benchmark.models.checkpoint import LoadedCheckpoint
from energy_benchmark.telemetry.base import TelemetrySample


class Provider:
    capabilities={}
    def __init__(self,temp=30): self.temp=temp; self.closed=False
    def sample(self): return TelemetrySample(0,cpu_temperature_c=self.temp)
    def close(self): self.closed=True


class ImagePilotTests(unittest.TestCase):
    setUp=fixtures.RealDataTests.setUp

    def options(self,**kw):
        return ImagePilotOptions(models=('resnet18','resnet50'),repeats=2,panel_images=3,
                                 cooldown_seconds=0,**kw)

    def run_suite(self,provider_factory=Provider,run_once=run_real_data):
        self.audit.write_text(json.dumps({'split':{'sha256':'split'},'checkpoints':[
            {'training_metadata':{'model_name':name},'sha256':'checkpoint'} for name in ('resnet18','resnet50')]}))
        paths=dict(checkpoint_root=self.root,checkpoint_audit=self.audit,manifest=self.manifest,
                   binding=self.binding,dataset_root=self.root,output_directory=self.root/'results')
        def load(path,**kwargs):
            return LoadedCheckpoint(fixtures.Tiny(),dict(self.metadata,model_name=path.parent.name),'checkpoint','cpu')
        with patch('energy_benchmark.benchmark.real_data.load_checkpoint',side_effect=load):
            return run_image_pilot(RealDataConfig(batch_size=2,threads=1),self.options(),paths,
                run_once=run_once,provider_factory=provider_factory,system_metadata=self.system)

    def test_matched_panels_rounds_boundaries(self):
        result,path=self.run_suite()
        self.assertEqual(result['completed_run_count'],4)
        self.assertEqual(result['status'],'completed')
        self.assertEqual([e['model'] for e in result['execution_order']],['resnet18','resnet50','resnet50','resnet18'])
        for entry in result['execution_order']:
            doc=json.loads(Path(entry['result_file']).read_text())
            self.assertEqual(doc['statistics']['measured_images'],3)
            self.assertEqual([b['batch_size_actual'] for b in doc['batches']],[2,1])
            self.assertEqual([t['phase'] for t in doc['telemetry']],
                             ['before_cooldown','before_warmup','after_warmup','after_measured'])
            self.assertEqual(doc['dataset']['panel_sample_ids'],['0','1','2'])
        self.assertEqual(result['models']['resnet18']['completed_repeats'],2)
        self.assertIsNotNone(result['models']['resnet18']['run_mean_latency_cv_percent'])

    def test_unavailable_gate_aborts_and_closes(self):
        provider=Provider(None)
        result,path=self.run_suite(provider_factory=lambda:provider)
        self.assertEqual(result['status'],'aborted')
        self.assertEqual(result['completed_run_count'],0)
        self.assertEqual(result['not_started_run_count'],3)
        self.assertTrue(provider.closed)
        failure=json.loads(Path(result['execution_order'][0]['result_file']).read_text())
        self.assertIsNone(failure['statistics'])
        self.assertIn('unavailable',failure['error'])

    def test_runner_failure_persists_summary(self):
        def fail(*a,**k): raise RuntimeError('fixture failure')
        result,path=self.run_suite(run_once=fail)
        self.assertEqual(result['failed_run_count'],1)
        self.assertTrue(path.exists())

    def test_random_order_deterministic_and_every_model_per_round(self):
        options=self.options(order_strategy='random')
        plan=execution_plan(options)
        self.assertEqual(plan,execution_plan(options))
        self.assertNotEqual([e['model'] for e in plan[:2]],[e['model'] for e in plan[2:]])
        for i in (1,2): self.assertEqual({e['model'] for e in plan if e['round']==i},set(options.models))

    def test_invalid_policy(self):
        for kw in ({'start_temp_max':None},{'panel_cycles':0},{'panel_images':False},{'cooldown_seconds':601}):
            with self.assertRaises(ValueError): ImagePilotOptions(**kw)

    def test_dry_run_does_not_invoke_runner(self):
        from energy_benchmark.cli import main
        with patch('energy_benchmark.benchmark.image_pilot.run_image_pilot') as run,patch('sys.stdout',io.StringIO()) as out:
            self.assertEqual(main(['pilot-images','--dry-run']),0)
        run.assert_not_called()
        self.assertEqual(len(json.loads(out.getvalue())['execution_order']),24)

    def test_workload_difference_stops_suite(self):
        calls=0
        def changed(*args,**kwargs):
            nonlocal calls
            result=run_real_data(*args,**kwargs)
            calls+=1
            if calls==2:
                result['batches'][0]['sample_ids'].reverse()
            return result
        summary,_=self.run_suite(run_once=changed)
        self.assertEqual(summary['completed_run_count'],1)
        self.assertEqual(summary['failed_run_count'],1)
        self.assertIn('identical ordered batches',summary['error'])
