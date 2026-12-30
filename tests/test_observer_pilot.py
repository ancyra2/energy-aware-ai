"""No real observers, CNNs, sysfs or sleep in pilot tests."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from energy_benchmark.benchmark.observer_pilot import Boundaries, campaign, paired_summary, worker
from energy_benchmark.telemetry.base import TelemetrySample
from energy_benchmark.measurement.observer import digest

ROOT = Path(__file__).resolve().parents[1]

class Telemetry:
    capabilities = {}
    def __init__(self, values=(50,50)):
        self.values = iter(values)
    def sample(self):
        return TelemetrySample(timestamp_monotonic_s=0, cpu_temperature_c=next(self.values))


class ObserverPilotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = yaml.safe_load((ROOT/'configs/observer_pilot.yaml').read_text())
        self.now = 0

    def sleep(self, seconds):
        self.now += seconds

    def result(self):
        return {'statistics':{'wall_clock_measured_duration_s':1, 'mean_latency_ms':10,
                              'pipeline_images_per_s':100}, 'dataset':{'manifest_sha256':'same'},
                'runtime_metadata':{'checkpoint_sha256':'same'},'batches':[{'sample_ids':['a']}],
                'telemetry':[]}

    def test_settling_same_allowance_in_both_conditions(self):
        class Fake:
            def start(inner): self.sleep(2)
        for observer in (None, Fake()):
            self.now = 0
            b = Boundaries(observer, clock=lambda:self.now,sleep=self.sleep)
            outcome=b.gate(Telemetry(),self.config,True)
            self.assertEqual(b.settling_actual_s,10)
            self.assertTrue(outcome.record.cooldown_threshold_met)
            self.assertEqual(outcome.record.cooldown_duration_actual_s,0)

    def test_post_settling_temperature_fails_closed(self):
        for temperature in (None,float('nan')):
            with self.subTest(temperature=temperature):
                b=Boundaries(clock=lambda:self.now,sleep=self.sleep)
                with self.assertRaisesRegex(RuntimeError,'Post-settling'):
                    b.gate(Telemetry((50,temperature)),self.config,True)

    def test_minimum_cooldown_outside_settling(self):
        b=Boundaries(clock=lambda:self.now,sleep=self.sleep)
        b.gate(Telemetry((50,50,50)),self.config,False)
        self.assertEqual(self.now,20)
        self.assertEqual(b.settling_actual_s,10)

    def job(self, condition='observer_off'):
        folder=self.root/condition;folder.mkdir()
        return {'directory':str(folder),'config':self.config,'entry':{'sequence_index':1,'round':1,
                'pair_id':'resnet18-r1','model':'resnet18','condition':condition},
                'run_id':'test','campaign_id':'fixture','input_hashes':{},'binary':'fake','lock':{},
                'paths':{k:'fake' for k in ('checkpoint','checkpoint_audit','manifest','binding','dataset_root')}}

    def test_worker_off_uses_callbacks_and_preserves_result(self):
        def run(*args,**kwargs):
            kwargs['before_warmup']()
            kwargs['before_measured']()
            kwargs['after_measured'](100,200)
            return self.result()
        result=worker(self.job(),run_once=run,provider=Telemetry(),system=object(),
                      check=lambda *a:{},sleep=self.sleep,clock=lambda:self.now)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['boundaries']['runner_window']['duration_ns'],100)
        self.assertEqual(json.loads(Path(result['result_file']).read_text())['run_id'],'test')
        self.assertNotIn('observer_file',result)

    def test_worker_on_cleans_up_after_inference_failure(self):
        calls=[]
        class Fake:
            def __init__(self,*a,**k): pass
            def start(self): calls.append('start')
            def close(self): calls.append('close')
            def sidecar(self,**k): return {'status':'completed'}
        def fail(*a,**k):
            k['before_warmup']()
            raise RuntimeError('fixture inference failure')
        result=worker(self.job('observer_on'),run_once=fail,provider=Telemetry(),system=object(),
            observer_factory=Fake,check=lambda *a:{},sleep=self.sleep,clock=lambda:self.now)
        self.assertEqual(result['status'],'aborted')
        self.assertEqual(calls,['start','close'])
        self.assertTrue(Path(result['observer_file']).exists())

    def test_changed_input_aborts_before_loading(self):
        job=self.job();p=self.root/'pinned';p.write_text('original');job['input_hashes']={str(p):digest(p)}
        p.write_text('changed')
        def forbidden(*a,**k): raise AssertionError('must not load')
        result=worker(job,run_once=forbidden)
        self.assertEqual(result['status'],'aborted')
        self.assertIn('Pinned input changed',result['reason'])

    def pair(self):
        base={'pair_id':'x','model':'resnet18','status':'completed','work':['a'],
              'checkpoint_sha256':'same','dataset':{},'statistics':self.result()['statistics']}
        return [{**base,'condition':'observer_off','run_id':'a'},
                {**base,'condition':'observer_on','run_id':'b','statistics':{
                    'wall_clock_measured_duration_s':1.1,'mean_latency_ms':9,'pipeline_images_per_s':90}}]

    def test_signed_paired_effects(self):
        pair=paired_summary(self.pair())[0]
        self.assertEqual(pair['status'],'completed')
        self.assertAlmostEqual(pair['mean_latency_ms']['change_percentage'],-10)
        self.assertAlmostEqual(pair['wall_clock_measured_duration_s']['change_percentage'],10)

    def test_incomplete_and_mismatched_pair(self):
        runs=self.pair()
        self.assertEqual(paired_summary(runs[:1])[0]['status'],'incomplete')
        runs[1]['work']=['other']
        self.assertEqual(paired_summary(runs)[0]['status'],'invalid')

    def test_nonfinite_metric_rejected(self):
        runs=self.pair();runs[1]['statistics']['mean_latency_ms']=float('nan')
        self.assertEqual(paired_summary(runs)[0]['status'],'invalid')

    def test_campaign_aborts_without_replacement(self):
        source=yaml.safe_load((ROOT/'configs/image_pilot.yaml').read_text())
        for key in ('checkpoint_audit','manifest','binding'):
            p=self.root/key;p.write_text('{}');source[key]=str(p)
        source['checkpoint_root']=str(self.root/'models')
        source['dataset_root']=str(self.root/'data')
        source['output_directory']=str(self.root/'out')
        for model in self.config['models']:
            p=self.root/'models'/model/'best_checkpoint.pt';p.parent.mkdir(parents=True);p.write_text('fixture')
        (self.root/'image_pilot.yaml').write_text(yaml.safe_dump(source))
        cfg=self.root/'pilot.yaml';cfg.write_text(yaml.safe_dump(self.config))
        calls=[]
        def launch(path,timeout):
            calls.append(path)
            job=json.loads(path.read_text())
            (path.parent/'attempt.json').write_text(json.dumps({**job['entry'], 'run_id':job['run_id'],
                'status':'aborted', 'reason':'Post-settling temperature above threshold'}))
            raise RuntimeError('fake worker failure')
        result=campaign(cfg,execute=True,launch=launch)
        self.assertEqual(len(calls),1)
        self.assertEqual(result['status'],'aborted')
        self.assertEqual(result['not_run_count'],7)
        self.assertEqual(result['aborted_run_count'],1)
        attempt=json.loads(Path(result['summary_file']).read_text())['attempts'][0]
        self.assertEqual(attempt['reason'],'Post-settling temperature above threshold')
        self.assertEqual(attempt['worker_error'],'fake worker failure')

    def test_complete_campaign_keeps_eight_independent_jobs(self):
        source=yaml.safe_load((ROOT/'configs/image_pilot.yaml').read_text())
        for key in ('checkpoint_audit','manifest','binding'):
            p=self.root/key;p.write_text('{}');source[key]=str(p)
        source.update(checkpoint_root=str(self.root/'models'),dataset_root=str(self.root/'data'),output_directory=str(self.root/'out'))
        for model in self.config['models']:
            p=self.root/'models'/model/'best_checkpoint.pt';p.parent.mkdir(parents=True);p.write_text('fixture')
        (self.root/'image_pilot.yaml').write_text(yaml.safe_dump(source))
        config=self.root/'pilot.yaml';config.write_text(yaml.safe_dump(self.config))
        ids=[]
        def launch(path,timeout):
            job=json.loads(path.read_text());ids.append(job['run_id'])
            record={**job['entry'],'run_id':job['run_id'],'status':'completed','work':['a'],
                    'checkpoint_sha256':job['entry']['model'],'dataset':{},'statistics':self.result()['statistics']}
            (path.parent/'attempt.json').write_text(json.dumps(record))
        result=campaign(config,execute=True,launch=launch)
        self.assertEqual(len(set(ids)),8)
        self.assertEqual(result['completed_run_count'],8)
        self.assertEqual(result['status'],'completed')
        summary=json.loads(Path(result['summary_file']).read_text())
        self.assertEqual(len(summary['pairs']),4)
        self.assertTrue(all(p['status']=='completed' for p in summary['pairs']))

    def test_bounded_wait_identical_for_off_and_on(self):
        class Fake:
            def start(self): pass
            def assert_alive(self): pass
        for observer in (None, Fake()):
            self.now=0
            b=Boundaries(observer,clock=lambda:self.now,sleep=self.sleep)
            outcome=b.gate(Telemetry((57.3,58.4,58.2,57.8)),self.config,True)
            self.assertEqual(outcome.final.snapshot.cpu_temperature_c,57.8)
            self.assertEqual(b.events['post_settling_wait']['duration_s'],10)
            self.assertEqual(b.events['post_settling_wait']['additional_polls'],2)
            self.assertEqual(self.now,20)

    def test_post_settling_wait_shares_original_timeout_budget(self):
        b=Boundaries(clock=lambda:self.now,sleep=self.sleep)
        config={**self.config,'cooldown_timeout_seconds':15}
        with self.assertRaisesRegex(RuntimeError,'timeout'):
            b.gate(Telemetry((57,59,59)),config,True)
        self.assertEqual(self.now,15)

    def test_legacy_policy_does_not_change(self):
        config={**self.config,'post_settling_policy':'abort'}
        b=Boundaries(clock=lambda:self.now,sleep=self.sleep)
        with self.assertRaisesRegex(RuntimeError,'above threshold'):
            b.gate(Telemetry((57,58.4)),config,True)
        self.assertEqual(self.now,10)
