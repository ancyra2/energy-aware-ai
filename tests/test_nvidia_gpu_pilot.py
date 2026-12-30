"""GPU pilot registration/lifecycle with fake sources and mocked inference only."""
from copy import deepcopy
from datetime import UTC, datetime
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import yaml

from energy_benchmark.benchmark import nvidia_gpu_pilot as p
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint as Endpoint, NvmlError


class Counter:
    name='NVIDIA GeForce RTX 3050 Laptop GPU'
    uuid='GPU-fixture'
    driver='fixture'
    def __init__(self, fail=False):
        self.reads=0;self.temps=0;self.closed=False;self.fail=fail
    def read(self):
        self.reads+=1
        if self.fail and self.reads==3:raise NvmlError('end lost')
        t=time.perf_counter_ns()
        return Endpoint(self.reads*1000,t,t,self.uuid,self.driver)
    def temperature(self):self.temps+=1;return 44
    def close(self):self.closed=True


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.config=yaml.safe_load((p.ROOT/'configs/nvidia_gpu_observer_pilot.yaml').read_text())

    def test_registered_order_and_configuration_reject_changes(self):
        jobs=p.schedule(self.config)
        self.assertEqual(len(jobs),8)
        self.assertEqual([j['treatment'] for j in jobs],['off','on','off','on','on','off','on','off'])
        self.assertEqual([jobs[i]['model'] for i in [0,2,4,6]],['resnet18','mobilenet_v3_small','mobilenet_v3_small','resnet18'])
        for key,value in [('panel_cycles',4),('thermal_admission',0),('cooldown_seconds',5)]:
            c=deepcopy(self.config);c[key]=value
            with self.assertRaises(ValueError):p.schedule(c)

    def test_only_endpoints_differ_and_gpu_temp_is_separate(self):
        for enabled in [False,True]:
            c=Counter();t=p.TreatmentTelemetry(c,enabled)
            t.sample();t.sample();t.start_energy();sample=t.sample()
            self.assertEqual(c.reads,2 if enabled else 0);self.assertEqual(c.temps,3)
            self.assertIsNone(sample.cpu_temperature_c)
            self.assertEqual([x['phase'] for x in t.endpoint_calls],['start','end'])
            self.assertTrue(all(x['after_ns']>=x['before_ns'] for x in t.endpoint_calls))
            self.assertTrue(all(x['counter_read_requested']==enabled for x in t.endpoint_calls))

    def test_missing_sensor_and_stop_failure_keep_reasons(self):
        c=Counter();c.read=lambda:(_ for _ in ()).throw(NvmlError('end lost'))
        c.temperature=lambda:(_ for _ in ()).throw(NvmlError('temp lost'))
        t=p.TreatmentTelemetry(c,True)
        for _ in range(3):t.sample()
        self.assertIsNone(t.end);self.assertIn('end lost',t.energy_error)
        self.assertTrue(all(x['gpu_temperature_c'] is None and x['reason'] for x in t.boundaries))

    def fixture(self,root):
        (root/'source.py').write_text('fixture source')
        (root/'checkpoint.pt').write_bytes(b'fixture checkpoint')
        return dict(protocol_id=self.config['protocol_id'],config=self.config,
            schedule=p.schedule(self.config),runtime=dict(precision_policy=p.POLICY,
                manifest='manifest',binding='binding',dataset_root='dataset'),
            input_hashes={'source.py':p.digest(root/'source.py')},
            checkpoints={name:dict(path='checkpoint.pt',audit='audit',sha256=p.digest(root/'checkpoint.pt')) for name in self.config['models']})

    def test_hash_and_schedule_tampering_stop_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root)
            p.verify(root,plan,plan['schedule'][0])
            (root/'source.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Pinned input'):p.verify(root,plan,plan['schedule'][0])
            plan['schedule'].pop()
            with self.assertRaisesRegex(ValueError,'eight-job'):p.execute(plan,root,launch=lambda *a,**k:self.fail('launched'))

    def test_parent_publishes_all_pairs_or_preserves_first_failure(self):
        for fail in [False,True]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);calls=[]
                def launch(path,timeout,**kwargs):
                    calls.append(path)
                    self.assertEqual(timeout,1800);self.assertEqual(kwargs['module'],p.MODULE)
                    if fail:raise RuntimeError('fixture failure')
                    entry=json.loads(path.read_text())['entry']
                    outcome=dict(entry=entry,status='completed',energy={},dataset={},
                        gpu_identity=dict(uuid='fixture',driver='fixture',name='fixture'),endpoint_call_envelopes_ns=[],
                        checkpoint_sha256='same',statistics=dict(wall_clock_measured_duration_s=1,
                        mean_latency_ms=2,pipeline_images_per_s=300),temperatures_c=[44]*3)
                    p.save(path.parent/'outcome.json',outcome)
                result=p.execute(plan,root,launch=launch)
                summary=json.loads(Path(result['summary_file']).read_text())
                self.assertEqual(len(calls),1 if fail else 8)
                self.assertEqual(summary['not_attempted_count'],7 if fail else 0)
                self.assertEqual(result['completed_count'],0 if fail else 8)
                self.assertEqual(result['status'],'aborted' if fail else 'completed')
                if not fail:self.assertTrue(all(x['status']=='completed' for x in result['pairs']))
                self.assertEqual((Path(result['summary_file']).parent/'inputs/source.py').read_text(),'fixture source')

    def test_pair_identity_mismatch_is_not_accepted(self):
        attempts=[]
        for i,treatment in enumerate(['off','on']):
            outcome=dict(gpu_identity=dict(uuid=str(i)),dataset={},checkpoint_sha256='same',
                statistics=dict(wall_clock_measured_duration_s=1,mean_latency_ms=2,pipeline_images_per_s=300),
                temperatures_c=[44]*3,endpoint_call_envelopes_ns=[dict(phase='start',before_ns=1,after_ns=1001)],energy={})
            attempts.append(dict(pair_id='pair',status='completed',model='resnet18',treatment=treatment,outcome=outcome))
        result=p.summarize_pairs(attempts)[0]
        self.assertEqual(result['status'],'invalid')
        self.assertEqual(result['endpoint_callback_ms']['on']['start'],.001)

    def test_worker_preserves_inference_for_energy_failure_and_off_has_no_label(self):
        import torch
        for treatment,fail in [('off',False),('on',False),('on',True)]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root)
                entry=next(j for j in plan['schedule'] if j['treatment']==treatment)
                job=root/'job.json';job.write_text(json.dumps(dict(plan=plan,entry=entry)))
                counter=Counter(fail)
                def inference(cfg,checkpoint,audit,manifest,binding,dataset,telemetry,system,**kwargs):
                    self.assertEqual((cfg.device,cfg.warmup,cfg.iterations,cfg.threads),('cuda',40,300,4))
                    telemetry.sample();telemetry.sample();kwargs['before_measured']()
                    start=time.perf_counter_ns();end=time.perf_counter_ns()
                    telemetry.sample();kwargs['after_measured'](start,end)
                    return dict(schema_version='1.1',result_type='fixture',run_id='fixture',
                        started_at_utc=datetime.now(UTC).isoformat(),
                        runtime_metadata=dict(model_name='resnet18',device='cuda',dtype='float32',
                            checkpoint_sha256='fixture',config={}),
                        dataset=dict(manifest_sha256='manifest',assignment_sha256='assignment',split_sha256='split',
                            panel_sample_ids=list(range(100)),unique_measured_images=100,completed_panel_cycles=3),
                        statistics=dict(measured_images=300),batches=[dict(sample_ids=[i%100]) for i in range(300)])
                old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                     torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
                with patch.object(p,'NvidiaCounter',return_value=counter),patch.object(p,'power_context',return_value=[]), \
                     patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
                     patch('torch.cuda.get_device_name',return_value=counter.name), \
                     patch('energy_benchmark.benchmark.real_data.run_real_data',side_effect=inference):
                    result=p.worker(job,root)
                self.assertEqual(result['status'],'energy_unavailable' if fail else 'completed')
                self.assertTrue(Path(result['inference_json']).is_file())
                self.assertTrue(Path(result['inference_csv']).is_file())
                self.assertEqual(counter.reads,1 if treatment=='off' else 3)
                self.assertTrue(counter.closed)
                if treatment=='off':self.assertIsNone(result['energy']['energy_j'])
                elif not fail:self.assertEqual(result['energy']['energy_j'],1)
                self.assertEqual(old,(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                     torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic))


if __name__=='__main__':unittest.main()
