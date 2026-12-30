"""Matched-image batching, source integrity and lifecycle; no real GPU workload."""
from copy import deepcopy
from datetime import UTC,datetime
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import yaml
from energy_benchmark.benchmark import nvidia_gpu_batch as b
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint as Endpoint,NvmlError


class Counter:
    name='NVIDIA GeForce RTX 3050 Laptop GPU';uuid='GPU-fixture';driver='fixture'
    def __init__(self,fail=False):self.calls=0;self.closed=False;self.fail=fail
    def read(self):
        self.calls+=1
        if self.fail and self.calls==3:raise NvmlError('stop read unavailable')
        t=time.perf_counter_ns();return Endpoint(self.calls*1000,t,t,self.uuid,self.driver)
    def temperature(self):return 44
    def close(self):self.closed=True


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.config=yaml.safe_load((b.ROOT/'configs/nvidia_gpu_batch_pilot.yaml').read_text())
        self.identity=dict(name=Counter.name,uuid=Counter.uuid,driver=Counter.driver)

    def fixture(self,root):
        (root/'source.py').write_text('fixture source')
        (root/'checkpoint.pt').write_bytes(b'fixture checkpoint')
        return dict(protocol_id=self.config['protocol_id'],config=self.config,schedule=b.schedule(self.config),
            runtime=dict(precision_policy=b.POLICY,manifest='manifest',binding='binding',dataset_root='dataset'),
            expected_gpu_identity=self.identity,input_hashes={'source.py':b.digest(root/'source.py')},
            checkpoints={name:dict(path='checkpoint.pt',audit='audit',sha256=b.digest(root/'checkpoint.pt')) for name in self.config['models']})

    def test_equal_images_and_warmup_with_unequal_forward_counts(self):
        jobs=b.schedule(self.config)
        self.assertEqual(len(jobs),12);self.assertEqual(sum(j['processed_images'] for j in jobs),144000)
        for model in self.config['models']:
            for batch in [2,4]:
                rows=[j for j in jobs if j['model']==model and j['batch_size']==batch]
                self.assertEqual([j['round'] for j in rows],[1,2,3])
        for j in jobs:
            self.assertEqual(j['warmup']*j['batch_size'],40)
            self.assertEqual(j['iterations']*j['batch_size'],12000)
            self.assertEqual(j['panel_cycles'],120)
        for batch in [2,4]:
            first_models=[next(j['model'] for j in jobs if j['round']==r and j['batch_size']==batch) for r in [1,2,3]]
            self.assertEqual(set(first_models),set(self.config['models']))

    def test_unregistered_counts_batches_and_order_cannot_launch(self):
        for key,value in [('batch_sizes',[1,2,4]),('batch_sizes',[2.0,4]),('measured_images',3000),('thermal_admission',0)]:
            config=deepcopy(self.config);config[key]=value
            with self.assertRaises(ValueError):b.schedule(config)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);plan['schedule'].reverse()
            with self.assertRaisesRegex(ValueError,'twelve-job'):b.execute(plan,root,launch=lambda *a,**k:self.fail('launched'))

    def test_preview_is_device_free_and_source_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=self.fixture(root)
            for name in ['configs/nvidia_gpu_batch_pilot.yaml','docs/NVIDIA_GPU_BATCH_PILOT.md',b.EVIDENCE,'docs/analysis/nvidia-gpu-window-pilot-20261031/verification.json']:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            (root/'configs/nvidia_gpu_batch_pilot.yaml').write_text(yaml.safe_dump(self.config))
            (root/b.EVIDENCE).write_text(json.dumps(dict(status='completed',completed_count=18,
                attempts=[dict(outcome=dict(gpu_identity=self.identity)) for _ in range(18)])))
            with patch.object(b.boundary,'prepare',return_value=base),patch.object(b,'NvidiaCounter',side_effect=AssertionError('device')):
                plan=b.prepare(root)
            self.assertEqual(len(plan['schedule']),12)
            b.verify(root,plan,plan['schedule'][0]);(root/'source.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Pinned input'):b.verify(root,plan,plan['schedule'][0])

    def test_worker_normalizes_by_images_and_preserves_failed_counter(self):
        for batch,fail in [(2,False),(4,False),(4,True)]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);entry=next(j for j in plan['schedule'] if j['batch_size']==batch)
                job=root/'job.json';job.write_text(json.dumps(dict(plan=plan,entry=entry)));counter=Counter(fail)
                def inference(cfg,checkpoint,audit,manifest,binding,dataset,telemetry,system,**kwargs):
                    self.assertEqual((cfg.batch_size,cfg.warmup,cfg.iterations),(batch,40//batch,12000//batch))
                    telemetry.sample();telemetry.sample();kwargs['before_measured']()
                    start=time.perf_counter_ns();end=time.perf_counter_ns();telemetry.sample();kwargs['after_measured'](start,end)
                    return dict(schema_version='1.1',result_type='fixture',run_id='fixture',started_at_utc=datetime.now(UTC).isoformat(),
                        runtime_metadata=dict(model_name=entry['model'],device='cuda',dtype='float32',checkpoint_sha256='fixture',config={}),
                        dataset=dict(manifest_sha256='manifest',assignment_sha256='assignment',split_sha256='split',panel_sample_ids=list(range(100)),
                            unique_measured_images=100,completed_panel_cycles=120),statistics=dict(measured_images=12000,measured_batches=12000//batch),
                        batches=[dict(sample_ids=[(i*batch+j)%100 for j in range(batch)],batch_size_actual=batch) for i in range(12000//batch)])
                with patch.object(b,'NvidiaCounter',return_value=counter),patch.object(b,'power_context',return_value=[]), \
                     patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
                     patch('torch.cuda.get_device_name',return_value=counter.name),patch('torch.__version__','2.14.0+cu126'), \
                     patch('torch.version.cuda','12.6'),patch('energy_benchmark.benchmark.real_data.run_real_data',side_effect=inference):
                    outcome=b.worker(job,root)
                self.assertTrue(counter.closed);self.assertEqual(counter.calls,3)
                self.assertTrue(Path(outcome['inference_json']).exists());self.assertTrue(Path(outcome['inference_csv']).exists())
                self.assertEqual(outcome['status'],'energy_unavailable' if fail else 'completed')
                if not fail:self.assertAlmostEqual(outcome['energy']['energy_j_per_processed_image'],1/12000)

    def test_grouping_separates_batch_latency_from_per_image_time(self):
        attempts=[]
        for batch in [2,4]:
            for round_index in range(3):
                outcome=dict(run_id=f'{batch}-{round_index}',entry=dict(round=round_index+1),
                    energy=dict(energy_j=1200,energy_j_per_processed_image=.1,boundary_gap_upper_bound_s=.001),
                    statistics=dict(wall_clock_measured_duration_s=12,mean_latency_ms=2*batch,summed_inference_duration_s=24),
                    temperatures_c=[44]*3,endpoint_call_envelopes_ns=[])
                attempts.append(dict(model='resnet18',batch_size=batch,status='completed',outcome=outcome))
        groups=b.group_summary(attempts,self.config)
        for g in groups[:2]:
            self.assertEqual(g['metrics']['forward_ms_per_image']['mean'],2)
            self.assertEqual(g['metrics']['mean_forward_batch_ms']['mean'],2*g['batch_size'])
            self.assertEqual(g['metrics']['device_energy_j_per_image']['sample_cv_percent'],0)
        self.assertTrue(all(g['status']=='incomplete' for g in groups[2:]))

    def test_parent_retains_all_jobs_or_stops_on_first_failure(self):
        for fail in [False,True]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);calls=[]
                def launch(path,timeout,**kwargs):
                    calls.append(path);self.assertEqual(kwargs['module'],b.MODULE);self.assertEqual(timeout,1800)
                    if fail:raise RuntimeError('out of memory fixture')
                    entry=json.loads(path.read_text())['entry']
                    outcome=dict(entry=entry,status='completed',processed_images=12000,gpu_identity=self.identity,
                        run_id=str(entry['sequence_index']),energy=dict(energy_j=1200,energy_j_per_processed_image=.1,boundary_gap_upper_bound_s=.001),
                        statistics=dict(wall_clock_measured_duration_s=12,mean_latency_ms=2,summed_inference_duration_s=6),
                        temperatures_c=[44]*3,endpoint_call_envelopes_ns=[])
                    b.save(path.parent/'outcome.json',outcome)
                result=b.execute(plan,root,launch=launch)
                self.assertEqual(len(calls),1 if fail else 12)
                self.assertEqual(result['completed_count'],0 if fail else 12)
                self.assertEqual(result['failed_count'],1 if fail else 0)
                self.assertEqual(result['not_attempted_count'],11 if fail else 0)
                if not fail:self.assertTrue(all(g['completed_repeats']==3 for g in result['groups']))


if __name__=='__main__':unittest.main()
