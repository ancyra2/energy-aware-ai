"""Window registration, normalization, failure and preservation; no GPU workload."""
from copy import deepcopy
from datetime import UTC,datetime
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import yaml

from energy_benchmark.benchmark import nvidia_gpu_window as w
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint as Endpoint,NvmlError


class Counter:
    name='NVIDIA GeForce RTX 3050 Laptop GPU';uuid='GPU-fixture';driver='fixture'
    def __init__(self,fail=False):self.calls=0;self.closed=False;self.fail=fail
    def read(self):
        self.calls+=1
        if self.fail and self.calls==3:raise NvmlError('end unavailable')
        t=time.perf_counter_ns()
        return Endpoint(self.calls*1000,t,t,self.uuid,self.driver)
    def temperature(self):return 44
    def close(self):self.closed=True


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.config=yaml.safe_load((w.ROOT/'configs/nvidia_gpu_window_pilot.yaml').read_text())
        self.identity=dict(name=Counter.name,uuid=Counter.uuid,driver=Counter.driver)

    def fixture(self,root):
        (root/'source.py').write_text('fixture source')
        (root/'checkpoint.pt').write_bytes(b'fixture checkpoint')
        return dict(protocol_id=self.config['protocol_id'],config=self.config,
            schedule=w.schedule(self.config),expected_gpu_identity=self.identity,
            runtime=dict(precision_policy=w.POLICY,manifest='manifest',binding='binding',dataset_root='dataset'),
            input_hashes={'source.py':w.digest(root/'source.py')},
            checkpoints={name:dict(path='checkpoint.pt',audit='audit',sha256=w.digest(root/'checkpoint.pt')) for name in self.config['models']})

    def test_equal_cell_coverage_rotated_order_and_exact_counts(self):
        jobs=w.schedule(self.config)
        self.assertEqual(len(jobs),18);self.assertEqual(sum(j['iterations'] for j in jobs),91800)
        for model in self.config['models']:
            for count in [300,3000,12000]:
                rows=[j for j in jobs if j['model']==model and j['iterations']==count]
                self.assertEqual([j['round'] for j in rows],[1,2,3])
                self.assertTrue(all(j['panel_cycles']*100==count and j['warmup']==40 for j in rows))
        for round_index,order in enumerate([[300,3000,12000],[3000,12000,300],[12000,300,3000]]):
            self.assertEqual([jobs[round_index*6+i]['iterations'] for i in [0,2,4]],order)

    def test_unregistered_changes_fail_before_execution(self):
        for key,value in [('measured_images',[300,3000,12001]),('repeats',4),('thermal_admission',0),('warmup_images',400)]:
            config=deepcopy(self.config);config[key]=value
            with self.assertRaises(ValueError):w.schedule(config)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);plan['schedule'].pop()
            with self.assertRaisesRegex(ValueError,'eighteen-job'):
                w.execute(plan,root,launch=lambda *a,**k:self.fail('launched'))

    def test_prepare_never_reads_device_or_loads_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=self.fixture(root)
            for name in ['configs/nvidia_gpu_window_pilot.yaml','docs/NVIDIA_GPU_WINDOW_PILOT.md',w.EVIDENCE,'docs/analysis/nvidia-gpu-observer-pilot-20261031/verification.json']:
                path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('{}')
            (root/'configs/nvidia_gpu_window_pilot.yaml').write_text(yaml.safe_dump(self.config))
            (root/w.EVIDENCE).write_text(json.dumps(dict(status='completed',completed_count=8,
                attempts=[dict(outcome=dict(gpu_identity=self.identity)) for _ in range(8)])))
            with patch.object(w.boundary,'prepare',return_value=base),patch.object(w,'NvidiaCounter',side_effect=AssertionError('device access')):
                plan=w.prepare(root)
            self.assertEqual(plan['status'],'planned_only_no_hardware_workload')
            self.assertFalse(plan['automatic_window_selection'])
            self.assertEqual(len(plan['schedule']),18)

    def test_hash_and_actual_entry_changes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);entry=plan['schedule'][0]
            w.verify(root,plan,entry)
            changed=dict(entry,iterations=600)
            with self.assertRaisesRegex(ValueError,'Unregistered'):w.verify(root,plan,changed)
            (root/'source.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Pinned input'):w.verify(root,plan,entry)

    def test_sample_sd_cv_and_partial_results_are_explicit(self):
        result=w.describe([1,2,3])
        self.assertEqual((result['mean'],result['sample_sd'],result['sample_cv_percent']),(2,1,50))
        self.assertIsNone(w.describe([])['mean'])
        self.assertIsNone(w.describe([1])['sample_sd'])
        with self.assertRaises(ValueError):w.describe([float('nan')])
        groups=w.group_summary([],self.config)
        self.assertEqual(len(groups),6);self.assertTrue(all(g['status']=='incomplete' for g in groups))

    def test_worker_uses_actual_long_denominator_and_preserves_stop_failure(self):
        import torch
        for count,fail in [(3000,False),(12000,False),(3000,True)]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root)
                entry=next(j for j in plan['schedule'] if j['iterations']==count)
                job=root/'job.json';job.write_text(json.dumps(dict(plan=plan,entry=entry)))
                counter=Counter(fail)
                def inference(cfg,checkpoint,audit,manifest,binding,dataset,telemetry,system,**kwargs):
                    self.assertEqual((cfg.device,cfg.warmup,cfg.iterations,cfg.threads),('cuda',40,count,4))
                    telemetry.sample();telemetry.sample();kwargs['before_measured']()
                    start=time.perf_counter_ns();end=time.perf_counter_ns()
                    telemetry.sample();kwargs['after_measured'](start,end)
                    return dict(schema_version='1.1',result_type='fixture',run_id='fixture',
                        started_at_utc=datetime.now(UTC).isoformat(),
                        runtime_metadata=dict(model_name=entry['model'],device='cuda',dtype='float32',checkpoint_sha256='fixture',config={}),
                        dataset=dict(manifest_sha256='manifest',assignment_sha256='assignment',split_sha256='split',panel_sample_ids=list(range(100)),
                            unique_measured_images=100,completed_panel_cycles=count//100),
                        statistics=dict(measured_images=count),batches=[dict(sample_ids=[i%100]) for i in range(count)])
                old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                     torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
                with patch.object(w,'NvidiaCounter',return_value=counter),patch.object(w,'power_context',return_value=[]), \
                     patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
                     patch('torch.cuda.get_device_name',return_value=counter.name),patch('torch.__version__','2.14.0+cu126'), \
                     patch('torch.version.cuda','12.6'),patch('energy_benchmark.benchmark.real_data.run_real_data',side_effect=inference):
                    outcome=w.worker(job,root)
                self.assertEqual(outcome['status'],'energy_unavailable' if fail else 'completed')
                self.assertEqual(outcome['processed_images'],count)
                self.assertTrue(Path(outcome['inference_json']).is_file());self.assertTrue(Path(outcome['inference_csv']).is_file())
                self.assertTrue(counter.closed);self.assertEqual(counter.calls,3)
                if not fail:self.assertAlmostEqual(outcome['energy']['energy_j_per_processed_image'],1/count)
                self.assertEqual(old,(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                     torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic))

    def test_identity_change_stops_before_capability_read_and_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);plan['expected_gpu_identity']=dict(self.identity,driver='other')
            job=root/'job.json';job.write_text(json.dumps(dict(plan=plan,entry=plan['schedule'][0])))
            c=Counter()
            with patch.object(w,'NvidiaCounter',return_value=c),patch('torch.cuda.is_available',return_value=True), \
                 patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.get_device_name',return_value=c.name), \
                 patch('torch.__version__','2.14.0+cu126'),patch('torch.version.cuda','12.6'), \
                 patch('energy_benchmark.benchmark.real_data.run_real_data',side_effect=AssertionError('inference')):
                with self.assertRaisesRegex(ValueError,'UUID/driver'):w.worker(job,root)
            self.assertEqual(c.calls,0);self.assertTrue(c.closed)
            records=[json.loads(p.read_text()) for p in root.glob('*aborted*.json')]
            self.assertEqual(len(records),1);self.assertEqual(records[0]['status'],'aborted')

    def test_parent_complete_and_first_failure_preserve_all_counts(self):
        for fail in [False,True]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);calls=[]
                def launch(path,timeout,**kwargs):
                    calls.append(path);self.assertEqual(timeout,1800);self.assertEqual(kwargs['module'],w.MODULE)
                    if fail:raise RuntimeError('fixture failure')
                    entry=json.loads(path.read_text())['entry'];n=entry['iterations']
                    outcome=dict(entry=entry,status='completed',processed_images=n,gpu_identity=self.identity,
                        run_id=str(entry['sequence_index']),energy=dict(energy_j=2*n,energy_j_per_processed_image=2,boundary_gap_upper_bound_s=.001),
                        statistics=dict(wall_clock_measured_duration_s=n/100,mean_latency_ms=3),
                        temperatures_c=[44]*3,endpoint_call_envelopes_ns=[])
                    w.save(path.parent/'outcome.json',outcome)
                result=w.execute(plan,root,launch=launch)
                self.assertEqual(len(calls),1 if fail else 18)
                self.assertEqual(result['completed_count'],0 if fail else 18)
                self.assertEqual(result['failed_count'],1 if fail else 0)
                self.assertEqual(result['not_attempted_count'],17 if fail else 0)
                if not fail:
                    for group in result['groups']:
                        self.assertEqual(group['completed_repeats'],3)
                        self.assertEqual(group['metrics']['device_energy_j_per_image']['mean'],2)
                        self.assertEqual(group['metrics']['device_energy_j_per_image']['sample_cv_percent'],0)
                folder=Path(result['summary_file']).parent
                self.assertEqual((folder/'inputs/source.py').read_text(),'fixture source')


if __name__=='__main__':unittest.main()
