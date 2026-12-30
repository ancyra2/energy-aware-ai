"""Memory scan registration and failure inventory; no real models or GPU access."""
from copy import deepcopy
from datetime import UTC,datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from energy_benchmark.benchmark import nvidia_gpu_feasibility as f


class Counter:
    name='NVIDIA GeForce RTX 3050 Laptop GPU';uuid='GPU-fixture';driver='fixture'
    closed=False
    def read(self):raise AssertionError('No energy reads permitted')
    def temperature(self):return 44
    def close(self):self.closed=True


class FeasibilityTests(unittest.TestCase):
    def setUp(self):
        self.config=yaml.safe_load((f.ROOT/'configs/nvidia_gpu_feasibility.yaml').read_text())
        self.identity=dict(name=Counter.name,uuid=Counter.uuid,driver=Counter.driver)

    def fixture(self,root):
        (root/'source.py').write_text('fixture source');(root/'checkpoint.pt').write_bytes(b'fixture checkpoint')
        scan,draft=f.schedules(self.config)
        return dict(protocol_id=self.config['protocol_id'],config=self.config,schedule=scan,main_campaign_draft=draft,
            runtime=dict(precision_policy=f.POLICY,manifest='manifest',binding='binding',dataset_root='dataset'),
            expected_gpu_identity=self.identity,input_hashes={'source.py':f.inputs.digest(root/'source.py')},
            checkpoints={n:dict(path='checkpoint.pt',audit='audit',sha256=f.inputs.digest(root/'checkpoint.pt')) for n in self.config['models']})

    def test_scan_and_draft_counts_coverage_and_matched_work(self):
        scan,draft=f.schedules(self.config)
        self.assertEqual(len(scan),60);self.assertEqual(len(draft),180)
        for model in f.CHECKPOINT_MODELS:
            for batch in [1,2,4]:
                row,=[j for j in scan if j['model']==model and j['batch_size']==batch]
                self.assertEqual(row['warmup']*batch,40);self.assertEqual(row['iterations']*batch,8)
                rows=[j for j in draft if j['model']==model and j['batch_size']==batch]
                self.assertEqual(len(rows),3)
                self.assertTrue(all(j['warmup']*batch==40 and j['iterations']*batch==12000 for j in rows))
        c=deepcopy(self.config);c['measured_images']=12000
        with self.assertRaises(ValueError):f.schedules(c)

    def test_prepare_has_no_device_access_and_source_changes_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);base=self.fixture(root)
            paths=['configs/nvidia_gpu_feasibility.yaml','docs/NVIDIA_GPU_FEASIBILITY.md','docs/NVIDIA_GPU_CAMPAIGN_DRAFT.md',
                f.EVIDENCE,'docs/analysis/nvidia-gpu-batch-pilot-20261031/verification.json']
            for name in paths:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            (root/paths[0]).write_text(yaml.safe_dump(self.config))
            (root/f.EVIDENCE).write_text(json.dumps(dict(status='completed',completed_count=12,
                attempts=[dict(outcome=dict(gpu_identity=self.identity)) for _ in range(12)])))
            with patch.object(f.inputs,'prepare',return_value=base),patch.object(f,'NvidiaCounter',side_effect=AssertionError('device')):
                plan=f.prepare(root)
            self.assertFalse(plan['campaign_execution_enabled']);self.assertFalse(plan['energy_collection'])
            f.verify(root,plan,plan['schedule'][0]);(root/'source.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'Pinned input'):f.verify(root,plan,plan['schedule'][0])

    def test_unavailable_memory_is_null_with_reason(self):
        import torch
        with patch('torch.cuda.max_memory_allocated',side_effect=RuntimeError('missing')), \
             patch('torch.cuda.max_memory_reserved',return_value=123),patch('torch.cuda.mem_get_info',return_value=(4,8)):
            r=f.memory_snapshot(torch)
        self.assertIsNone(r['peak_tensor_allocated_bytes'])
        self.assertIn('missing',r['peak_tensor_allocated_bytes_reason'])
        self.assertEqual(r['peak_allocator_reserved_bytes'],123);self.assertEqual(r['global_free_total_bytes'],[4,8])

    def test_worker_records_peaks_without_energy_and_retains_oom(self):
        import torch
        for batch,oom in [(1,False),(2,False),(4,False),(4,True)]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);entry=next(j for j in plan['schedule'] if j['batch_size']==batch)
                job=root/'job.json';job.write_text(json.dumps(dict(plan=plan,entry=entry)));counter=Counter();events=[]
                def inference(cfg,checkpoint,audit,manifest,binding,dataset,telemetry,system,**kwargs):
                    events.append('inference')
                    self.assertEqual((cfg.batch_size,cfg.warmup,cfg.iterations),(batch,40//batch,8//batch))
                    if oom:raise torch.OutOfMemoryError('fixture CUDA out of memory')
                    for _ in range(3):telemetry.sample()
                    return dict(schema_version='1.1',result_type='fixture',run_id='fixture',started_at_utc=datetime.now(UTC).isoformat(),
                        runtime_metadata=dict(model_name=entry['model'],device='cuda',dtype='float32',checkpoint_sha256='fixture',config={}),
                        dataset=dict(manifest_sha256='manifest',panel_sample_ids=list(range(100))),
                        statistics=dict(measured_images=8,measured_batches=8//batch),
                        batches=[dict(sample_ids=list(range(i*batch,(i+1)*batch)),batch_size_actual=batch) for i in range(8//batch)])
                old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                    torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
                with patch.object(f,'NvidiaCounter',return_value=counter),patch.object(f.inputs,'power_context',return_value=[]), \
                     patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
                     patch('torch.cuda.get_device_name',return_value=counter.name),patch('torch.__version__','2.14.0+cu126'),patch('torch.version.cuda','12.6'), \
                     patch('torch.cuda.max_memory_allocated',return_value=1000),patch('torch.cuda.max_memory_reserved',return_value=2000), \
                     patch('torch.cuda.mem_get_info',return_value=(3000,4000)), \
                     patch('torch.cuda.reset_peak_memory_stats',side_effect=lambda *a:events.append('reset')), \
                     patch('energy_benchmark.benchmark.real_data.run_real_data',side_effect=inference):
                    result=f.worker(job,root)
                self.assertEqual(events,['reset','inference']);self.assertTrue(counter.closed)
                self.assertEqual(result['status'],'out_of_memory' if oom else 'completed')
                self.assertFalse(result['energy_collection']);self.assertNotIn('energy',result)
                self.assertEqual(result['memory_after']['peak_tensor_allocated_bytes'],1000)
                if not oom:self.assertTrue(Path(result['inference_json']).exists())
                else:self.assertIn('out of memory',result['reason'])
                self.assertEqual(old,(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                    torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic))

    def test_missing_cuda_retains_abort_without_model_or_memory_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);job=root/'job.json';job.write_text(json.dumps(dict(plan=plan,entry=plan['schedule'][0])))
            with patch('torch.cuda.is_available',return_value=False),patch.object(f,'memory_snapshot',side_effect=AssertionError('memory')), \
                 patch.object(f,'NvidiaCounter',side_effect=AssertionError('NVML')):
                with self.assertRaisesRegex(ValueError,'exactly one'):f.worker(job,root)
            outcome=json.loads((root/'outcome.json').read_text())
            self.assertEqual(outcome['status'],'aborted');self.assertIsNone(outcome['memory_after'])

    def test_parent_continues_oom_but_stops_infrastructure_failure(self):
        for failure in ['none','oom','infrastructure']:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);calls=[]
                def launch(path,timeout,**kwargs):
                    calls.append(path);self.assertEqual(kwargs['module'],f.MODULE)
                    if failure=='infrastructure':raise RuntimeError('fixture worker failed')
                    entry=json.loads(path.read_text())['entry']
                    status='out_of_memory' if failure=='oom' and len(calls)==1 else 'completed'
                    f.save(path.parent/'outcome.json',dict(entry=entry,status=status,reason=None,gpu_identity=self.identity))
                r=f.execute(plan,root,launch=launch)
                self.assertEqual(len(calls),1 if failure=='infrastructure' else 60)
                self.assertEqual(r['out_of_memory_count'],1 if failure=='oom' else 0)
                self.assertEqual(r['completed_count'],0 if failure=='infrastructure' else 59 if failure=='oom' else 60)
                self.assertEqual(r['not_attempted_count'],59 if failure=='infrastructure' else 0)
                self.assertEqual(r['status'],'aborted' if failure=='infrastructure' else 'completed_with_unavailable_conditions' if failure=='oom' else 'completed')
                summary=json.loads(Path(r['summary_file']).read_text());self.assertFalse(summary['main_campaign_enabled'])

    def test_main_draft_cannot_be_substituted_as_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);plan['schedule']=plan['main_campaign_draft']
            with self.assertRaisesRegex(ValueError,'sixty short'):
                f.execute(plan,root,launch=lambda *a,**k:self.fail('main campaign launched'))


if __name__=='__main__':unittest.main()
