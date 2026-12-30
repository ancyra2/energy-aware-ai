"""Pure registration/fake-dispatch/mocked CUDA memory coverage; no real inference."""
from copy import deepcopy
from datetime import UTC,datetime
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
from energy_benchmark.benchmark import nvidia_large_batch_feasibility as f


class Counter:
    name='NVIDIA GeForce RTX 3050 Laptop GPU';uuid='GPU-fixture';driver='fixture'
    def __init__(self):self.closed=False
    def read(self):raise AssertionError('Energy read forbidden')
    def temperature(self):return 44
    def close(self):self.closed=True


class LargeBatchTests(unittest.TestCase):
    def setUp(self):
        self.config=f.fixed_config()
        self.identity=dict(name=Counter.name,uuid=Counter.uuid,driver=Counter.driver)
        self.env=dict(os='Linux',architecture='x86_64',python='3.14.4',kernel='fixture',cpu_model='fixture',
            packages=f.base.VERSIONS,runtime_environment={k:None for k in f.base.ENV_KEYS})

    def fixture(self,root):
        (root/'source.py').write_text('fixture');(root/'checkpoint.pt').write_bytes(b'fixture')
        return dict(protocol_id=f.PROTOCOL,config=self.config,schedule=f.schedule(self.config),
            runtime=dict(precision_policy=f.POLICY,manifest='manifest',binding='binding',dataset_root='dataset'),
            input_hashes={'source.py':f.digest(root/'source.py')},expected_gpu_identity=self.identity,
            environment=self.env,scope=dict(memory_peak_scope='fixture reset before checkpoint load'),
            panel=[dict(sample_id=i) for i in range(128)],energy_collection=False,main_campaign_enabled=False,
            checkpoints={n:dict(path='checkpoint.pt',audit='audit',sha256=f.digest(root/'checkpoint.pt')) for n in self.config['models']})

    def registered(self,root,plan):
        with patch.object(f.base,'environment',return_value=self.env):f.register(plan,root)
        return root/f.REGISTRATION/'plan.json'

    def claimed_job(self,root,plan,path,entry):
        _,seal=f.load_registration(path,root);folder=root/'outputs';directory=folder/f"attempt_{entry['sequence_index']:03d}";directory.mkdir(parents=True)
        f.save(path.parent/'claim.json',dict(output_directory=str(folder),plan_sha256=seal['plan_sha256']))
        job=directory/'job.json';f.save(job,dict(plan=plan,entry=entry,registration_plan=str(path),plan_sha256=seal['plan_sha256']))
        return job

    def outcome(self,plan,job,status='completed'):
        return dict(entry=job['entry'],status=status,reason='fixture OOM' if status=='out_of_memory' else None,
            gpu_identity=self.identity,registration_plan_sha256=job['plan_sha256'],
            checkpoint_sha256=plan['checkpoints'][job['entry']['model']]['sha256'],energy_collection=False,
            processed_images=128,measured_batches=job['entry']['iterations'],
            memory_after=dict(peak_tensor_allocated_bytes=1000,peak_allocator_reserved_bytes=2000))

    def test_exact_schedule_and_non_executable_long_guard(self):
        s=f.schedule(self.config)
        self.assertEqual(len(s),100);self.assertEqual({j['batch_size'] for j in s},{4,8,16,32,64})
        self.assertEqual(sum(j['processed_images'] for j in s),12800)
        self.assertEqual(sum(j['warmup']*j['batch_size'] for j in s),25600)
        for j in s:
            self.assertEqual(j['iterations']*j['batch_size'],128)
            self.assertEqual(j['warmup']*j['batch_size'],256)
        for key,v in [('measured_images',12288),('warmup_images',40),('energy_collection',True),('panel_images',100),('batch_sizes',[4,8,16,32,True])]:
            c=deepcopy(self.config);c[key]=v
            with self.assertRaises(ValueError):f.schedule(c)
        with tempfile.TemporaryDirectory() as tmp:
            p=self.fixture(Path(tmp));p['main_campaign_enabled']=True
            with self.assertRaisesRegex(ValueError,'100 short'):f.expected_schedule(p)

    def test_exclusive_registration_snapshot_and_live_source_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
            self.assertEqual(f.load_registration(path,root)[0],plan)
            with self.assertRaises(FileExistsError):self.registered(root,plan)
            (root/'source.py').write_text('changed')
            with patch.object(f.base,'environment',return_value=self.env),patch.object(f,'NvidiaCounter',side_effect=AssertionError('GPU access')):
                with self.assertRaisesRegex(ValueError,'Pinned input'):f.execute(path,root,launch=lambda *a,**k:self.fail('launched'))
            self.assertFalse(path.with_name('claim.json').exists())
            (path.parent/'inputs/source.py').write_text('tampered')
            with self.assertRaisesRegex(ValueError,'snapshot changed'):f.load_registration(path,root)

    def test_prepare_uses_new_panel_metadata_without_cuda(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=self.fixture(root)
            panel=[]
            for i in range(128):
                p=root/'dataset'/str(i);p.parent.mkdir(exist_ok=True);p.write_bytes(bytes([i]))
                panel.append(dict(sample_id=i,split='test',split_position=i,relative_path=str(i),file_sha256=f.digest(p)))
            (root/'manifest').write_text(json.dumps(dict(samples=panel)))
            for name in (f.CONFIG,f.DOC,f.REVIEW,'src/energy_benchmark/benchmark/nvidia_large_batch_feasibility.py','tests/test_nvidia_large_batch_feasibility.py',str(f.base.REGISTRATION/'plan.json'),str(f.base.REGISTRATION/'seal.json')):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            (root/f.CONFIG).write_text(yaml.safe_dump(self.config))
            with patch.object(f.base,'load_registration',return_value=(old,dict(plan_sha256=f.BASE_PLAN_SHA256))), \
                 patch.object(f.base,'verify'),patch.object(f.base,'environment',return_value=self.env), \
                 patch.object(f,'NvidiaCounter',side_effect=AssertionError('GPU access')):
                plan=f.prepare(root)
            self.assertEqual([p['sample_id'] for p in plan['panel']],list(range(128)))
            self.assertEqual(plan['future_long_design']['status'],'non_executable_pending_memory_review')
            self.assertFalse(plan['energy_collection']);self.assertFalse(plan['main_campaign_enabled'])

    def test_complete_dispatch_and_oom_inventory_no_retry_or_skipping(self):
        for fail in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan);calls=[]
                def launch(p,timeout,**kwargs):
                    calls.append(p);self.assertEqual(timeout,1800);self.assertEqual(kwargs['module'],f.MODULE)
                    job=json.loads(p.read_text());f.save(p.parent/'outcome.json',self.outcome(plan,job,'out_of_memory' if fail and len(calls)==1 else 'completed'))
                with patch.object(f.base,'environment',return_value=self.env),patch.object(f,'NvidiaCounter',side_effect=AssertionError('Parent GPU read')):
                    result=f.execute(path,root,launch=launch)
                    with self.assertRaisesRegex(ValueError,'already claimed'):f.execute(path,root,launch=launch)
                self.assertEqual(len(calls),100);self.assertEqual(result['completed_count'],99 if fail else 100)
                self.assertEqual(result['out_of_memory_count'],int(fail));self.assertEqual(result['infrastructure_failure_count'],0)
                self.assertEqual(result['not_attempted_count'],0)
                s=json.loads(Path(result['summary_file']).read_text());self.assertEqual(len(s['conditions']),100)
                self.assertFalse(s['energy_collection']);self.assertFalse(s['main_campaign_enabled'])
                self.assertEqual([a['sequence_index'] for a in s['attempts']],list(range(1,101)))

    def test_partial_output_and_infrastructure_error_preserve_claim_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
            def launch(p,*args,**kwargs):
                (p.parent/'outcome.json').write_text('{"status":');raise RuntimeError('interrupted')
            with patch.object(f.base,'environment',return_value=self.env):r=f.execute(path,root,launch=launch)
            self.assertEqual((r['failed_count'],r['not_attempted_count']),(1,99));self.assertEqual(r['status'],'aborted')
            s=json.loads(Path(r['summary_file']).read_text());a=s['attempts'][0]
            self.assertIn('JSONDecodeError',a['outcome_read_error']);self.assertEqual(Path(a['outcome_file']).read_text(),'{"status":')
            self.assertTrue(path.with_name('claim.json').exists())

    def test_worker_exclusive_claim_and_job_linkage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan);job=self.claimed_job(root,plan,path,plan['schedule'][0])
            with patch.object(f.base,'environment',return_value=self.env),patch.object(f,'_run_worker',return_value={'fixture':True}) as run:
                self.assertEqual(f.worker(job,root),{'fixture':True})
                with self.assertRaises(FileExistsError):f.worker(job,root)
            self.assertEqual(run.call_count,1)

    def test_mocked_worker_all_batch_sizes_exact_images_peaks_no_energy(self):
        import torch
        for batch,oom in [(4,False),(8,False),(16,False),(32,False),(64,False),(64,True)]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
                entry=next(j for j in plan['schedule'] if j['batch_size']==batch);job=self.claimed_job(root,plan,path,entry)
                counter=Counter()
                def inference(cfg,*args,**kwargs):
                    self.assertEqual((cfg.batch_size,cfg.warmup,cfg.iterations),(batch,256//batch,128//batch))
                    self.assertEqual(kwargs['panel_images'],128)
                    if oom:raise torch.OutOfMemoryError('fixture OOM')
                    telemetry=args[-2];telemetry.sample();telemetry.sample();telemetry.sample()
                    return dict(schema_version='1.1',result_type='fixture',run_id='fixture',started_at_utc=datetime.now(UTC).isoformat(),
                        runtime_metadata=dict(model_name=entry['model'],device='cuda',dtype='float32',checkpoint_sha256=plan['checkpoints'][entry['model']]['sha256'],config=cfg.__dict__),
                        dataset=dict(manifest_sha256="fixture",panel_sample_ids=list(range(128)),unique_measured_images=128,completed_panel_cycles=1),
                        statistics=dict(measured_images=128,measured_batches=128//batch),
                        batches=[dict(batch_size_actual=batch,sample_ids=list(range(i*batch,(i+1)*batch))) for i in range(128//batch)])
                with patch.object(f.base,'environment',return_value=self.env),patch.object(f,'NvidiaCounter',return_value=counter), \
                     patch.object(f,'power_context',return_value=[]),patch.object(f,'memory_snapshot',return_value=dict(peak_tensor_allocated_bytes=1000,peak_allocator_reserved_bytes=2000,global_free_total_bytes=[4,8])), \
                     patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.get_device_name',return_value=counter.name), \
                     patch('torch.__version__','2.14.0+cu126'),patch('torch.version.cuda','12.6'),patch('torch.cuda.reset_peak_memory_stats'), \
                     patch('energy_benchmark.benchmark.real_data.run_real_data',side_effect=inference):
                    o=f.worker(job,root)
                self.assertEqual(o['status'],'out_of_memory' if oom else 'completed');self.assertTrue(counter.closed)
                self.assertFalse(o['energy_collection']);self.assertEqual(o['memory_after']['peak_allocator_reserved_bytes'],2000)
                self.assertTrue((job.parent/'outcome.json').exists())
                if not oom:self.assertTrue(Path(o['inference_json']).exists())

    def test_returned_invalid_peaks_workload_domain_and_seal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);job=dict(entry=plan['schedule'][0],plan_sha256='fixture');seal=dict(plan_sha256='fixture')
            o=self.outcome(plan,job);f.validate_outcome(plan,job['entry'],o,seal)
            for mode in ('peak','images','energy','identity','seal'):
                changed=deepcopy(o)
                if mode=='peak':changed['memory_after']['peak_tensor_allocated_bytes']=None
                elif mode=='images':changed['processed_images']=12288
                elif mode=='energy':changed['energy_collection']=True
                elif mode=='identity':changed['gpu_identity']['uuid']='wrong'
                else:changed['registration_plan_sha256']='wrong'
                with self.assertRaises(ValueError):f.validate_outcome(plan,job['entry'],changed,seal)

    def test_worker_without_cuda_retains_unavailable_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan);job=self.claimed_job(root,plan,path,plan['schedule'][0])
            with patch.object(f.base,'environment',return_value=self.env),patch('torch.cuda.is_available',return_value=False), \
                 patch.object(f,'memory_snapshot',side_effect=AssertionError('memory access')),patch.object(f,'NvidiaCounter',side_effect=AssertionError('GPU access')):
                with self.assertRaisesRegex(ValueError,'exactly one'):f.worker(job,root)
            o=json.loads((job.parent/'outcome.json').read_text());self.assertEqual(o['status'],'aborted');self.assertIsNone(o['memory_after'])


if __name__=='__main__':unittest.main()
