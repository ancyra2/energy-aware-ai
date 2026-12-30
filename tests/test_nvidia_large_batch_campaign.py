"""Registration, single-use dispatch and mocked GPU lifecycle; no hardware work."""
from copy import deepcopy
from datetime import UTC,datetime
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import yaml
from energy_benchmark.benchmark import nvidia_large_batch_campaign as c
from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint as Endpoint,NvmlError


class Counter:
    name='NVIDIA GeForce RTX 3050 Laptop GPU';uuid='GPU-fixture';driver='fixture'
    def __init__(self,fail=False):self.calls=0;self.closed=False;self.fail=fail
    def read(self):
        self.calls+=1
        if self.fail and self.calls==3:raise NvmlError('stop unavailable')
        t=time.perf_counter_ns();return Endpoint(self.calls*1000,t,t,self.uuid,self.driver)
    def temperature(self):return 44
    def close(self):self.closed=True


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.env=dict(os='Linux',architecture='x86_64',python='3.14.4',kernel='fixture',
            cpu_model='fixture',packages=c.VERSIONS,runtime_environment={k:None for k in c.ENV_KEYS})
        self.identity=dict(name=Counter.name,uuid=Counter.uuid,driver=Counter.driver)
        self.base=yaml.safe_load((c.ROOT/'configs/nvidia_large_batch_feasibility_v2.yaml').read_text())

    def fixture(self,root):
        (root/'source.py').write_text('fixture source');(root/'checkpoint.pt').write_bytes(b'fixture checkpoint')
        return dict(protocol_id=c.PROTOCOL,config=c.main_config(self.base,self.identity),base_protocol_config=self.base,
            schedule=c.long_schedule(self.base),runtime=dict(precision_policy=c.POLICY,manifest='manifest',binding='binding',dataset_root='dataset'),
            checkpoints={n:dict(path='checkpoint.pt',audit='audit',sha256=c.digest(root/'checkpoint.pt')) for n in self.base['models']},
            expected_gpu_identity=self.identity,input_hashes={'source.py':c.digest(root/'source.py')},
            environment=self.env,scope={},registered_at_utc=datetime.now(UTC).isoformat())

    def registered(self,root,plan):
        with patch.object(c,'environment',return_value=self.env):c.register(plan,root)
        return root/c.REGISTRATION/'plan.json'

    def outcome(self,plan,entry,seal):
        batch=entry['batch_size']
        return dict(entry=entry,status='completed',run_id=str(entry['sequence_index']),
            registration_plan_sha256=seal,processed_images=12288,gpu_identity=self.identity,
            checkpoint_sha256=plan['checkpoints'][entry['model']]['sha256'],
            statistics=dict(measured_images=12288,measured_batches=12288//batch,
                wall_clock_measured_duration_s=12,summed_inference_duration_s=6,mean_latency_ms=.5*batch),
            dataset=dict(unique_measured_images=128,completed_panel_cycles=96),
            energy=dict(status='available_under_counter_continuity_assumption',domain='nvml_device_energy',
                source='nvidia_nvml_total_energy_consumption',source_kind='hardware_reported_counter',
                energy_j=12,energy_j_per_processed_image=12/12288,boundary_gap_upper_bound_s=.001),
            temperatures_c=[44,None,50],endpoint_call_envelopes_ns=[])

    def test_registered_coverage_and_matched_counts_cannot_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=self.fixture(Path(tmp));jobs=c.expected_schedule(plan)
            self.assertEqual(len(jobs),240)
            self.assertEqual({j['batch_size'] for j in jobs},{8,16,32,64})
            self.assertEqual(sum(j['iterations'] for j in jobs),172800)
            for round_id in (1,2,3):
                for wave in (1,2,3,4):
                    group=[j for j in jobs if j['round']==round_id and j['wave']==wave]
                    self.assertEqual(len(group),20);self.assertEqual(len({j['model'] for j in group}),20)
            self.assertEqual(sum(j['iterations']*j['batch_size'] for j in jobs),2949120)
            for model in self.base['models']:
                for batch in [8,16,32,64]:
                    rows=[j for j in jobs if j['model']==model and j['batch_size']==batch]
                    self.assertEqual([r['round'] for r in rows],[1,2,3])
                    self.assertTrue(all(j['warmup']*batch==256 for j in rows))
            plan['schedule'][0]['iterations']=3
            with self.assertRaises(ValueError):c.expected_schedule(plan)

    def test_environment_drift_is_rejected(self):
        c.validate_environment(self.env)
        changed=deepcopy(self.env);changed['kernel']='changed'
        with self.assertRaisesRegex(ValueError,'environment changed'):c.validate_environment(changed,self.env)
        changed['packages']['torch']='2.14.0+cpu'
        with self.assertRaisesRegex(ValueError,'package versions'):c.validate_environment(changed)

    def test_exclusive_registration_and_snapshot_seal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
            actual,seal=c.load_registration(path,root);self.assertEqual(actual,plan)
            with self.assertRaises(FileExistsError):self.registered(root,plan)
            (path.parent/'inputs/source.py').write_text('changed')
            with self.assertRaisesRegex(ValueError,'snapshot'):c.load_registration(path,root)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);path=self.registered(root,self.fixture(root));path.write_text('{}')
            with self.assertRaisesRegex(ValueError,'seal changed'):c.load_registration(path,root)

    def test_preparation_verifies_audit_without_device_or_model_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root)
            pilot=dict(config=self.base,runtime=plan['runtime'],checkpoints=plan['checkpoints'],input_hashes=plan['input_hashes'],
                expected_gpu_identity=self.identity,environment=self.env,schedule=c.feasibility.schedule(self.base))
            config=dict(protocol_id=c.PROTOCOL,base_protocol='configs/nvidia_large_batch_feasibility_v2.yaml',
                pilot_directory=c.EVIDENCE,output_directory=plan['config']['output_directory'],worker_timeout_seconds=1800)
            paths=['configs/nvidia_large_batch_campaign.yaml','docs/NVIDIA_LARGE_BATCH_CAMPAIGN.md',c.PROOF,c.AUDIT,
                'docs/analysis/nvidia-large-batch-memory-pilot-20261103/REPORT.md',
                'src/energy_benchmark/benchmark/nvidia_large_batch_campaign.py',
                'tests/test_nvidia_large_batch_campaign.py',str(c.feasibility.REGISTRATION/'plan.json'),
                str(c.feasibility.REGISTRATION/'seal.json'),str(c.feasibility.REGISTRATION/'claim.json'),
                str(Path(c.AUDIT).with_name('verify.py'))]
            for name in paths:
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('{}')
            (root/paths[0]).write_text(yaml.safe_dump(config))
            audit=dict(source_hashes=plan['input_hashes'],runs=[dict(gpu_identity=self.identity) for _ in range(80)],
                plan_sha256='fixture-pilot-plan',analysis_source_sha256=c.digest((root/c.AUDIT).with_name('verify.py')))
            (root/c.AUDIT).write_text(json.dumps(audit))
            (root/c.PROOF).write_text(json.dumps(dict(status='verified_large_batch_memory_pilot',completed_count=80,
                failed_count=0,out_of_memory_count=0,audit_sha256=c.digest(root/c.AUDIT))))
            with patch.object(c.feasibility,'load_registration',return_value=(pilot,dict(plan_sha256='fixture-pilot-plan'))), \
                 patch.object(c.feasibility,'verify'),patch.object(c,'environment',return_value=self.env), \
                 patch.object(c,'NvidiaCounter',side_effect=AssertionError('device access')):
                actual=c.prepare(root)
            self.assertEqual(len(actual['schedule']),240);self.assertEqual(actual['status'],'prepared_not_executed')

    def test_parent_complete_or_first_failure_and_single_use_claim(self):
        for failure in [False,True]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan);calls=[]
                def launch(job_path,timeout,**kwargs):
                    calls.append(job_path);self.assertEqual(timeout,1800);self.assertEqual(kwargs['module'],c.MODULE)
                    job=json.loads(job_path.read_text());o=self.outcome(plan,job['entry'],job['plan_sha256'])
                    if failure:o['status']='energy_unavailable';o['energy']['reason']='source unavailable'
                    c.save(job_path.parent/'outcome.json',o)
                counter=Counter()
                with patch.object(c,'environment',return_value=self.env),patch.object(c,'NvidiaCounter',return_value=counter):
                    result=c.execute(path,root,launch=launch)
                    with self.assertRaisesRegex(ValueError,'already claimed'):c.execute(path,root,launch=launch)
                self.assertEqual(len(calls),1 if failure else 240);self.assertTrue(counter.closed)
                self.assertEqual(result['completed_count'],0 if failure else 240)
                self.assertEqual(result['failed_count'],1 if failure else 0)
                self.assertEqual(result['not_attempted_count'],239 if failure else 0)
                summary=json.loads(Path(result['summary_file']).read_text())
                self.assertEqual(len(summary['groups']),80)
                if not failure:
                    self.assertAlmostEqual(summary['groups'][0]['metrics']['pipeline_ms_per_image']['mean'],12000/12288)
                    self.assertEqual(summary['groups'][0]['processed_images'],12288)
                    import csv
                    with Path(result['summary_csv']).open() as stream:row=next(csv.DictReader(stream))
                    self.assertAlmostEqual(float(row['pipeline_ms_per_image']),12000/12288)
                self.assertEqual(summary['groups'][0]['completed_repeats'],0 if failure else 3)
                if failure:self.assertEqual(summary['attempts'][0]['outcome']['energy']['reason'],'source unavailable')
                self.assertTrue(Path(result['summary_csv']).exists())

    def claimed_job(self,root,plan,path,entry):
        _,seal=c.load_registration(path,root);folder=root/'results';directory=folder/f"attempt_{entry['sequence_index']:03d}";directory.mkdir(parents=True)
        c.save(path.parent/'claim.json',dict(output_directory=str(folder),plan_sha256=seal['plan_sha256']))
        job=directory/'job.json';c.save(job,dict(plan=plan,entry=entry,registration_plan=str(path),plan_sha256=seal['plan_sha256']))
        return job

    def test_worker_claim_blocks_duplicate_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
            job=self.claimed_job(root,plan,path,plan['schedule'][0])
            with patch.object(c,'environment',return_value=self.env),patch.object(c,'_run_worker',return_value={'fixture':True}) as run:
                self.assertEqual(c.worker(job,root),{'fixture':True})
                with self.assertRaises(FileExistsError):c.worker(job,root)
            self.assertEqual(run.call_count,1)

    def test_changed_live_source_stops_before_device_access_or_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
            (root/'source.py').write_text('changed live source')
            with patch.object(c,'environment',return_value=self.env),patch.object(c,'NvidiaCounter',side_effect=AssertionError('GPU access')):
                with self.assertRaisesRegex(ValueError,'Pinned input'):c.execute(path,root,launch=lambda *a,**k:self.fail('launched'))
            self.assertFalse((path.parent/'claim.json').exists())

    def test_partial_worker_output_keeps_raw_file_and_closes_failure_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
            def launch(job,timeout,**kwargs):
                (job.parent/'outcome.json').write_text('{"status":')
                raise RuntimeError('worker interrupted while publishing')
            with patch.object(c,'environment',return_value=self.env),patch.object(c,'NvidiaCounter',return_value=Counter()):
                result=c.execute(path,root,launch=launch)
            self.assertEqual((result['completed_count'],result['failed_count'],result['not_attempted_count']),(0,1,239))
            summary=json.loads(Path(result['summary_file']).read_text());attempt=summary['attempts'][0]
            self.assertEqual(summary['status'],'aborted');self.assertIn('JSONDecodeError',attempt['outcome_read_error'])
            self.assertEqual(Path(attempt['outcome_file']).read_text(),'{"status":')
            self.assertTrue(Path(result['summary_csv']).is_file());self.assertTrue((path.parent/'claim.json').exists())

    def test_worker_retains_inference_on_end_counter_failure(self):
        import torch
        for batch,fail in [(8,False),(16,False),(32,False),(64,False),(64,True)]:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);plan=self.fixture(root);path=self.registered(root,plan)
                entry=next(j for j in plan['schedule'] if j['batch_size']==batch)
                job=self.claimed_job(root,plan,path,entry);counter=Counter(fail)
                def inference(cfg,checkpoint,audit,manifest,binding,dataset,telemetry,system,**kwargs):
                    self.assertEqual((cfg.batch_size,cfg.warmup,cfg.iterations),(batch,256//batch,12288//batch))
                    telemetry.sample();telemetry.sample();kwargs['before_measured']()
                    start=time.perf_counter_ns();end=time.perf_counter_ns();telemetry.sample();kwargs['after_measured'](start,end)
                    return dict(schema_version='1.1',result_type='fixture',run_id='fixture',started_at_utc=datetime.now(UTC).isoformat(),
                        runtime_metadata=dict(model_name=entry['model'],device='cuda',dtype='float32',checkpoint_sha256='fixture',config={}),
                        dataset=dict(manifest_sha256='manifest',assignment_sha256='assignment',split_sha256='split',panel_sample_ids=list(range(128)),unique_measured_images=128,completed_panel_cycles=96),
                        statistics=dict(measured_images=12288,measured_batches=12288//batch),
                        batches=[dict(batch_size_actual=batch,sample_ids=[(i*batch+j)%128 for j in range(batch)]) for i in range(12288//batch)])
                with patch.object(c,'environment',return_value=self.env),patch.object(c,'NvidiaCounter',return_value=counter),patch.object(c,'power_context',return_value=[]), \
                     patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.get_device_name',return_value=counter.name), \
                     patch('torch.__version__','2.14.0+cu126'),patch('torch.version.cuda','12.6'),patch('energy_benchmark.benchmark.real_data.run_real_data',side_effect=inference):
                    outcome=c.worker(job,root)
                self.assertEqual(outcome['status'],'energy_unavailable' if fail else 'completed')
                self.assertTrue(Path(outcome['inference_json']).exists());self.assertTrue(counter.closed)
                if not fail:self.assertAlmostEqual(outcome['energy']['energy_j_per_processed_image'],1/12288)
                self.assertEqual(outcome['registration_plan_sha256'],json.loads(job.read_text())['plan_sha256'])

    def test_zero_energy_wrong_denominator_and_domain_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan=self.fixture(Path(tmp));entry=plan['schedule'][0];original=self.outcome(plan,entry,'seal')
            c.validate_outcome(plan,entry,original)
            for key,value in [('energy_j',0),('energy_j_per_processed_image',.5),('domain','package-0')]:
                o=deepcopy(original);o['energy'][key]=value
                with self.assertRaises(ValueError):c.validate_outcome(plan,entry,o)


if __name__=='__main__':unittest.main()
