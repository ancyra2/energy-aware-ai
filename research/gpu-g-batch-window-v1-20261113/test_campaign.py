"""Device-free factorial/ownership tests and saved G raw fixtures."""
from contextlib import ExitStack,redirect_stdout
from copy import deepcopy
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch
import io,sys,tempfile,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import factorial_support as s
c=s.load('fixture_factorial_controller',s.HERE/'campaign.py')
a=s.load('fixture_factorial_auditor',s.HERE/'audit.py')

class FactorialFixtures(unittest.TestCase):
    def test_grid_counts_work_and_fixed_panel(self):
        p=s.build_plan();s.validate_plan(p);jobs=p['schedule']
        self.assertEqual(len(jobs),48);self.assertEqual(len({e['model'] for e in jobs}),4)
        self.assertEqual(Counter((e['batch_size'],e['processed_images']) for e in jobs),Counter({cell:12 for cell in s.CELLS}))
        self.assertEqual(sum(e['processed_images'] for e in jobs),304128)
        self.assertEqual(sum(e['iterations'] for e in jobs),42768)
        self.assertEqual(sum(e['warmup']*e['batch_size'] for e in jobs),12288)
        self.assertEqual(sum(e['warmup'] for e in jobs),1728)
        self.assertEqual(len(p['panel_sample_ids']),128)
        self.assertTrue(all(e['processed_images']%128==0 for e in jobs))
    def test_balanced_positions_carryover_and_model_round_rotation(self):
        p=s.build_plan();jobs=p['schedule'];positions=Counter();transitions=Counter()
        for repeat in (1,2,3):
            rr=[e for e in jobs if e['repeat_index']==repeat]
            self.assertEqual([e['model'] for e in rr[::4]],list(s.MODELS[repeat-1:]+s.MODELS[:repeat-1]))
            for start in range(0,16,4):
                block=rr[start:start+4];self.assertEqual(len({e['model'] for e in block}),1)
                for e in block:positions[e['cell_id'],e['position_in_block']]+=1
                for first,second in zip(block,block[1:]):transitions[first['cell_id'],second['cell_id']]+=1
        self.assertEqual(set(positions.values()),{3});self.assertEqual(len(positions),16)
        self.assertEqual(len(transitions),12);self.assertEqual(set(transitions.values()),{3})
    def test_design_tampering_is_rejected(self):
        p=s.build_plan()
        changes=[('warmup_images',40),('panel_images',100),('batch_sizes',[4,64]),('measurement_image_counts',[300,12000]),('threads',8),('thermal_admission',True)]
        for key,value in changes:
            bad=deepcopy(p);bad['workload'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):s.validate_plan(bad)
        for key,value in [('energy_endpoints_per_worker',3),('interval_energy_queries',True),('period_requested_s',.2),('post_pipeline_tail_s',0)]:
            bad=deepcopy(p);bad['g_source_contract'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):s.validate_plan(bad)
        bad=deepcopy(p);bad['schedule'][1]=deepcopy(bad['schedule'][0])
        with self.assertRaises(ValueError):s.validate_plan(bad)
    def test_job_plan_uses_own_denominator_without_mutation(self):
        p=s.build_plan();original=deepcopy(p)
        for e in p['schedule']:
            job=s.job_plan(p,e);self.assertEqual(job['workload']['measured_images'],e['processed_images'])
            self.assertEqual(job['workload']['panel_cycles'],e['processed_images']//128)
        self.assertEqual(p,original)
    def test_exact_original_G_function_and_private_bindings(self):
        frozen=s.frozen_runtime();fn=s.acquisition_function()
        self.assertEqual(fn.__code__,frozen.acquire_g.__code__)
        self.assertEqual(fn.__globals__['VERSION'],s.VERSION);self.assertEqual(fn.__globals__['PREP'],s.REG)
        self.assertEqual(frozen.VERSION,'v8-40cnn-expansion-v1-20261106');self.assertEqual(frozen.PREP,s.PREP)
        self.assertEqual(s.source_contract()['energy_endpoints_per_worker'],2)
        self.assertEqual(s.source_contract()['parent_energy_reads'],0)
    def test_adapter_routing_uses_unchanged_G_and_four_work_cells(self):
        p=s.build_plan();calls=[]
        def fake(plan,entry,directory,adapter):calls.append((plan,entry,adapter));return {'fixture':True}
        for e in p['schedule'][:4]:
            with patch.object(s,'acquisition_function',return_value=fake):self.assertEqual(s.acquire(p,e,s.ROOT/'fixture'),{'fixture':True})
        self.assertEqual({r[0]['workload']['measured_images'] for r in calls},{384,12288})
    def test_strict_loader_rejects_CPU_and_unregistered_path_before_framework(self):
        with self.assertRaises(ValueError):s.strict_loader(s.ROOT/'any',device='cpu')
        with patch.object(s,'read',return_value=s.build_plan()),self.assertRaises(ValueError):s.strict_loader(s.ROOT/'any')
    def test_strict_loader_routes_three_historical_reconstruction_families(self):
        p=s.build_plan()
        for model in s.MODELS:
            calls=[]
            def fake(path,*,device='cuda',allowed=None):
                calls.append((path,device,allowed));return SimpleNamespace(sha256=p['checkpoints'][model]['sha256'],metadata={'model_name':model})
            with ExitStack() as stack:
                stack.enter_context(patch.object(s,'read',return_value=p));stack.enter_context(patch.object(s,'sha',return_value=p['checkpoints'][model]['sha256']))
                if p['checkpoints'][model]['loader']=='v8_timm':stack.enter_context(patch.object(s,'frozen_runtime',return_value=SimpleNamespace(load_checkpoint=fake)))
                else:
                    module='energy_benchmark.models.'+('checkpoint' if p['checkpoints'][model]['loader']=='torchvision' else 'prospective_v6')
                    stack.enter_context(patch.dict(sys.modules,{module:SimpleNamespace(load_checkpoint=fake)}))
                loaded=s.strict_loader(s.ROOT/p['checkpoints'][model]['path']);self.assertEqual(loaded.metadata['model_name'],model)
            self.assertEqual(len(calls),1);self.assertEqual(calls[0][1],'cuda')
    def test_explicit_owner_flags_and_native_interpreter_before_launch(self):
        with patch.object(c,'check',side_effect=AssertionError('No access')):
            with self.assertRaises(ValueError):c.run()
            with self.assertRaises(ValueError):c.run(applications_closed=True)
        for args in [['--run'],['--applications-closed'],['--audit','--applications-closed'],['--session-note','x'],['--dataset','pi']]:
            with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):c.cli(args)
    def fake_parent(self,fail_at=None):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);reg=root/'reg';results=root/'results';claim=reg/'claims/factorial.json';p=s.build_plan()
            for name in ['plan.json','seal.json',f'bindings/{s.DATASET}.json']:s.save(reg/name,{'environment':{}})
            for name,value in [('ROOT',root),('REG',reg),('RESULTS',results),('CLAIM',claim)]:stack.enter_context(patch.object(c,name,value))
            stack.enter_context(patch.object(c,'check',return_value=p));stack.enter_context(patch.object(sys,'prefix',str(root/'.venv-cuda')))
            captured=stack.enter_context(patch.object(c,'target_environment',side_effect=AssertionError('No GPU identity read in fixture')))
            launched=[]
            def launch(path,timeout,*,module):
                e=s.read(path)['entry'];launched.append(e);self.assertEqual(module,c.MODULE)
                if fail_at==len(launched):raise TimeoutError('Fake failure')
                s.save(path.parent/'outcome.json',dict(status='completed',entry=e))
            with redirect_stdout(io.StringIO()):result=c.run(applications_closed=True,launch=launch,capture=lambda:{})
            self.assertEqual(result['completed_count'],48 if fail_at is None else fail_at-1)
            self.assertEqual(result['failed_count'],0 if fail_at is None else 1)
            self.assertEqual(result['not_attempted_count'],0 if fail_at is None else 48-fail_at)
            self.assertEqual(len(launched),48 if fail_at is None else fail_at)
            self.assertEqual(s.read(claim)['parent_energy_reads'],0);captured.assert_not_called()
            with self.assertRaises(ValueError):c.run(applications_closed=True,launch=launch,capture=lambda:{})
            if fail_at:self.assertFalse((results/f'attempt_{fail_at+1:03d}').exists())
    def test_fake_complete48_dispatch(self):self.fake_parent()
    def test_fake_first_failure_keeps_partial_and_unattempted_counts(self):self.fake_parent(2)
    def test_worker_claim_owner_environment_and_single_publication(self):
        for owner_ack in (False,True):
            with self.subTest(owner_ack=owner_ack),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);reg=root/'reg';results=root/'results';claim=reg/'claims/factorial.json';p=s.build_plan();e=p['schedule'][0]
                for name in ['plan.json','seal.json',f'bindings/{s.DATASET}.json']:s.save(reg/name,{'environment':{}})
                s.save(claim,dict(version=s.VERSION,dataset=s.DATASET,stage='factorial',applications_closed=owner_ack,parent_energy_reads=0,readiness_performed=False,
                    plan_sha256=s.sha(reg/'plan.json'),registration_seal_sha256=s.sha(reg/'seal.json'),binding_sha256=s.sha(reg/'bindings'/f'{s.DATASET}.json')))
                path=results/'attempt_001/job.json';s.save(path,dict(dataset=s.DATASET,stage='factorial',entry=e,claim_sha256=s.sha(claim)))
                for name,value in [('ROOT',root),('REG',reg),('RESULTS',results),('CLAIM',claim)]:stack.enter_context(patch.object(c,name,value))
                stack.enter_context(patch.object(c,'check',return_value=p));stack.enter_context(patch.object(sys,'prefix',str(root/'.venv-cuda')))
                calls=[]
                def fake(*args):calls.append(1);return dict(status='completed',entry=e)
                if owner_ack:
                    c.worker(path,capture=lambda:{},acquisition=fake)
                    with self.assertRaises(FileExistsError):c.worker(path,capture=lambda:{},acquisition=fake)
                    self.assertEqual(calls,[1])
                else:
                    with self.assertRaises(ValueError):c.worker(path,capture=lambda:{},acquisition=fake)
                    self.assertEqual(calls,[])
    def test_environment_drift_fails_before_work(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(c,'REG',Path(tmp)):
            s.save(Path(tmp)/'bindings'/f'{s.DATASET}.json',{'environment':{}})
            with self.assertRaises(ValueError):c.bound(capture=lambda:{'drift':True})
    def runs(self):
        result=[]
        for e in s.build_plan()['schedule']:
            b,n,k=e['batch_size'],e['processed_images'],e['repeat_index'];factor=1+k/100
            result.append(dict(model=e['model'],batch_size=b,processed_images=n,repeat_index=k,run_id=str(e['sequence_index']),
                energy_j_per_image=(2 if b==4 else 1)*(3 if n==384 else 1)*factor,
                pipeline_ms_per_image=(1 if b==4 else .6)*(1.2 if n==384 else 1)*factor,counter_integral_ratio=1.1))
        return result
    def test_aggregation_and_fixed_factor_contrasts(self):
        runs=self.runs();cells=a.aggregate(runs);self.assertEqual(len(cells),16);self.assertTrue(all(r['repeats']==3 for r in cells))
        contrasts=a.contrasts(runs,cells);self.assertEqual(len(contrasts),16)
        for r in contrasts:
            self.assertAlmostEqual(r['energy_per_image_ratio'],1/3 if r['changed_factor']=='length' else .5)
            self.assertAlmostEqual(r['pipeline_per_image_ratio'],1/1.2 if r['changed_factor']=='length' else .6)
        bad=deepcopy(runs);bad[0]['run_id']=bad[1]['run_id']
        with self.assertRaises(ValueError):a.aggregate(bad)
        bad=deepcopy(runs);bad[0]['energy_j_per_image']=0
        with self.assertRaises(ValueError):a.aggregate(bad)
    def test_incomplete_cell_is_disclosed_not_imputed(self):
        runs=self.runs()[1:];cells=a.aggregate(runs)
        self.assertEqual(sum(r['complete'] for r in cells),15);self.assertEqual(len(a.contrasts(runs,cells)),14)
    def test_saved_G_raw_fixtures_and_extra_energy_rejection(self):
        old=s.load('factorial_saved_query_fixture',s.ROOT/'research/v9-local-blind8-gpu-test-v1-20261107/audit.py')
        for ds in ['g_short','g_long']:
            folder=s.ROOT/'artifacts/results/v9-local-blind8-gpu-test-v1-20261107'/ds/'attempt_001'
            o=s.read(folder/'outcome.json');obs=s.read(folder/'observer.json');inst=s.read(folder/'instrument-boundaries.json');calls=s.read(folder/'api-calls.json')['calls'];images=o['statistics']['measured_images']
            record,_=old.check_g(o,obs,inst,calls,old.helpers(),images)
            self.assertEqual(record['all_api_counts']['nvmlDeviceGetTotalEnergyConsumption'],2)
            extra=deepcopy(calls);extra.append(dict(api='nvmlDeviceGetTotalEnergyConsumption',role='interval_observer'))
            with self.assertRaises(ValueError):old.check_g(o,obs,inst,extra,old.helpers(),images)
    def test_no_framework_imports(self):self.assertFalse({'torch','torchvision','timm','pynvml'}&set(sys.modules))

if __name__=='__main__':unittest.main()
