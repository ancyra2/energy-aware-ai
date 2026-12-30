"""Fake dispatch,source-contract and saved-DEV raw fixtures;no real CUDA work."""
from contextlib import ExitStack,redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import importlib.util,io,sys,tempfile,unittest
spec=importlib.util.spec_from_file_location('gpu_independent_test_controller',Path(__file__).with_name('campaign.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
a=c.load('gpu_independent_test_auditor',Path(__file__).with_name('audit.py'))

def plan(ds):
    p=deepcopy(c.read(c.PREP/'plans'/f'{ds}-main.json'));identity={r['model']:r for r in c.read(c.original.DATA/'model-identities.json')['models']}
    p.update(version=c.VERSION,stage='test',models=list(c.HOLD),holdout_execution_allowed=True,readiness_policy='omitted_by_explicit_owner_instruction',readiness_performed=False,g_source_contract=c.source_contract())
    p['checkpoints']={m:dict(path=identity[m]['checkpoint_path'],sha256=identity[m]['checkpoint_sha256']) for m in c.HOLD};p['workload']['models']=list(c.HOLD)
    scheduler=c.load('gpu_synthetic_fixed_scheduler',c.BASE/'prepare.py');p['schedule']=scheduler.schedule(c.HOLD,c.PROTOCOLS[ds]['batch_sizes'],p['workload'],3)
    for e in p['schedule']:e['checkpoint_sha256']=p['checkpoints'][e['model']]['sha256']
    return p

class GPUFixtures(unittest.TestCase):
    def test_full96_and72_grids_and_wrong_work_rejected(self):
        for ds in c.DATASETS:
            p=plan(ds);c.validate_plan(p);self.assertEqual(len(p['schedule']),c.PROTOCOLS[ds]['jobs'])
            for key,value in [('measured_images',12000),('repeats',1),('threads',8),('warmup_images',1),('thermal_admission',True)]:
                bad=deepcopy(p);bad['workload'][key]=value
                with self.assertRaises(ValueError):c.validate_plan(bad)
            bad=deepcopy(p);bad['models']=list(c.HOLD)[:-1]
            with self.assertRaises(ValueError):c.validate_plan(bad)
            bad=deepcopy(p);bad['schedule'][1]=deepcopy(bad['schedule'][0])
            with self.assertRaises(ValueError):c.validate_plan(bad)
    def test_two_endpoints_no_energy_polling_and_exact_G_contract(self):
        p=plan('g_short');source=c.source_contract();self.assertEqual(len(source['query_order']),8);self.assertEqual(source['parent_energy_reads'],0)
        for key,value in [('energy_endpoints_per_worker',3),('interval_energy_queries',True),('period_requested_s',.2),('post_pipeline_tail_s',0),('shared_nvml_session_and_device_handle',False)]:
            bad=deepcopy(p);bad['g_source_contract'][key]=value
            with self.assertRaises(ValueError):c.validate_plan(bad)
    def test_explicit_owner_ack_and_GPU_only_before_access(self):
        with patch.object(c,'check',side_effect=AssertionError('No access')),self.assertRaises(ValueError):c.run('g_long')
        for args in [['--run'],['--run','--dataset','g_long'],['--applications-closed'],['--run','--dataset','pi','--applications-closed']]:
            with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):c.cli(args)
    def test_private_loader_rejects_DEV_and_CPU_before_framework(self):
        path=c.read(c.PREP/'plans/g_long-main.json')['checkpoints']['convnext_nano']['path']
        with self.assertRaises(ValueError):c.strict_loader(c.ROOT/path)
        with self.assertRaises(ValueError):c.strict_loader(c.ROOT/path,device='cpu')
    def test_original_G_code_object_and_adapter_routing_unchanged(self):
        old=c.load('gpu_fixture_frozen_runtime',c.BASE/'runtime.py');acquire=c.bound_acquire_g()
        self.assertEqual(acquire.__code__,old.acquire_g.__code__)
        self.assertEqual(acquire.__globals__['VERSION'],c.VERSION);self.assertEqual(old.VERSION,'v8-40cnn-expansion-v1-20261106')
        captured=[]
        def fake(p,e,d,adapter):captured.append((p,e,d,adapter));return {'fixture':True}
        with patch.object(c,'bound_acquire_g',return_value=fake):self.assertEqual(c.acquire(plan('g_short'),{},c.ROOT/'fixture'),{'fixture':True})
        self.assertEqual(len(captured),1)
    def test_fake_parent_stops_first_failure_no_readiness_or_energy_preflight(self):
        for ds in c.DATASETS:
            with self.subTest(ds=ds),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);reg=root/'reg';results=root/'results';p=plan(ds);p.update(binding_sha256='binding',forecast_lock_sha256='forecast');p['schedule']=p['schedule'][:3]
                for path in [reg/'plans'/f'{ds}.json',reg/'seal.json']:c.save(path,{})
                for k,v in [('ROOT',root),('REG',reg),('RESULTS',results)]:stack.enter_context(patch.object(c,k,v))
                stack.enter_context(patch.object(c,'check',return_value=p));stack.enter_context(patch.object(c.original,'bound',return_value={}))
                stack.enter_context(patch.object(c,'prior_long_complete',return_value='long-complete'))
                stack.enter_context(patch.object(c.original,'receipt',side_effect=AssertionError('No readiness receipt')))
                calls=[]
                def launch(path,timeout,*,module):
                    e=c.read(path)['entry'];calls.append(e['sequence_index']);self.assertEqual(module,c.MODULE)
                    if len(calls)==2:raise TimeoutError('Fake failure')
                    c.save(path.parent/'outcome.json',dict(status='completed',entry=e))
                with redirect_stdout(io.StringIO()):result=c.run(ds,applications_closed=True,launch=launch)
                self.assertEqual([result[k] for k in ('completed_count','failed_count','not_attempted_count')],[1,1,1]);self.assertEqual(calls,[1,2])
                claim=c.read(reg/'claims'/f'{ds}-test.json');self.assertFalse(claim['readiness_performed']);self.assertEqual(claim['parent_energy_reads'],0)
                with self.assertRaises(ValueError):c.run(ds,applications_closed=True,launch=launch)
    def test_worker_claim_native_environment_and_exclusive_publication(self):
        for ds in c.DATASETS:
            for ack in (False,True):
                with self.subTest(ds=ds,ack=ack),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                    root=Path(tmp);reg=root/'reg';results=root/'results';entry={'sequence_index':1};p=dict(schedule=[entry],binding_sha256='binding',forecast_lock_sha256='forecast',readiness_policy='omitted_by_explicit_owner_instruction')
                    for path in [reg/'plans'/f'{ds}.json',reg/'seal.json',results/'g_long/summary.json']:c.save(path,{})
                    claim=dict(version=c.VERSION,dataset=ds,stage='test',applications_closed=ack,readiness_policy=p['readiness_policy'],readiness_performed=False,parent_energy_reads=0,
                        plan_sha256=c.sha(reg/'plans'/f'{ds}.json'),registration_seal_sha256=c.sha(reg/'seal.json'),binding_sha256='binding',forecast_lock_sha256='forecast',prior_long_summary_sha256=c.sha(results/'g_long/summary.json'))
                    cp=reg/'claims'/f'{ds}-test.json';c.save(cp,claim);path=results/ds/'attempt_001/job.json';c.save(path,dict(dataset=ds,stage='test',entry=entry,claim_sha256=c.sha(cp)))
                    for k,v in [('ROOT',root),('REG',reg),('RESULTS',results)]:stack.enter_context(patch.object(c,k,v))
                    stack.enter_context(patch.object(c,'check',return_value=p));stack.enter_context(patch.object(sys,'prefix',str(root/'.venv-cuda')))
                    bound=stack.enter_context(patch.object(c.original,'bound',return_value={'environment':{}}));calls=[]
                    def acquire(*args):calls.append(1);return dict(status='completed',entry=entry)
                    if ack:
                        c.worker(path,acquisition=acquire)
                        with self.assertRaises(FileExistsError):c.worker(path,acquisition=acquire)
                        self.assertEqual(calls,[1])
                    else:
                        with self.assertRaises(ValueError):c.worker(path,acquisition=acquire)
                        self.assertEqual(calls,[]);bound.assert_not_called()
    def test_SHORT_requires_complete_LONG_without_retry_or_model_changes(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);reg=root/'reg';results=root/'results';c.save(reg/'plans/g_long.json',{})
            cp=reg/'claims/g_long-test.json';c.save(cp,dict(plan_sha256=c.sha(reg/'plans/g_long.json'),forecast_lock_sha256='f'))
            for k,v in [('REG',reg),('RESULTS',results)]:stack.enter_context(patch.object(c,k,v))
            stack.enter_context(patch.object(c,'check',return_value={'forecast_lock_sha256':'f'}))
            base=dict(version=c.VERSION,dataset='g_long',stage='test',status='completed',completed_count=96,failed_count=0,not_attempted_count=0,attempts=[{}]*96,claim_sha256=c.sha(cp));path=results/'g_long/summary.json'
            for change in ({},{'completed_count':95},{'status':'aborted'},{'claim_sha256':'other'}):
                if path.exists():path.unlink() # disposable fixture only
                c.save(path,{**base,**change})
                if change:
                    with self.assertRaises(ValueError):c.prior_long_complete()
                else:self.assertEqual(c.prior_long_complete(),c.sha(path))
    def test_three_genuine_repeats_with_correct_denominators(self):
        for ds,ref in c.PROTOCOLS.items():
            runs=[dict(model=m,batch_size=b,repeat_index=i,run_id=f'{m}-{b}-{i}',processed_images=ref['measured_images'],energy_j_per_image=float(i),pipeline_ms_per_image=10.*i) for m in c.HOLD for b in ref['batch_sizes'] for i in (1,2,3)]
            cells=a.aggregate(runs,ds);self.assertEqual(len(cells),ref['jobs']//3);self.assertEqual(cells[0]['mean_j_per_image'],2.);self.assertEqual(cells[0]['energy_cv_percent'],50.)
            for key,value in [('run_id',runs[1]['run_id']),('repeat_index',2),('processed_images',12000),('energy_j_per_image',0)]:
                bad=deepcopy(runs);bad[0][key]=value
                with self.assertRaises(ValueError):a.aggregate(bad,ds)
    def test_saved_DEV_SHORT_and_LONG_exact_G_audit_and_extra_energy_rejection(self):
        oldfolders={'g_long':c.ROOT/'artifacts/results/v8-40cnn-expansion-v1-20261106/g_long/main/attempt_001',
                    'g_short':c.ROOT/'artifacts/results/v9-g-short300-new6-v1-20261107/attempt_001'}
        for ds,folder in oldfolders.items():
            o=c.read(folder/'outcome.json');obs=c.read(folder/'observer.json');inst=c.read(folder/'instrument-boundaries.json');calls=c.read(folder/'api-calls.json')['calls']
            api,_=a.check_g(o,obs,inst,calls,a.helpers(),c.PROTOCOLS[ds]['measured_images']);self.assertEqual(api['all_api_counts']['nvmlDeviceGetTotalEnergyConsumption'],2)
            extra=deepcopy(calls);extra.append(dict(api='nvmlDeviceGetTotalEnergyConsumption',role='interval_observer'))
            with self.assertRaises(ValueError):a.check_g(o,obs,inst,extra,a.helpers(),c.PROTOCOLS[ds]['measured_images'])
    def test_no_framework_import(self):self.assertFalse({'torch','torchvision','timm','pynvml'}&set(sys.modules))

if __name__=='__main__':unittest.main()
