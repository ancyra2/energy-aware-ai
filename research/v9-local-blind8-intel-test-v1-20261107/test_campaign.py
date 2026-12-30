"""Fake-only dispatch/claim/source-boundary and independent scoring fixtures."""
from contextlib import ExitStack,nullcontext,redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch,Mock
import importlib.util,io,math,sys,tempfile,unittest
spec=importlib.util.spec_from_file_location('intel_direct_test_controller',Path(__file__).with_name('campaign.py'))
c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
a=c.load('intel_direct_fixture_auditor',Path(__file__).with_name('audit.py'))

def plan():
    p=deepcopy(c.read(c.PREP/'plans/intel-main.json'));identities={r['model']:r for r in c.read(c.original.DATA/'model-identities.json')['models']}
    p.update(version=c.VERSION,dataset='intel',stage='test',models=list(c.HOLD),holdout_execution_allowed=True,readiness_policy='omitted_by_explicit_owner_instruction',readiness_performed=False)
    p['checkpoints']={m:dict(path=identities[m]['checkpoint_path'],sha256=identities[m]['checkpoint_sha256']) for m in c.HOLD}
    p['workload']['models']=list(c.HOLD);scheduler=c.load('intel_test_synthetic_scheduler',c.BASE/'prepare.py')
    p['schedule']=scheduler.schedule(c.HOLD,(1,2,4),p['workload'],3)
    for r in p['schedule']:r['checkpoint_sha256']=p['checkpoints'][r['model']]['sha256']
    return p

class DirectTestFixtures(unittest.TestCase):
    def test_exact72_work_and_no_readiness_receipt_required(self):
        p=plan();c.validate_plan(p);self.assertEqual(len(p['schedule']),72)
        for key,value in [('models',list(c.HOLD)[:-1]),('readiness_performed',True),('readiness_policy','accepted'),('dataset','g_short')]:
            bad=deepcopy(p);bad[key]=value
            with self.assertRaises(ValueError):c.validate_plan(bad)
        for key,value in [('measured_images',12000),('threads',8),('repeats',1),('thermal_admission',True)]:
            bad=deepcopy(p);bad['workload'][key]=value
            with self.assertRaises(ValueError):c.validate_plan(bad)
        bad=deepcopy(p);bad['schedule'][1]=deepcopy(bad['schedule'][0])
        with self.assertRaises(ValueError):c.validate_plan(bad)
    def test_owner_ack_and_intel_only_before_access(self):
        with patch.object(c,'check',side_effect=AssertionError('No access')),self.assertRaises(ValueError):c.run()
        for args in [['--run'],['--applications-closed'],['--run','--dataset','g_long','--applications-closed']]:
            with patch('sys.stderr',new=io.StringIO()),self.assertRaises(SystemExit):c.cli(args)
    def test_strict_development_model_rejected_before_framework(self):
        path=c.read(c.PREP/'plans/intel-main.json')['checkpoints']['convnext_nano']['path']
        with self.assertRaises(ValueError):c.strict_loader(c.ROOT/path)
        with self.assertRaises(ValueError):c.strict_loader(c.ROOT/path,device='cuda')
    def test_reuses_original_acquire_code_and_preserves_original_globals(self):
        from energy_benchmark.benchmark import prospective_v6_campaign as legacy
        before=legacy.acquire.__globals__['VERSION'];bound=c.adapted_acquire()
        self.assertIs(bound.__code__,legacy.acquire.__code__);self.assertEqual(legacy.acquire.__globals__['VERSION'],before)
        self.assertEqual(bound.__globals__['VERSION'],c.VERSION)
    def test_direct_parent_no_readiness_dispatch_stops_and_preserves_claim(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            root=Path(tmp);reg=root/'reg';results=root/'results'
            for file in [reg/'plan.json',reg/'seal.json']:c.save(file,{})
            p=dict(dataset='intel',stage='test',schedule=plan()['schedule'][:3],workload={'worker_timeout_seconds':1},binding_sha256='binding',forecast_lock_sha256='forecast',readiness_policy='omitted_by_explicit_owner_instruction')
            for k,v in [('ROOT',root),('REG',reg),('RESULTS',results)]:stack.enter_context(patch.object(c,k,v))
            stack.enter_context(patch.object(c,'check',return_value=p));stack.enter_context(patch.object(c.original,'bound',return_value={}))
            stack.enter_context(patch.object(c.original,'receipt',side_effect=AssertionError('No readiness/bridge launch receipt request')))
            calls=[]
            def launch(path,timeout,*,module):
                e=c.read(path)['entry'];calls.append(e['sequence_index']);self.assertEqual(module,c.MODULE)
                if len(calls)==2:raise TimeoutError('Fixture worker failure')
                c.save(path.parent/'outcome.json',dict(status='completed',entry=e))
            with redirect_stdout(io.StringIO()):result=c.run(applications_closed=True,launch=launch,capability=lambda p:{'energy_uj':1})
            self.assertEqual([result[k] for k in ('completed_count','failed_count','not_attempted_count')],[1,1,1])
            self.assertEqual(calls,[1,2]);self.assertFalse(c.read(reg/'claims/intel-test.json')['readiness_performed'])
            with self.assertRaises(ValueError):c.run(applications_closed=True,launch=launch,capability=lambda p:{})
    def test_worker_ack_forecast_and_exclusive_claim_before_acquire(self):
        for ack in (False,True):
            with self.subTest(ack=ack),tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
                root=Path(tmp);reg=root/'reg';results=root/'results';entry={'sequence_index':1}
                for path in [reg/'plan.json',reg/'seal.json',reg/'capabilities/intel.json']:c.save(path,{})
                p=dict(schedule=[entry],binding_sha256='binding',forecast_lock_sha256='forecast',readiness_policy='omitted_by_explicit_owner_instruction')
                claim=dict(version=c.VERSION,dataset='intel',stage='test',applications_closed=ack,readiness_policy=p['readiness_policy'],readiness_performed=False,
                    plan_sha256=c.sha(reg/'plan.json'),registration_seal_sha256=c.sha(reg/'seal.json'),binding_sha256='binding',forecast_lock_sha256='forecast',
                    source_capability_file='reg/capabilities/intel.json',source_capability_sha256=c.sha(reg/'capabilities/intel.json'))
                cp=reg/'claims/intel-test.json';c.save(cp,claim);path=results/'intel/attempt_001/job.json';c.save(path,dict(dataset='intel',stage='test',entry=entry,claim_sha256=c.sha(cp)))
                for k,v in [('ROOT',root),('REG',reg),('RESULTS',results)]:stack.enter_context(patch.object(c,k,v))
                stack.enter_context(patch.object(c,'check',return_value=p));stack.enter_context(patch.object(sys,'prefix',str(root/'.venv')))
                bound=stack.enter_context(patch.object(c.original,'bound',return_value={'environment':{}}));calls=[]
                def acquire(*args):calls.append(1);return dict(status='completed',entry=entry)
                if ack:
                    c.worker(path,acquisition=acquire)
                    with self.assertRaises(FileExistsError):c.worker(path,acquisition=acquire)
                    self.assertEqual(calls,[1])
                else:
                    with self.assertRaises(ValueError):c.worker(path,acquisition=acquire)
                    self.assertEqual(calls,[]);bound.assert_not_called()
    def test_actual_original_intel_source_lifecycle_with_fake_pipeline(self):
        from energy_benchmark.benchmark import prospective_v6_campaign as legacy
        from energy_benchmark.measurement.intel_rapl import CounterEndpoint
        from energy_benchmark.telemetry.base import TelemetrySample
        fixture=c.load('intel_test_existing_lifecycle_fixtures',c.ROOT/'tests/test_prospective_v6_runtime.py').LifecycleTests();fixture.setUp()
        try:
            p,e=fixture.plan();p['panel_sample_ids']=[str(i) for i in range(100)]
            fake=fixture.adapter(p,e)
            def pipeline(*args,**kwargs):
                r=fake(*args,**kwargs);r['runtime_metadata'].update(torch_num_threads=4,autocast=False,cuda_matmul_allow_tf32=False,cudnn_allow_tf32=False,cudnn_benchmark=False,cudnn_deterministic=False)
                r['runtime_metadata']['config']=dict(warmup=e['warmup'],batch_size=e['batch_size']);r['dataset']['panel_images']=100
                return r
            counter=Mock();counter.read.side_effect=[CounterEndpoint(100,1,2,'package-0',1000000),CounterEndpoint(200,21,22,'package-0',1000000)]
            with patch.object(c,'real_data_adapter',return_value=pipeline),patch('energy_benchmark.measurement.intel_rapl.IntelPackageCounter',return_value=counter),\
                 patch('energy_benchmark.telemetry.intel.IntelTemperatureTelemetry.sample',return_value=TelemetrySample(timestamp_monotonic_s=0)),\
                 patch('energy_benchmark.telemetry.system_info.SystemInfoCollector.collect',return_value={}),patch('energy_benchmark.benchmark.intel_cpu_suite.power_context',return_value=[]):
                acquire=c.bind(c.adapted_acquire(),fp32_policy=lambda device:nullcontext());result=acquire(p,e,fixture.root,fixture.root)
            self.assertIs(acquire.__code__,legacy.acquire.__code__);self.assertEqual(counter.read.call_count,2);self.assertEqual(len(result['temperature_boundaries']),3)
            self.assertEqual(result['status'],'completed');self.assertAlmostEqual(result['energy']['energy_j'],.0001)
        finally:fixture.doCleanups()
    def test_genuine_three_repeat_means_and_metrics(self):
        runs=[dict(model=m,batch_size=b,repeat_index=i,run_id=f'{m}-{b}-{i}',energy_j_per_image=float(i),pipeline_ms_per_image=10.*i) for m in c.HOLD for b in (1,2,4) for i in (1,2,3)]
        cells=a.aggregate(runs);self.assertEqual(len(cells),24);self.assertEqual(cells[0]['mean_j_per_image'],2.);self.assertEqual(cells[0]['sample_sd_j_per_image'],1.)
        bad=deepcopy(runs);bad[1]['run_id']=bad[0]['run_id']
        with self.assertRaises(ValueError):a.aggregate(bad)
        bad=deepcopy(runs);bad[1]['repeat_index']=1
        with self.assertRaises(ValueError):a.aggregate(bad)
        self.assertAlmostEqual(a.scores([dict(model=str(i),actual=float(i),predicted=float(i)+.5) for i in (1,2,3)])['r2'],.625)
        self.assertIsNone(a.scores([dict(model='x',actual=1.,predicted=2.)])['r2'])
    def test_no_framework_or_device_import(self):self.assertFalse({'torch','torchvision','timm','pynvml'}&set(sys.modules))
if __name__=='__main__':unittest.main()
