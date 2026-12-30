"""Preparation/meta fixtures and fake workers only; no real CNN/counter run."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from energy_benchmark.models import prospective_v6 as loader
from energy_benchmark.benchmark import prospective_v6_campaign as campaign


class LoaderTests(unittest.TestCase):
    def test_all_six_strict_meta_reconstruction_without_forward(self):
        import torch
        from energy_benchmark.models.checkpoint import CHECKPOINT_MODELS
        old=tuple(CHECKPOINT_MODELS)
        for name,record in loader.identities().items():
            with patch.object(torch.nn.Module,'_call_impl',side_effect=AssertionError('CNN forward forbidden')):
                loaded=loader.load_checkpoint(loader.ROOT/record['checkpoint_path'],device='meta')
            self.assertEqual(loaded.sha256,record['checkpoint_sha256'])
            self.assertFalse(loaded.model.training)
            self.assertTrue(all(t.device.type=='meta' for t in (*loaded.model.parameters(),*loaded.model.buffers())))
            self.assertEqual(loader.topology(loaded.model),record['topology'])
        self.assertEqual(tuple(CHECKPOINT_MODELS),old)
        self.assertTrue(set(loader.NAMES).isdisjoint(CHECKPOINT_MODELS))

    def test_engine_code_and_global_loader_preserved(self):
        from energy_benchmark.benchmark.real_data import run_real_data
        before=run_real_data.__globals__['load_checkpoint']
        replacement=Mock()
        adapted=loader.real_data_adapter(replacement)
        self.assertIs(adapted.__code__,run_real_data.__code__)
        self.assertEqual(adapted.__kwdefaults__,run_real_data.__kwdefaults__)
        self.assertIs(adapted.__globals__['load_checkpoint'],replacement)
        self.assertIs(run_real_data.__globals__['load_checkpoint'],before)

    def test_private_adapter_executes_same_tiny_fixture_loop(self):
        # Existing tiny fixture: fake clock and 4x4 synthetic images, never CNN weights.
        from test_real_data import RealDataTests, Telemetry
        from energy_benchmark.benchmark.real_data import RealDataConfig,run_real_data
        fixture=RealDataTests();fixture.setUp()
        try:
            adapted=loader.real_data_adapter(lambda *a,**k:fixture.loaded)
            cfg=RealDataConfig(batch_size=2,warmup=1,iterations=4,threads=1)
            result=adapted(cfg,fixture.root/'checkpoint',fixture.audit,fixture.manifest,fixture.binding,
                           fixture.root,Telemetry(),fixture.system,clock_ns=fixture.clock)
            self.assertEqual([r['batch_size_actual'] for r in result['batches']],[2,2,1,2])
            self.assertEqual(result['statistics']['measured_images'],7)
            self.assertIsNot(run_real_data.__globals__['load_checkpoint'],adapted.__globals__['load_checkpoint'])
        finally:fixture.doCleanups()

    def test_unregistered_path_rejected_before_library_or_weights(self):
        with patch.object(loader,'timm_library',side_effect=AssertionError('must not import')):
            with self.assertRaisesRegex(ValueError,'outside'):loader.load_checkpoint(loader.ROOT/'unknown.pt',device='meta')

    def test_missing_state_or_changed_topology_rejected(self):
        import torch
        class Library:
            @staticmethod
            def create_model(*a,**k):return torch.nn.Linear(3,10)
        with torch.device('meta'):model=Library.create_model()
        record={'model':'fixture','timm_id':'fixture.tag','training_contract_sha256':'contract',
                'topology':loader.topology(model),'parameter_count':40}
        data={'model_name':'fixture','timm_model_id':'fixture.tag','training_contract_sha256':'contract',
              'model_builder_kwargs':dict(loader.BUILDER),'timm_version':'1.0.30','num_classes':10,'image_size':224,
              'imagenet_mean':[.485,.456,.406],'imagenet_std':[.229,.224,.225],'class_names':['fixture'],
              'model_specification':{},'training_config':{'model_specifications':{'fixture':{}},'class_names':['fixture']},
              'state_dict':model.state_dict()}
        bad=copy.deepcopy(data);bad['state_dict']={}
        with self.assertRaisesRegex(ValueError,'keys'):loader.reconstruct(bad,record,device='meta',library=Library)
        bad=copy.deepcopy(data);bad['state_dict']['weight']=bad['state_dict']['weight'].half()
        with self.assertRaisesRegex(ValueError,'dtypes'):loader.reconstruct(bad,record,device='meta',library=Library)
        wrong={**record,'topology':[]}
        with self.assertRaisesRegex(ValueError,'topology'):loader.reconstruct(data,wrong,device='meta',library=Library)
        bad=copy.deepcopy(data);bad['model_builder_kwargs']['pretrained']=True
        with self.assertRaisesRegex(ValueError,'Builder'):loader.reconstruct(bad,record,device='meta',library=Library)


class PreparationTests(unittest.TestCase):
    def test_real_plan_is_file_only_and_exact288_grid(self):
        with patch.object(loader,'load_checkpoint',side_effect=AssertionError('no load')):
            plans,audit=campaign.prepare()
        self.assertEqual(len(audit['checkpoints']),6)
        source=loader.read(loader.ROOT/loader.PREDICTIONS/'hardware-validation-plan.json')['datasets']
        self.assertEqual(sum(len(p['schedule']) for p in plans.values()),288)
        for ds,p in plans.items():
            self.assertEqual(p['schedule'],source[ds]['schedule'])
            self.assertEqual(p['workload'],source[ds]['workload'])
            self.assertFalse(p['environment_verified'])
            self.assertFalse(p['real_measurements_performed'])

    def test_run_cli_requires_dataset_ack_and_receipt_before_any_check(self):
        for args in (['--run'],['--run','--dataset','intel'],['--run','--dataset','intel','--applications-closed']):
            with patch.object(campaign,'check',side_effect=AssertionError('no IO')),patch('sys.stderr'),self.assertRaises(SystemExit):
                campaign.main(args)


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        (self.root/'input.py').write_text('# fixture\n')
        self.environment={'os':'Linux','architecture':'x86_64','kernel':'fixture','python':'fixture','cpu_model':'fixture',
                          'packages':{},'timm':'1.0.30','runtime_environment':{k:None for k in campaign.ENV_KEYS}}
        self.entry={'sequence_index':1,'model':'fixture','batch_size':1,'warmup':40,'iterations':300,
                    'checkpoint_sha256':'checkpoint','repeat_index':1}
        base={'workload':{'threads':4,'warmup_images':40,'panel_images':100,'measured_images':300,'panel_cycles':3,'worker_timeout_seconds':1},
              'schedule':[self.entry],'input_hashes':{'input.py':loader.digest(self.root/'input.py')},
              'checkpoints':{'fixture':{'sha256':'checkpoint'}},
              'historical_environment_reference':{k:v for k,v in self.environment.items() if k not in ('timm','runtime_environment')}}
        self.plans={ds:{**copy.deepcopy(base),'dataset':ds,'result_directory':str(Path('results')/ds)} for ds in campaign.DATASETS}
        self.audit={'fixture':True}
        self.patch=patch.object(campaign,'prepare',return_value=(self.plans,self.audit));self.patch.start();self.addCleanup(self.patch.stop)
        campaign.register(self.root)

    def binding(self):
        campaign.bind_target('intel',self.root,capture=lambda *a:self.environment)
        return self.root/campaign.REGISTRATION/'target_bindings/intel.json'

    def readiness(self,binding):
        raw=self.root/'diagnostic.json'
        campaign.save(raw,{'status':'completed','runtime_metadata':{'model_name':'fixture','checkpoint_sha256':'checkpoint',
              'device':'cpu','dtype':'float32','autocast':False,'config':{'batch_size':1,'warmup':40,'iterations':300,'threads':4}},
              'statistics':{'measured_images':300},'dataset':{'panel_images':100},'batches':[{'batch_size_actual':1}]*300})
        cap=self.root/'capability.json'
        campaign.save(cap,{'status':'available','source':'linux_powercap_intel_rapl','target_binding_sha256':loader.digest(binding)})
        receipt={'schema_version':'v6-prospective-readiness-1.0','dataset':'intel','status':'verified_real_target_readiness',
            'plan_sha256':loader.digest(self.root/campaign.REGISTRATION/'plans/intel.json'),
            'forecast_seal_sha256':loader.PREDICTION_SEAL,'target_binding_sha256':loader.digest(binding),
            'conditions':[{'model':'fixture','batch_size':1,'status':'completed','checkpoint_sha256':'checkpoint',
                           'inference_json':'diagnostic.json','raw_files':{'diagnostic.json':loader.digest(raw)}}],
            'source_capability_file':'capability.json','source_capability_sha256':loader.digest(cap),
            'source_capability_verified':True,'topology_unchanged':True,'environment_unchanged':True}
        path=self.root/'readiness.json';campaign.save(path,receipt)
        return path,receipt

    def test_registration_snapshot_and_idempotent_check(self):
        a=campaign.check(self.root);b=campaign.register(self.root)
        self.assertEqual(a,b)
        self.assertFalse(any(a['launch_claim_present'].values()))
        self.assertEqual((self.root/campaign.REGISTRATION/'assets/inputs/input.py').read_text(),'# fixture\n')

    def test_changed_registered_source_is_rejected(self):
        self.plans['intel']['input_hashes']['input.py']='changed'
        with self.assertRaisesRegex(ValueError,'workload/source'):campaign.check(self.root)

    def test_target_binding_is_not_a_launch_and_cannot_be_replaced(self):
        self.binding()
        self.assertFalse((self.root/campaign.REGISTRATION/'claims/intel.json').exists())
        with self.assertRaises(FileExistsError):self.binding()

    def test_environment_drift_rejected(self):
        actual={**self.environment,'kernel':'new'}
        with self.assertRaisesRegex(ValueError,'kernel'):
            campaign.bind_target('intel',self.root,capture=lambda *a:actual)
        self.assertFalse((self.root/campaign.REGISTRATION/'target_bindings/intel.json').exists())

    def test_readiness_grid_raw_work_and_hashes_are_required(self):
        binding=self.binding();path,r=self.readiness(binding);p=self.plans['intel']
        campaign.validate_readiness(p,r,binding,self.root)
        for change in ({'conditions':[]},{'target_binding_sha256':'wrong'},{'source_capability_verified':False}):
            with self.assertRaises(ValueError):campaign.validate_readiness(p,{**r,**change},binding,self.root)
        (self.root/'diagnostic.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'evidence changed'):campaign.validate_readiness(p,r,binding,self.root)

    def test_claim_is_exclusive_and_survives_failure(self):
        path=self.root/'claim.json';campaign.claim_once(path,{'fixture':True})
        with self.assertRaises(FileExistsError):campaign.claim_once(path,{'fixture':True})
        self.assertTrue(path.exists())

    def test_missing_readiness_cannot_create_claim_or_dispatch(self):
        self.binding();launch=Mock(side_effect=AssertionError('must not launch'))
        with self.assertRaises(FileNotFoundError):
            campaign.run('intel',self.root/'missing.json',self.root,applications_closed=True,
                         capture=lambda *a:self.environment,launch=launch)
        launch.assert_not_called()
        self.assertFalse((self.root/campaign.REGISTRATION/'claims/intel.json').exists())

    def test_parent_and_worker_single_use_with_fake_acquisition(self):
        binding=self.binding();path,_=self.readiness(binding);calls=[]
        def launch(job,timeout,*,module):
            calls.append(job)
            def acquire(plan,entry,directory,root):return {'status':'completed','entry':entry,'fixture_only':True}
            campaign.worker(job,self.root,capture=lambda *a:self.environment,acquisition=acquire)
        result=campaign.run('intel',path,self.root,applications_closed=True,capture=lambda *a:self.environment,launch=launch,capability_check=lambda *a:None)
        self.assertEqual(result['completed_count'],1)
        with self.assertRaises(FileExistsError):
            campaign.worker(calls[0],self.root,capture=lambda *a:self.environment,acquisition=Mock())
        with self.assertRaises(ValueError):
            campaign.run('intel',path,self.root,applications_closed=True,capture=lambda *a:self.environment,launch=launch,capability_check=lambda *a:None)
        self.assertEqual(len(calls),1)

    def test_first_failure_retains_unattempted_cells_no_retry(self):
        p=copy.deepcopy(self.plans['intel']);p['schedule']=[{**self.entry,'sequence_index':i} for i in (1,2,3)]
        calls=[]
        def launch(job,timeout,*,module):
            calls.append(job)
            if len(calls)==2:raise TimeoutError('fixture timeout')
            campaign.save(job.parent/'outcome.json',{'status':'completed','entry':loader.read(job)['entry']})
        result=campaign.dispatch(p,self.root/'fake-dispatch','claim','binding',launch=launch)
        self.assertEqual([r['status'] for r in result['attempts']],['completed','aborted','not_attempted'])
        self.assertEqual(len(calls),2)
        self.assertEqual(result['status'],'aborted')


class LifecycleTests(unittest.TestCase):
    """Use old telemetry/accounting with fake endpoints and no model execution."""
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def plan(self,ds='intel',batch=4):
        n=12288 if ds=='gpu_large' else 300;panel=128 if ds=='gpu_large' else 100
        p={'dataset':ds,'workload':{'rapl_zone':'unused','expected_gpu_name':'fixture GPU',
           'warmup_images':256 if ds=='gpu_large' else 40,'panel_images':panel,'panel_cycles':n//panel,'measured_images':n},
           'runtime':{k:'unused' for k in ('manifest','binding','checkpoint_audit','dataset_root')},
           'checkpoints':{'fixture':{'path':'unused.pt','sha256':'checkpoint'}}}
        e={'model':'fixture','batch_size':batch,'warmup':p['workload']['warmup_images']//batch,
           'iterations':n//batch,'checkpoint_sha256':'checkpoint','sequence_index':1}
        return p,e

    def result(self,p,e):
        ids=[str(i) for i in range(p['workload']['panel_images'])];b=e['batch_size']
        traversal=ids*p['workload']['panel_cycles']
        return {'status':'completed','schema_version':'fixture','result_type':'fixture_only','run_id':'fixture',
                'started_at_utc':'2026-01-01T00:00:00+00:00',
                'runtime_metadata':{'checkpoint_sha256':'checkpoint','model_name':'fixture','device':'cpu',
                                    'dtype':'float32','config':{}},
                'statistics':{'measured_images':len(traversal),'measured_batches':e['iterations'],
                              'wall_clock_measured_duration_s':2.,'summed_inference_duration_s':1.},
                'dataset':{'unique_measured_images':len(ids),'panel_sample_ids':ids,
                           'completed_panel_cycles':p['workload']['panel_cycles'],'manifest_sha256':'fixture'},
                'batches':[{'batch_size_actual':b,'sample_ids':traversal[i:i+b]} for i in range(0,len(traversal),b)]}

    def adapter(self,p,e):
        def fake(cfg,checkpoint,audit,manifest,binding,data,telemetry,system,**kwargs):
            self.assertEqual((cfg.warmup,cfg.iterations,cfg.batch_size),(e['warmup'],e['iterations'],e['batch_size']))
            self.assertEqual(kwargs['panel_images'],p['workload']['panel_images'])
            telemetry.sample();telemetry.sample();kwargs['before_measured']()
            telemetry.sample();kwargs['after_measured'](3,20)
            return self.result(p,e)
        return fake

    def test_intel_original_two_endpoints_and_three_boundaries(self):
        from energy_benchmark.measurement.intel_rapl import CounterEndpoint
        from energy_benchmark.telemetry.base import TelemetrySample
        p,e=self.plan();counter=Mock()
        counter.read.side_effect=[CounterEndpoint(100,1,2,'package-0',1000000),CounterEndpoint(200,21,22,'package-0',1000000)]
        with patch('energy_benchmark.measurement.intel_rapl.IntelPackageCounter',return_value=counter), \
             patch('energy_benchmark.telemetry.intel.IntelTemperatureTelemetry.sample',return_value=TelemetrySample(timestamp_monotonic_s=0)), \
             patch.object(campaign,'real_data_adapter',return_value=self.adapter(p,e)), \
             patch('energy_benchmark.telemetry.system_info.SystemInfoCollector.collect',return_value={}), \
             patch('energy_benchmark.benchmark.intel_cpu_suite.power_context',return_value=[]):
            result=campaign.acquire(p,e,self.root,self.root)
        self.assertEqual(counter.read.call_count,2)
        self.assertEqual(result['status'],'completed')
        self.assertEqual(result['energy']['domain'],'package-0')
        self.assertAlmostEqual(result['energy']['energy_j_per_processed_image'],0.0001/300)
        self.assertEqual(len(result['temperature_boundaries']),3)
        self.assertTrue((self.root/'instrument-boundaries.json').exists())

    def test_gpu_large_preload_read_and_synchronized_endpoint_anchors(self):
        from contextlib import nullcontext
        from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint
        p,e=self.plan('gpu_large',64);counter=Mock(name='counter')
        counter.name='fixture GPU';counter.uuid='fixture';counter.driver='fixture'
        counter.temperature.return_value=44
        counter.read.side_effect=[GpuCounterEndpoint(0,0,0,'fixture','fixture'),
                                 GpuCounterEndpoint(1000,1,2,'fixture','fixture'),GpuCounterEndpoint(3000,21,22,'fixture','fixture')]
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
             patch('torch.cuda.get_device_name',return_value='fixture GPU'), \
             patch('energy_benchmark.measurement.nvidia_nvml.NvidiaCounter',return_value=counter), \
             patch.object(campaign,'fp32_policy',return_value=nullcontext()), \
             patch.object(campaign,'real_data_adapter',return_value=self.adapter(p,e)), \
             patch('energy_benchmark.telemetry.system_info.SystemInfoCollector.collect',return_value={}), \
             patch('energy_benchmark.benchmark.intel_cpu_suite.power_context',return_value=[]):
            result=campaign.acquire(p,e,self.root,self.root)
        self.assertEqual(counter.read.call_count,3)
        self.assertEqual(counter.temperature.call_count,3)
        counter.close.assert_called_once()
        self.assertEqual(result['energy']['domain'],'nvml_device_energy')
        self.assertEqual(result['pipeline_anchors_ns'],[3,20])
        self.assertAlmostEqual(result['energy']['energy_j_per_processed_image'],2/12288)

    def test_failed_gpu_end_read_preserves_raw_inference_and_start(self):
        from contextlib import nullcontext
        from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint
        p,e=self.plan('gpu_short',1);counter=Mock()
        counter.name='fixture GPU';counter.uuid='fixture';counter.driver='fixture';counter.temperature.return_value=44
        counter.read.side_effect=[GpuCounterEndpoint(0,0,0,'fixture','fixture'),GpuCounterEndpoint(1000,1,2,'fixture','fixture'),OSError('fixture end failure')]
        with patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
             patch('torch.cuda.get_device_name',return_value='fixture GPU'), \
             patch('energy_benchmark.measurement.nvidia_nvml.NvidiaCounter',return_value=counter), \
             patch.object(campaign,'fp32_policy',return_value=nullcontext()), \
             patch.object(campaign,'real_data_adapter',return_value=self.adapter(p,e)), \
             patch('energy_benchmark.telemetry.system_info.SystemInfoCollector.collect',return_value={}), \
             patch('energy_benchmark.benchmark.intel_cpu_suite.power_context',return_value=[]):
            result=campaign.acquire(p,e,self.root,self.root)
        self.assertEqual(result['status'],'energy_unavailable')
        self.assertTrue(Path(result['inference_json']).exists())
        trace=loader.read(self.root/'instrument-boundaries.json')
        self.assertEqual(trace['start']['energy_mj'],1000)
        self.assertIsNone(trace['end'])

    def test_pi_uses_original_injectable_executor_and_thermal_config(self):
        p,e=self.plan('pi',1)
        original=loader.read(loader.ROOT/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json')['runs'][0]['config_json']
        path=self.root/'docs/analysis/pi5-reusable-dataset-20261014/dataset.json';path.parent.mkdir(parents=True)
        campaign.save(path,{'runs':[{'config_json':original}]})
        lock=self.root/'configs/powerjoular.lock.json';lock.parent.mkdir()
        campaign.save(lock,loader.read(loader.ROOT/'configs/powerjoular.lock.json'))
        raw=self.root/'fixture-inference.json';campaign.save(raw,self.result(p,e))
        summary=self.root/'fixture-summary.json'
        campaign.save(summary,{'files':{'inference_json':str(raw),'inference_csv':'fixture.csv'}})
        adapter=Mock()
        with patch.object(campaign,'real_data_adapter',return_value=adapter), \
             patch('energy_benchmark.benchmark.energy_run.execute',return_value={'status':'completed','summary_file':str(summary)}) as execute:
            result=campaign.acquire(p,e,self.root,self.root)
        args,kwargs=execute.call_args
        self.assertIs(kwargs['run_once'],adapter)
        self.assertTrue(kwargs['first_attempt'])
        config=args[0]['config']
        for key in ('start_temp_max','cooldown_seconds','settling_seconds','observer_startup_seconds','observer_stop_seconds','post_measurement_seconds'):
            self.assertEqual(config[key],original[key])
        self.assertEqual(result['source_kind'],'model_estimate')
        self.assertFalse(result['local_physical_validation'])


if __name__=='__main__':unittest.main()
