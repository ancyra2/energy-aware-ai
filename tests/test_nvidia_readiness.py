"""Fake NVML ABI, counter clocks and tiny CPU tensors; no GPU/checkpoint workload."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from energy_benchmark.measurement.nvidia_nvml import GpuCounterEndpoint as Endpoint
from energy_benchmark.measurement.nvidia_nvml import NvidiaCounter, NvmlError, account_gpu_energy

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_laptop_gpu_energy as runner


class Function:
    def __init__(self,call):self.call=call
    def __call__(self,*args):return self.call(*args)


class FakeLibrary:
    def __init__(self,*,count=1,name=b'fixture-gpu',energy_code=0):
        self.shutdowns=0
        self.nvmlInit_v2=Function(lambda:0)
        self.nvmlShutdown=Function(self.shutdown)
        self.nvmlErrorString=Function(lambda rc:b'Not Supported')
        self.nvmlDeviceGetCount_v2=Function(lambda p:setattr(p._obj,'value',count) or 0)
        self.nvmlDeviceGetHandleByIndex_v2=Function(lambda i,p:setattr(p._obj,'value',123) or 0)
        self.nvmlDeviceGetName=Function(lambda h,b,n:setattr(b,'value',name) or 0)
        self.nvmlDeviceGetUUID=Function(lambda h,b,n:setattr(b,'value',b'GPU-fixture') or 0)
        self.nvmlSystemGetDriverVersion=Function(lambda b,n:setattr(b,'value',b'fixture-driver') or 0)
        self.nvmlDeviceGetTotalEnergyConsumption=Function(lambda h,p:setattr(p._obj,'value',1234567) or energy_code)
        self.nvmlDeviceGetTemperature=Function(lambda h,s,p:setattr(p._obj,'value',44) or 0)
    def shutdown(self):self.shutdowns+=1;return 0


class CounterTests(unittest.TestCase):
    def test_ctypes_output_identity_units_and_cleanup(self):
        lib=FakeLibrary();ticks=iter([10,20])
        c=NvidiaCounter('fixture-gpu',library=lib,clock_ns=lambda:next(ticks))
        r=c.read();self.assertEqual(r,Endpoint(1234567,10,20,'GPU-fixture','fixture-driver'))
        self.assertEqual(c.temperature(),44)
        c.close();c.close();self.assertEqual(lib.shutdowns,1)
        with self.assertRaises(NvmlError):c.read()

    def test_wrong_name_or_multiple_devices_clean_up(self):
        for lib in [FakeLibrary(name=b'other'),FakeLibrary(count=2)]:
            with self.assertRaises(ValueError):NvidiaCounter('fixture-gpu',library=lib)
            self.assertEqual(lib.shutdowns,1)

    def test_unsupported_counter_is_error_not_zero(self):
        c=NvidiaCounter('fixture-gpu',library=FakeLibrary(energy_code=3));self.addCleanup(c.close)
        with self.assertRaisesRegex(NvmlError,'code 3'):c.read()

    def test_missing_symbol_and_backwards_read_clock_fail(self):
        lib=FakeLibrary();c=NvidiaCounter('fixture-gpu',library=lib);self.addCleanup(c.close)
        del lib.nvmlDeviceGetTotalEnergyConsumption
        with self.assertRaisesRegex(NvmlError,'symbol unavailable'):c.read()
        ticks=iter([20,10]);c=NvidiaCounter('fixture-gpu',library=FakeLibrary(),clock_ns=lambda:next(ticks));self.addCleanup(c.close)
        with self.assertRaisesRegex(ValueError,'backwards'):c.read()

    def test_counter_conversion_and_retained_window(self):
        a=Endpoint(1000,100,110,'GPU-a','driver');b=Endpoint(3000,400,410,'GPU-a','driver')
        e=account_gpu_energy(a,b,120,380,4)
        self.assertEqual(e['energy_j'],2);self.assertEqual(e['energy_j_per_processed_image'],.5)
        self.assertEqual(e['boundary_gap_upper_bound_s'],50/1e9)
        self.assertEqual(e['counter_window_duration_bounds_s'],[290/1e9,310/1e9])
        for k in ['whole_laptop_energy','process_attribution','idle_subtracted','local_physical_validation','domain_locally_validated']:
            self.assertFalse(e[k])

    def test_invalid_no_advance_reset_identity_and_window_unavailable(self):
        a=Endpoint(1000,100,110,'GPU-a','driver');b=Endpoint(3000,400,410,'GPU-a','driver')
        cases=[(replace(b,energy_mj=1000),120,380,4),(replace(b,energy_mj=999),120,380,4),
            (replace(b,device_uuid='GPU-b'),120,380,4),(replace(b,driver_version='new'),120,380,4),
            (replace(b,energy_mj=-1),120,380,4),(b,105,380,4),(b,120,405,4),(b,120,380,0),(b,120,380,True)]
        for endpoint,start,end,count in cases:
            with self.subTest(endpoint=endpoint,count=count):
                e=account_gpu_energy(a,endpoint,start,end,count)
                self.assertIsNone(e['energy_j']);self.assertTrue(e['reason'])


class LifecycleTests(unittest.TestCase):
    def test_preview_has_no_device_access_or_model_load(self):
        with patch.object(runner,'NvidiaCounter',side_effect=AssertionError('NVML')):
            p=runner.run()
        self.assertEqual(p['status'],'plan_only');self.assertEqual(p['measured_images'],300)
        self.assertEqual(p['warmup_images'],40);self.assertFalse(p['continuous_polling'])

    def test_stop_counter_precedes_end_temperature_and_gpu_not_cpu(self):
        events=[]
        class Counter:
            def read(self):events.append('counter');return Endpoint(1,1,2,'GPU-a','d')
            def temperature(self):events.append('temperature');return 44
        r=runner.GpuBoundaryRecorder(Counter());r.sample();r.sample();r.start_energy();s=r.sample()
        self.assertEqual(events,['temperature','temperature','counter','counter','temperature'])
        self.assertIsNone(s.cpu_temperature_c)
        self.assertEqual([v['gpu_temperature_c'] for v in r.boundaries],[44,44,44])

    def test_stop_failure_retained_and_no_fake_temperature(self):
        class Counter:
            def read(self):raise NvmlError('source lost')
            def temperature(self):raise NvmlError('sensor unavailable')
        r=runner.GpuBoundaryRecorder(Counter())
        for _ in range(3):r.sample()
        self.assertIsNone(r.end);self.assertIn('source lost',r.energy_error)
        self.assertTrue(all(x['gpu_temperature_c'] is None and x['reason'] for x in r.boundaries))

    def test_missing_cuda_retains_abort_without_loading_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'configs').mkdir()
            shutil.copyfile(ROOT/'configs/laptop_gpu_energy_readiness.yaml',root/'configs/laptop_gpu_energy_readiness.yaml')
            with patch('torch.cuda.is_available',return_value=False), \
                 patch.object(runner,'NvidiaCounter',side_effect=AssertionError('source access')), \
                 patch('energy_benchmark.benchmark.real_data.load_checkpoint',side_effect=AssertionError('model load')):
                with self.assertRaisesRegex(RuntimeError,'evidence retained'):runner.run(root,execute=True)
            files=list((root/'artifacts/results/laptop-gpu-energy-readiness').glob('*.json'))
            self.assertEqual(len(files),1)
            record=json.loads(files[0].read_text())
            self.assertEqual(record['status'],'aborted');self.assertFalse(record['inference_may_have_started'])

    def test_tiny_synchronized_pipeline_retains_inference_if_stop_fails(self):
        import torch,yaml
        spec=importlib.util.spec_from_file_location('gpu_readiness_fixture',ROOT/'tests/test_real_data.py')
        fixture=importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture)
        case=fixture.RealDataTests();case.setUp();self.addCleanup(case.doCleanups)
        for n in ['scripts/run_laptop_gpu_energy.py','scripts/run_laptop_smoke.py',
                  'src/energy_benchmark/measurement/nvidia_nvml.py','src/energy_benchmark/benchmark/real_data.py']:
            p=case.root/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
        checkpoint=case.root/'models/resnet18/best_checkpoint.pt';checkpoint.parent.mkdir(parents=True);checkpoint.write_bytes(b'fixture')
        config=yaml.safe_load((ROOT/'configs/laptop_gpu_energy_readiness.yaml').read_text())
        config.update(expected_gpu_name='fixture-gpu',threads=1,warmup_images=2,panel_images=4,panel_cycles=2)
        runtime=yaml.safe_load((ROOT/'configs/laptop_smoke.yaml').read_text())
        runtime.update(groups=[dict(checkpoint_root='models',checkpoint_audit='audit.json')],
                       manifest='manifest.json',binding='binding.json',dataset_root='.')
        (case.root/'configs').mkdir()
        (case.root/'configs/laptop_gpu_energy_readiness.yaml').write_text(yaml.safe_dump(config))
        (case.root/'configs/laptop_smoke.yaml').write_text(yaml.safe_dump(runtime))
        for fail_stop in [False,True]:
            class Counter:
                name='fixture-gpu';uuid='GPU-fixture';driver='fixture-driver';calls=0;closed=False
                def read(self):
                    self.calls+=1
                    if fail_stop and self.calls==3:raise NvmlError('end lost')
                    tick=time.perf_counter_ns();return Endpoint(self.calls*1000,tick,tick,self.uuid,self.driver)
                def temperature(self):return 44
                def close(self):self.closed=True
            counter=Counter()
            old=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                 torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)
            with patch.object(runner,'NvidiaCounter',return_value=counter), \
                 patch('torch.cuda.is_available',return_value=True),patch('torch.cuda.device_count',return_value=1), \
                 patch('torch.cuda.get_device_name',return_value='fixture-gpu'),patch('torch.cuda.synchronize') as sync, \
                 patch('torch.backends.cudnn.version',return_value=91002), \
                 patch.object(torch.Tensor,'to',lambda value,*a,**k:value), \
                 patch('energy_benchmark.benchmark.real_data.load_checkpoint',return_value=case.loaded):
                result=runner.run(case.root,execute=True)
            inference=json.loads(Path(result['result_file']).read_text())
            energy=json.loads(Path(result['energy_file']).read_text())
            self.assertEqual(inference['run_id'],energy['inference_run_id'])
            self.assertEqual(inference['statistics']['measured_images'],8)
            self.assertEqual(inference['dataset']['completed_panel_cycles'],2)
            self.assertEqual(inference['runtime_metadata']['device'],'cuda')
            self.assertEqual(counter.calls,3);self.assertTrue(counter.closed);self.assertGreater(sync.call_count,8)
            self.assertEqual(old,(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic))
            self.assertEqual(result['status'],'energy_unavailable' if fail_stop else 'completed')
            if not fail_stop:self.assertEqual(result['energy']['energy_j'],1)


if __name__=='__main__':unittest.main()
