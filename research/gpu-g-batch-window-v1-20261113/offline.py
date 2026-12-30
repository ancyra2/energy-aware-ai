"""Guarded file-only preparation/check/test entry point for the assistant."""
from pathlib import Path
from contextlib import ExitStack,contextmanager
from unittest.mock import patch
import argparse,builtins,ctypes,importlib,json,socket,subprocess,sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from factorial_support import *

@contextmanager
def device_free():
    original_import=builtins.__import__
    original_import_module=importlib.import_module
    def guarded_import(name,*args,**kwargs):
        require(name.split('.')[0] not in {'torch','torchvision','timm','pynvml','pycuda','cupy'},'No framework/device import during preparation: '+name)
        return original_import(name,*args,**kwargs)
    def guarded_module(name,*args,**kwargs):
        require(name.split('.')[0] not in {'torch','torchvision','timm','pynvml','pycuda','cupy'},'No framework/device import during preparation: '+name)
        return original_import_module(name,*args,**kwargs)
    def forbidden(*args,**kwargs):raise AssertionError('No native library, network, subprocess or hardware access in offline preparation')
    with ExitStack() as stack:
        stack.enter_context(patch('builtins.__import__',side_effect=guarded_import))
        stack.enter_context(patch('importlib.import_module',side_effect=guarded_module))
        for target in ['ctypes.CDLL','ctypes.PyDLL','subprocess.Popen','subprocess.run','subprocess.check_output','socket.create_connection','socket.socket.connect']:
            stack.enter_context(patch(target,side_effect=forbidden))
        yield

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['test','register','check']);args=parser.parse_args()
    with device_free():
        if args.action=='register':result=load('offline_factorial_preparation',HERE/'prepare.py').register()
        elif args.action=='check':
            p=load('offline_factorial_check',HERE/'campaign.py').check()
            result=dict(status='verified_files_only',planned_runs=len(p['schedule']),hardware_queries=0,hardware_runs=0)
        else:
            suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_*.py')
            # Retain existing actual-collector/FakeLibrary tests compatible with
            # the stricter no-framework/no-subprocess preparation boundary.
            names=['test_nvidia_readiness.CounterTests']
            names += ['test_nvidia_collector.CollectorTests.'+n for n in [
                'test_full_lifecycle_two_endpoints_and_no_interval_energy',
                'test_exact_registered_G_order_and_arguments',
                'test_background_failure_and_cleanup_are_visible',
                'test_invalid_period_and_incomplete_lifecycle_rejected']]
            names += ['test_nvidia_readiness.LifecycleTests.'+n for n in [
                'test_preview_has_no_device_access_or_model_load',
                'test_stop_counter_precedes_end_temperature_and_gpu_not_cpu',
                'test_stop_failure_retained_and_no_fake_temperature']]
            suite.addTests(unittest.defaultTestLoader.loadTestsFromNames(names))
            run=unittest.TextTestRunner(verbosity=2).run(suite)
            if not run.wasSuccessful():return 1
            result=dict(status='fixtures_passed',tests=run.testsRun,hardware_queries=0,hardware_runs=0)
    print(json.dumps(result,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
