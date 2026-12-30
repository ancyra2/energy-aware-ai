"""File-only fixtures/registration/verification;blocks live device/process/network."""
import sys,ctypes,unittest,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in {'torch','torchvision','timm','pynvml','cupy','cuda'}:raise RuntimeError('No framework/device import')
    if event.startswith(('subprocess.','socket.')) or event in {'os.system','os.fork','os.posix_spawn','ctypes.dlopen'}:raise RuntimeError('No real process/network/native library operation')
    if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).startswith(('/sys/','/dev/nvidia','/dev/dri')):raise RuntimeError('No live device read')
sys.addaudithook(guard)
if sys.argv[1]=='fixtures':
    suite=unittest.defaultTestLoader.discover(str(HERE),pattern='test_campaign.py')
    sys.path.insert(0,str(ROOT/'tests'))
    from test_nvidia_collector import CollectorTests
    suite.addTests(CollectorTests(name) for name in ('test_full_lifecycle_two_endpoints_and_no_interval_energy','test_exact_registered_G_order_and_arguments','test_background_failure_and_cleanup_are_visible','test_invalid_period_and_incomplete_lifecycle_rejected'))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():raise SystemExit(1)
else:
    spec=importlib.util.spec_from_file_location('gpu_direct_offline_controller',HERE/'campaign.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    if sys.argv[1]=='register':result=c.register()
    else:result=c.check()
    print(json.dumps(dict(result,forecast_lock_sha256=c.sha(c.FREG/'forecast-lock.json'),registration_seal_sha256=c.sha(c.REG/'seal.json')),indent=2))
