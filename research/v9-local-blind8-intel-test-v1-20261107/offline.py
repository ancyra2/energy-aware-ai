"""File-only preparation/fixtures/audit,blocked real device/process/network."""
import sys,ctypes,unittest,importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def guard(event,args):
    if event=='import' and str(args[0]).split('.')[0] in {'torch','torchvision','timm','pynvml','cupy','cuda'}:raise RuntimeError('Forbidden framework/device import')
    if event.startswith(('subprocess.','socket.')) or event in {'os.system','os.fork','os.posix_spawn','ctypes.dlopen'}:raise RuntimeError('Forbidden process/network/native library operation')
    if event=='open' and isinstance(args[0],(str,bytes)) and str(args[0]).startswith(('/sys/','/dev/nvidia','/dev/dri')):raise RuntimeError('Forbidden live device read')
sys.addaudithook(guard)
if sys.argv[1]=='fixtures':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(HERE),pattern='test_campaign.py'))
    if not result.wasSuccessful():raise SystemExit(1)
else:
    spec=importlib.util.spec_from_file_location('intel_direct_offline_controller',HERE/'campaign.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    if sys.argv[1]=='register':c.register()
    p=c.check();print(json.dumps(dict(status='verified_files_only_direct_intel_test',jobs=len(p['schedule']),models=p['models'],measured_images=p['workload']['measured_images'],repeats=3,
        readiness_policy=p['readiness_policy'],hardware_runs=0,forecast_lock_sha256=p['forecast_lock_sha256'],registration_seal_sha256=c.sha(c.REG/'seal.json')),indent=2))
